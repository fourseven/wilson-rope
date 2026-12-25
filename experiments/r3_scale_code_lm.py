"""
Round 3 Step 3: Scaled-Up (~15M Param) Real Python Source Code Language Model
Corpus: Real idiomatic Python source files harvested from Python stdlib + torch/numpy packages on disk
        (millions of chars of real classes, nested scopes, indentation, loops, functions — zero external download risk!)
Architecture: 8-layer, dim=384, 6 heads (head_dim=64 = 16 quaternions/head), SwiGLU (~15M params),
              trained with BF16/FP16 AMP + our Fully Fused Triton wilson-rope kernel!
Models (strictly matched):
  1. Vanilla RoPE Llama
  2. SU(2) Zero-Init Gauge-Covariant QKV (all 6 heads SU(2), alpha_init=0.02)
  3. SU(2) Hybrid Gauge-Covariant QKV (3 RoPE + 3 SU(2) heads, alpha_init=0.05)
Evaluates:
  - Validation PPL at ctx=256 (ID), ctx=512 (2x OOD), ctx=1024 (4x OOD)
  - Structural code token accuracy (indentation/newlines + closing brackets `)}]`!)
  - Real wall-clock training throughput (tokens/sec)
  - Strictly causal Post-Training W4A4 Quantization PPL (zero QAT!)
"""

import copy
import glob
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wilson_rope import fused_wilson_qkv, fused_wilson_out

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    else torch.float16
)
SEED = 42


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_real_python_corpus(max_chars=12_000_000):
    """Collect real Python source code from local Python stdlib + installed packages."""
    stdlib_dir = os.path.dirname(os.__file__)
    roots = [stdlib_dir]
    # Also include torch.nn / numpy Python modules for rich ML/scientific Python syntax
    import inspect
    roots.append(os.path.dirname(inspect.getfile(torch.nn)))
    roots.append(os.path.dirname(inspect.getfile(np)))

    files = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            if "__pycache__" in dirpath or "test" in dirpath.lower():
                continue
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    files.append(os.path.join(dirpath, fn))

    # Deterministic shuffle by filename hash so train/val split is file-level (ZERO file leakage!)
    rng = np.random.RandomState(12345)
    files = sorted(set(files))
    rng.shuffle(files)

    chunks = []
    total = 0
    for fp in files:
        try:
            txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            if len(txt) < 500 or len(txt) > 120_000:
                continue
            # Keep clean printable ASCII + newline/tab so byte/char vocab is compact (~98 tokens)
            clean = "".join(c for c in txt if c == "\n" or c == "\t" or (32 <= ord(c) <= 126))
            if len(clean) >= 500:
                chunks.append(clean + "\n\n")
                total += len(clean) + 2
                if total >= max_chars:
                    break
        except Exception:
            continue

    n_val_files = max(10, int(0.08 * len(chunks)))
    train_text = "".join(chunks[n_val_files:])
    val_text = "".join(chunks[:n_val_files])

    chars = sorted(list(set(train_text + val_text)))
    stoi = {c: i for i, c in enumerate(chars)}
    train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.uint8)
    val_ids = torch.tensor([stoi[c] for c in val_text], dtype=torch.uint8)
    print(f"[CORPUS] {len(chunks)} real .py files | train={len(train_ids):,} chars | val={len(val_ids):,} chars | vocab={len(chars)}")
    return train_ids, val_ids, stoi


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class ScaledGaugeAttention(nn.Module):
    def __init__(self, dim=384, n_heads=6, mode="rope", init_alpha=0.02):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_quats = self.head_dim // 4
        self.mode = mode

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.n_quats).float() / self.n_quats))
        self.register_buffer("inv_freq", inv_freq)

        if mode != "rope":
            self.n_gauge = n_heads // 2 if mode == "su2_hybrid" else n_heads
            self.gauge_proj = nn.Linear(dim, self.n_gauge * self.n_quats * 3, bias=True)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)
            self.alpha = nn.Parameter(torch.full((1, self.n_gauge, 1, self.n_quats, 1), init_alpha))

    def _apply_rope(self, q, k):
        T = q.shape[2]
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        freqs = torch.einsum("t,k->tk", pos, self.inv_freq).repeat_interleave(2, dim=-1)
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
        def rot(z):
            zf = z.float()
            z1, z2 = zf[..., 0::2], zf[..., 1::2]
            return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2).to(z.dtype)
        return rot(q), rot(k)

    def _apply_su2(self, x, q, k, v):
        B, Hg, T, D = q.shape
        raw = self.gauge_proj(x).view(B, T, Hg, self.n_quats, 3).permute(0, 2, 1, 3, 4).float()
        base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
        base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
        omega = base_vec + self.alpha.float() * math.pi * torch.tanh(raw)

        q4 = q.view(B, Hg, T, self.n_quats, 4)
        k4 = k.view(B, Hg, T, self.n_quats, 4)
        v4 = v.view(B, Hg, T, self.n_quats, 4)
        qr, kr, vr, w = fused_wilson_qkv(omega, q4, k4, v4)
        out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
        out = fused_wilson_out(w, out.view(B, Hg, T, self.n_quats, 4)).flatten(-2)
        return out

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.mode == "rope":
            q, k = self._apply_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "su2_hybrid":
            hr = self.n_heads - self.n_gauge
            qr, kr = self._apply_rope(q[:, :hr], k[:, :hr])
            out_r = F.scaled_dot_product_attention(qr, kr, v[:, :hr], is_causal=True)
            out_g = self._apply_su2(x, q[:, hr:], k[:, hr:], v[:, hr:])
            out = torch.cat([out_r, out_g], dim=1)
        else:
            out = self._apply_su2(x, q, k, v)

        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class CodeLM(nn.Module):
    def __init__(self, vocab_size, dim=384, n_layers=8, n_heads=6, mode="rope", init_alpha=0.02):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": ScaledGaugeAttention(dim, n_heads, mode=mode, init_alpha=init_alpha),
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, int(dim * 8 / 3)),
            })
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        # Weight tying
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["attn"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


def fake_quant_per_token(x, bits=4):
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(x / scale).clamp(-qmax, qmax)) * scale


def fake_quant_weight(w, bits=4):
    qmax = (1 << (bits - 1)) - 1
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(w / scale).clamp(-qmax, qmax)) * scale


def eval_ptq_w4a4(model, val_ids, vocab_size, ctx=256):
    qm = copy.deepcopy(model).eval()
    hooks = []
    def hook(_m, inp):
        return (fake_quant_per_token(inp[0], bits=4),)
    with torch.no_grad():
        for mod in qm.modules():
            if isinstance(mod, nn.Linear) and mod is not qm.head:
                mod.weight.copy_(fake_quant_weight(mod.weight, bits=4))
                hooks.append(mod.register_forward_pre_hook(hook))
        losses = []
        n_chunks = min(40, (len(val_ids) - 1) // ctx)
        for i in range(n_chunks):
            s = i * ctx
            x = val_ids[s:s + ctx].long().unsqueeze(0).to(DEVICE)
            y = val_ids[s + 1:s + ctx + 1].long().unsqueeze(0).to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = qm(x)
            losses.append(F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1)).item())
    for h in hooks:
        h.remove()
    return round(math.exp(float(np.mean(losses))), 3)


def run():
    print("=" * 76)
    print(f"R3 STEP 3: ~15M Real Python Code LM (8L, d=384, H=6, AMP={AMP_DTYPE})")
    print("Train ctx=256 -> Eval ctx=256 (ID), 512 (2x OOD), 1024 (4x OOD) + W4A4 PTQ")
    print("=" * 76)
    train_ids, val_ids, stoi = load_real_python_corpus()
    vocab_size = len(stoi)
    struct_ids = torch.tensor([stoi[c] for c in [")", "]", "}", ":", "\n"] if c in stoi], device=DEVICE)

    configs = [
        ("rope", "rope", 0.0),
        ("su2_zeroinit", "su2_qkv", 0.02),
        ("su2_hybrid", "su2_hybrid", 0.05),
    ]
    results = {}

    B, T = 32, 256
    steps = 1200

    for label, mode, init_a in configs:
        set_seed(SEED)
        model = CodeLM(vocab_size=vocab_size, dim=384, n_layers=8, n_heads=6, mode=mode, init_alpha=init_a).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.05, betas=(0.9, 0.95))
        warmup = 80
        def lr_fn(s):
            if s < warmup:
                return (s + 1) / warmup
            prog = (s - warmup) / max(1, steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            ix = torch.randint(len(train_ids) - T - 1, (B,))
            x = torch.stack([train_ids[i:i + T] for i in ix]).long().to(DEVICE)
            y = torch.stack([train_ids[i + 1:i + T + 1] for i in ix]).long().to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 300 == 0:
                torch.cuda.synchronize()
                tok_s = (step * B * T) / (time.time() - t0)
                print(f"  [{label:12s}] step {step:4d}/{steps} | train_ppl={math.exp(loss.item()):5.2f} | {tok_s/1e3:5.1f}k tok/s")

        torch.cuda.synchronize()
        elapsed = time.time() - t0
        tok_per_sec = round((steps * B * T) / elapsed, 1)

        model.eval()
        val_ppl = {}
        struct_acc = {}
        with torch.no_grad():
            for ctx in [256, 512, 1024]:
                losses = []
                sc = st = 0
                n_chunks = min(40, (len(val_ids) - 1) // ctx)
                for i in range(n_chunks):
                    s = i * ctx
                    x = val_ids[s:s + ctx].long().unsqueeze(0).to(DEVICE)
                    y = val_ids[s + 1:s + ctx + 1].long().unsqueeze(0).to(DEVICE)
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                        logits = model(x)
                    losses.append(F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1)).item())
                    # Structural token accuracy (`)`, `]`, `}`, `:`, `\n`)
                    smask = torch.isin(y, struct_ids)
                    if smask.any():
                        sc += (logits.argmax(-1)[smask] == y[smask]).sum().item()
                        st += smask.sum().item()
                val_ppl[str(ctx)] = round(math.exp(float(np.mean(losses))), 3)
                struct_acc[str(ctx)] = round(sc / max(1, st) * 100, 2)

        w4a4_256 = eval_ptq_w4a4(model, val_ids, vocab_size, ctx=256)
        alphas = [b["attn"].alpha.abs().mean().item() for b in model.blocks if hasattr(b["attn"], "alpha")]
        mean_alpha = round(float(np.mean(alphas)), 4) if alphas else 0.0

        results[label] = {
            "params": n_params, "time_s": round(elapsed, 1), "tok_per_sec": tok_per_sec,
            "val_ppl": val_ppl, "struct_acc": struct_acc, "w4a4_256": w4a4_256, "mean_alpha": mean_alpha,
        }
        print(
            f"  => [{label:12s}] params={n_params/1e6:.2f}M ({elapsed:.1f}s, {tok_per_sec/1e3:.1f}k tok/s) | "
            f"PPL={val_ppl} | struct={struct_acc} | W4A4@256={w4a4_256:.2f} | |alpha|={mean_alpha}"
        )

    with open("r3_scale_code_lm.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=150)
    ctxs = [256, 512, 1024]
    styles = {
        "rope": ("Vanilla RoPE (~14.2M)", "#6b7280", "--"),
        "su2_zeroinit": ("SU(2) Zero-Init (Fused Triton)", "#3b82f6", "-"),
        "su2_hybrid": ("SU(2) Hybrid 3+3 (Fused Triton)", "#10b981", "-"),
    }

    ax = axes[0]
    for k, (lbl, col, ls) in styles.items():
        ax.plot(ctxs, [results[k]["val_ppl"][str(c)] for c in ctxs], marker="o", lw=2.3, ls=ls, color=col, label=lbl)
    ax.axvline(256, color="#ef4444", ls=":", alpha=0.7, label="Train ctx=256")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("Real Python Code Val PPL (Lower = Better)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for k, (lbl, col, ls) in styles.items():
        ax.plot(ctxs, [results[k]["struct_acc"][str(c)] for c in ctxs], marker="s", lw=2.3, ls=ls, color=col, label=lbl)
    ax.axvline(256, color="#ef4444", ls=":", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("Code Structure Acc (`) ] } : \\n`)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Exact Token Accuracy (%)")
    ax.grid(alpha=0.25)

    ax = axes[2]
    names = ["rope", "su2_zeroinit", "su2_hybrid"]
    x = np.arange(len(names))
    w = 0.35
    fp_vals = [results[k]["val_ppl"]["256"] for k in names]
    q_vals = [results[k]["w4a4_256"] for k in names]
    ax.bar(x - w / 2, fp_vals, w, label="BF16/FP16 Val PPL", color="#3b82f6", alpha=0.85)
    ax.bar(x + w / 2, q_vals, w, label="Post-Hoc W4A4 PTQ", color="#ef4444", alpha=0.85)
    for i, (f, q) in enumerate(zip(fp_vals, q_vals)):
        ax.text(i - w / 2, f + 0.05, f"{f:.2f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, q + 0.05, f"{q:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Vanilla\nRoPE", "SU(2)\nZero-Init", "SU(2)\nHybrid"])
    ax.set_title("ctx=256 FP vs Post-Hoc W4A4 PTQ")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(f"Round 3: ~15M Real Python Code LM ({torch.cuda.get_device_name(0)})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r3_scale_code_lm.png", bbox_inches="tight")
    print("DONE R3 SCALE CODE LM")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
