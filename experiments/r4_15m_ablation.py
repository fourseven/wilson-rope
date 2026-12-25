"""
Round 4 Control 2: Decisive Exact-Parameter-Matched 4-Way 15.1M Real Python Code LM
Resolves every remaining scientific confounder from Round 3:
  1. Exact parameter matching (~15.09M params across ALL 4 models by sizing RoPE/Abelian MLP hidden dim!)
  2. Isolates:
       - Data-dependent commutative U(1) gauge transport vs Non-Abelian SU(2)
       - QK-only SU(2) vs Full Gauge-Covariant QKV SU(2)
       - Strict causality verification on the fused Triton kernel
Models (8 layers, dim=384, 6 heads, head_dim=64, ~15.09M params each, native FP16 Tensor Cores):
  1. rope_matched     (Vanilla RoPE, mlp_hidden=1120 -> 15.09M params)
  2. abelian_zeroinit (Data-dependent commutative U(1) QKV, alpha_0=0.02, mlp_hidden=1088 -> 15.09M params)
  3. su2_qk_zeroinit  (Non-abelian SU(2) QK-only, NO V transport, alpha_0=0.02, mlp_hidden=1024 -> 15.09M params)
  4. su2_qkv_zeroinit (Full Gauge-Covariant Non-Abelian SU(2) QKV, alpha_0=0.02, mlp_hidden=1024 -> 15.09M params)
Corpus: 670 real Python source files (stdlib + torch.nn + numpy, strict file-level split, 11.2M train / 858k val)
"""

import copy
import inspect
import json
import math
import os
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
    roots = [
        os.path.dirname(os.__file__),
        os.path.dirname(inspect.getfile(torch.nn)),
        os.path.dirname(inspect.getfile(np)),
    ]
    files = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            if "__pycache__" in dirpath or "test" in dirpath.lower():
                continue
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    files.append(os.path.join(dirpath, fn))
    rng = np.random.RandomState(12345)
    files = sorted(set(files))
    rng.shuffle(files)

    chunks, total = [], 0
    for fp in files:
        try:
            txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            if len(txt) < 500 or len(txt) > 120_000:
                continue
            clean = "".join(c for c in txt if c == "\n" or c == "\t" or (32 <= ord(c) <= 126))
            if len(clean) >= 500:
                chunks.append(clean + "\n\n")
                total += len(clean) + 2
                if total >= max_chars:
                    break
        except Exception:
            continue

    n_val = max(10, int(0.08 * len(chunks)))
    train_text = "".join(chunks[n_val:])
    val_text = "".join(chunks[:n_val])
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


class MatchedGaugeAttention(nn.Module):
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
            self.gen_dim = 1 if mode == "abelian_zeroinit" else 3
            self.gauge_proj = nn.Linear(dim, n_heads * self.n_quats * self.gen_dim, bias=True)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)
            self.alpha = nn.Parameter(torch.full((1, n_heads, 1, self.n_quats, 1), init_alpha))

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

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.mode == "rope":
            q, k = self._apply_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            raw = self.gauge_proj(x).view(B, T, self.n_heads, self.n_quats, self.gen_dim).permute(0, 2, 1, 3, 4).float()
            base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
            if self.mode == "abelian_zeroinit":
                wx = base + self.alpha.float() * math.pi * torch.tanh(raw)
                z = torch.zeros_like(wx)
                omega = torch.cat([wx, z, z], dim=-1)
            else:
                base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
                omega = base_vec + self.alpha.float() * math.pi * torch.tanh(raw)

            q4 = q.view(B, self.n_heads, T, self.n_quats, 4)
            k4 = k.view(B, self.n_heads, T, self.n_quats, 4)
            v4 = v.view(B, self.n_heads, T, self.n_quats, 4)
            qr, kr, vr, w = fused_wilson_qkv(omega, q4, k4, v4)
            if self.mode == "su2_qk_zeroinit":
                out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), v, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
                out = fused_wilson_out(w, out.view(B, self.n_heads, T, self.n_quats, 4)).flatten(-2)

        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class MatchedCodeLM(nn.Module):
    def __init__(self, vocab_size, dim=384, n_layers=8, n_heads=6, mlp_hidden=1024, mode="rope", init_alpha=0.02):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": MatchedGaugeAttention(dim, n_heads, mode=mode, init_alpha=init_alpha),
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, mlp_hidden),
            })
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["attn"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


def test_causality_all():
    for mode, mh in [
        ("rope", 1120),
        ("abelian_zeroinit", 1088),
        ("su2_qk_zeroinit", 1024),
        ("su2_qkv_zeroinit", 1024),
    ]:
        set_seed(0)
        m = MatchedCodeLM(97, dim=192, n_layers=2, n_heads=3, mlp_hidden=mh // 2, mode=mode).to(DEVICE).eval()
        x = torch.randint(0, 97, (2, 32), device=DEVICE)
        with torch.no_grad():
            diff = (m(x)[:, :16] - m(x[:, :16])).abs().max().item()
        assert diff < 1e-4, f"Causality leak in {mode}: {diff}"
        print(f"[CAUSALITY PASS] {mode:17s} | max prefix diff = {diff:.2e}")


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
    print("=" * 78)
    print(f"R4 CONTROL 2: Exact 15.1M Param-Matched 4-Way Real Python Code LM (AMP={AMP_DTYPE})")
    print("=" * 78)
    test_causality_all()
    train_ids, val_ids, stoi = load_real_python_corpus()
    vocab_size = len(stoi)
    struct_ids = torch.tensor([stoi[c] for c in [")", "]", "}", ":", "\n"] if c in stoi], device=DEVICE)

    # Exact parameter matching (~15.09M params each!)
    configs = [
        ("rope_matched", "rope", 1120, 0.0),
        ("abelian_zeroinit", "abelian_zeroinit", 1088, 0.02),
        ("su2_qk_zeroinit", "su2_qk_zeroinit", 1024, 0.02),
        ("su2_qkv_zeroinit", "su2_qkv_zeroinit", 1024, 0.02),
    ]
    results = {}
    B, T, steps = 32, 256, 1200

    for label, mode, mlp_h, init_a in configs:
        set_seed(SEED)
        model = MatchedCodeLM(
            vocab_size=vocab_size, dim=384, n_layers=8, n_heads=6,
            mlp_hidden=mlp_h, mode=mode, init_alpha=init_a
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n--- Training [{label}] | EXACT params = {n_params:,} ({n_params/1e6:.3f}M) ---")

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
                print(f"  [{label:16s}] step {step:4d}/{steps} | train_ppl={math.exp(loss.item()):5.2f} | {tok_s/1e3:5.1f}k tok/s")

        torch.cuda.synchronize()
        elapsed = time.time() - t0
        tok_s = round((steps * B * T) / elapsed, 1)

        model.eval()
        val_ppl, struct_acc = {}, {}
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
            "params": n_params, "time_s": round(elapsed, 1), "tok_per_sec": tok_s,
            "val_ppl": val_ppl, "struct_acc": struct_acc, "w4a4_256": w4a4_256, "mean_alpha": mean_alpha,
        }
        print(
            f"  => [{label:16s}] {n_params/1e6:.3f}M ({elapsed:.1f}s, {tok_s/1e3:.1f}k tok/s) | "
            f"PPL={val_ppl} | struct={struct_acc} | W4A4@256={w4a4_256:.2f} | |alpha|={mean_alpha}"
        )

    with open("r4_15m_ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    ctxs = [256, 512, 1024]
    styles = {
        "rope_matched": ("RoPE Matched (15.09M)", "#6b7280", "--"),
        "abelian_zeroinit": ("Abelian U(1) QKV (15.09M)", "#f59e0b", "-."),
        "su2_qk_zeroinit": ("SU(2) QK-Only (15.09M)", "#3b82f6", ":"),
        "su2_qkv_zeroinit": ("SU(2) Full QKV (15.09M)", "#10b981", "-"),
    }

    ax = axes[0]
    for k, (lbl, col, ls) in styles.items():
        ax.plot(ctxs, [results[k]["val_ppl"][str(c)] for c in ctxs], marker="o", lw=2.4, ls=ls, color=col, label=lbl)
    ax.axvline(256, color="#ef4444", ls=":", alpha=0.7, label="Train ctx=256")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("15.1M Real Python Val PPL (Lower = Better)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for k, (lbl, col, ls) in styles.items():
        ax.plot(ctxs, [results[k]["struct_acc"][str(c)] for c in ctxs], marker="s", lw=2.4, ls=ls, color=col, label=lbl)
    ax.axvline(256, color="#ef4444", ls=":", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("Code Structure Acc (`) ] } : \\n`)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Exact Token Accuracy (%)")
    ax.grid(alpha=0.25)

    ax = axes[2]
    keys = ["rope_matched", "abelian_zeroinit", "su2_qk_zeroinit", "su2_qkv_zeroinit"]
    x = np.arange(len(keys))
    w = 0.35
    fps = [results[k]["val_ppl"]["256"] for k in keys]
    qs = [results[k]["w4a4_256"] for k in keys]
    ax.bar(x - w/2, fps, w, label="FP16 Val PPL", color="#3b82f6", alpha=0.85)
    ax.bar(x + w/2, qs, w, label="Post-Hoc W4A4 PTQ", color="#ef4444", alpha=0.85)
    for i, (f, q) in enumerate(zip(fps, qs)):
        ax.text(i - w/2, f + 0.04, f"{f:.2f}", ha="center", fontsize=8)
        ax.text(i + w/2, q + 0.04, f"{q:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["RoPE\nMatched", "Abelian\nU(1) QKV", "SU(2)\nQK-Only", "SU(2)\nFull QKV"], fontsize=8.5)
    ax.set_title("ctx=256 FP16 vs Post-Hoc W4A4 PTQ")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Round 4 Control 2: Exact 15.09M Parameter-Matched 4-Way Real Python Code LM", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r4_15m_ablation.png", bbox_inches="tight")
    print("DONE R4 15M ABLATION")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}) | AMP={AMP_DTYPE}")
    run()
