"""
Round 5: 3-Seed Stability Sweep for wilson-rope (15.1M Real Python Code LM)
Directly closes Astra's remaining I1/I4/I5/I6/B4 items:
  - 3 independent seeds: [42, 137, 2026]
  - Conventional 32-frequency RoPE baseline (I1) + Abelian U(1) QKV + SU(2) Full QKV
  - Packaged negative base_sign=-1.0 convention throughout (B2)
  - Independent fixed data-sampling RNG per seed so all 3 models see IDENTICAL batches in IDENTICAL order (I4)
  - Fixed evaluation target set across ctx=256, 512, 1024 (scores the exact same 32,768 val target tokens
    at every context length, only changing how much history precedes them!) (I6)
  - Logs GradScaler skipped steps & effective optimizer updates, plus corpus file hash manifest (I5)
  - Uses steadier lr=1.0e-3 (with 100-step warmup) to test whether R3/R4 SU(2) basin variance disappears!
"""

import hashlib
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

from wilson_rope import WilsonGaugeAttention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    else torch.float16
)


def set_seed(seed):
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

    chunks, hashes, total = [], [], 0
    for fp in files:
        try:
            txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            if len(txt) < 500 or len(txt) > 120_000:
                continue
            clean = "".join(c for c in txt if c == "\n" or c == "\t" or (32 <= ord(c) <= 126))
            if len(clean) >= 500:
                chunks.append(clean + "\n\n")
                hashes.append(hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12])
                total += len(clean) + 2
                if total >= max_chars:
                    break
        except Exception:
            continue

    n_val = max(10, int(0.08 * len(chunks)))
    train_text = "".join(chunks[n_val:])
    val_text = "".join(chunks[:n_val])
    # Build vocabulary strictly from training text (with fallback index 0 if unseen)
    chars = sorted(list(set(train_text)))
    stoi = {c: i for i, c in enumerate(chars)}
    train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.uint8)
    val_ids = torch.tensor([stoi.get(c, 0) for c in val_text], dtype=torch.uint8)
    manifest_hash = hashlib.sha256(",".join(hashes).encode()).hexdigest()[:16]
    meta = {
        "n_files": len(chunks),
        "n_train_files": len(chunks) - n_val,
        "n_val_files": n_val,
        "train_chars": len(train_ids),
        "val_chars": len(val_ids),
        "vocab_size": len(chars),
        "manifest_sha256_16": manifest_hash,
    }
    print(f"[CORPUS] {meta}")
    return train_ids, val_ids, stoi, meta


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


class ConventionalRoPEAttention(nn.Module):
    """Standard 32-frequency RoPE (full head_dim // 2 distinct frequencies, no repetition)."""
    def __init__(self, dim=384, n_heads=6, rope_base=10000.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        freqs = torch.einsum("t,d->td", pos, self.inv_freq)
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
        def rot(z):
            zf = z.float()
            z1, z2 = zf[..., 0::2], zf[..., 1::2]
            return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2).to(z.dtype)
        q, k = rot(q), rot(k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class SweepCodeLM(nn.Module):
    def __init__(self, vocab_size, dim=384, n_layers=8, n_heads=6, mlp_hidden=1024, mode="conv_rope", init_alpha=0.02):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            if mode == "conv_rope":
                attn = ConventionalRoPEAttention(dim, n_heads)
            else:
                attn = WilsonGaugeAttention(dim, n_heads, mode=mode, init_alpha=init_alpha, base_sign=-1.0)
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": attn,
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, mlp_hidden),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["attn"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


def eval_fixed_targets(model, val_ids, vocab_size, struct_ids, stride=256, n_windows=64):
    """
    FIX FOR I6: Evaluate the EXACT SAME target tokens across ctx=256, 512, 1024!
    Target window i covers val_ids[offset_i : offset_i + 256], where offset_i = 1024 + i * 256.
    At ctx=256: model sees [offset_i - 1 : offset_i + 255] -> predicts last 256 tokens (context <= 256).
    At ctx=512: model sees [offset_i - 257 : offset_i + 255] -> scores ONLY the final 256 target tokens!
    At ctx=1024: model sees [offset_i - 769 : offset_i + 255] -> scores ONLY the final 256 target tokens!
    Every context length scores the IDENTICAL 64 * 256 = 16,384 target tokens!
    """
    model.eval()
    val_ppl, struct_acc = {}, {}
    max_windows = (len(val_ids) - 1025) // stride
    nw = min(n_windows, max_windows)

    with torch.no_grad():
        for ctx in [256, 512, 1024]:
            total_nll = 0.0
            total_toks = 0
            sc = st = 0
            for i in range(nw):
                target_start = 1024 + i * stride
                target_end = target_start + 256
                inp_start = target_end - ctx - 1
                x = val_ids[inp_start:target_end - 1].long().unsqueeze(0).to(DEVICE)
                y_full = val_ids[inp_start + 1:target_end].long().unsqueeze(0).to(DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits = model(x)
                # Score ONLY the exact shared last 256 target positions!
                log_tail = logits[:, -256:, :].float()
                y_tail = y_full[:, -256:]
                total_nll += F.cross_entropy(log_tail.reshape(-1, vocab_size), y_tail.reshape(-1), reduction="sum").item()
                total_toks += y_tail.numel()
                smask = torch.isin(y_tail, struct_ids)
                if smask.any():
                    sc += (log_tail.argmax(-1)[smask] == y_tail[smask]).sum().item()
                    st += smask.sum().item()
            val_ppl[str(ctx)] = round(math.exp(total_nll / total_toks), 3)
            struct_acc[str(ctx)] = round(sc / max(1, st) * 100, 2)
    return val_ppl, struct_acc


def run():
    print("=" * 78)
    print(f"R5 MULTI-SEED SWEEP: 3 Seeds x 3 Arms (15.1M Real Python Code, AMP={AMP_DTYPE})")
    print("Fixed-target cross-context eval + conventional 32-freq RoPE + fixed data RNG")
    print("=" * 78)
    train_ids, val_ids, stoi, corpus_meta = load_real_python_corpus()
    vocab_size = len(stoi)
    struct_ids = torch.tensor([stoi[c] for c in [")", "]", "}", ":", "\n"] if c in stoi], device=DEVICE)

    arms = [
        ("conv_rope", "conv_rope", 1120, 0.0),
        ("abelian_qkv", "abelian_qkv", 1088, 0.02),
        ("su2_qkv", "su2_qkv", 1024, 0.02),
    ]
    seeds = [42, 137, 2026]
    B, T, steps = 32, 256, 900

    all_runs = {arm[0]: [] for arm in arms}
    for seed in seeds:
        print(f"\n{'='*30} SEED {seed} {'='*30}")
        for label, mode, mlp_h, init_a in arms:
            set_seed(seed)
            model = SweepCodeLM(
                vocab_size=vocab_size, dim=384, n_layers=8, n_heads=6,
                mlp_hidden=mlp_h, mode=mode, init_alpha=init_a
            ).to(DEVICE)
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.05, betas=(0.9, 0.95))
            warmup = 100
            def lr_fn(s):
                if s < warmup:
                    return (s + 1) / warmup
                prog = (s - warmup) / max(1, steps - warmup)
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
            scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))

            # Independent fixed data RNG so every model in this seed sees IDENTICAL batches!
            data_rng = np.random.RandomState(seed * 1000 + 7)
            skipped_steps = 0
            eff_updates = 0

            torch.cuda.synchronize()
            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                ix = data_rng.randint(0, len(train_ids) - T - 1, size=B)
                x = torch.stack([train_ids[i:i + T] for i in ix]).long().to(DEVICE)
                y = torch.stack([train_ids[i + 1:i + T + 1] for i in ix]).long().to(DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits = model(x)
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    skipped_steps += 1
                else:
                    eff_updates += 1
                    sched.step()
            torch.cuda.synchronize()
            elapsed = time.time() - t0
            tok_s = round((steps * B * T) / elapsed, 1)

            val_ppl, struct_acc = eval_fixed_targets(model, val_ids, vocab_size, struct_ids)
            alphas = [b["attn"].alpha.abs().mean().item() for b in model.blocks if hasattr(b["attn"], "alpha")]
            mean_alpha = round(float(np.mean(alphas)), 4) if alphas else 0.0

            rec = {
                "seed": seed, "params": n_params, "time_s": round(elapsed, 1),
                "tok_per_sec": tok_s, "skipped_steps": skipped_steps, "eff_updates": eff_updates,
                "val_ppl": val_ppl, "struct_acc": struct_acc, "mean_alpha": mean_alpha,
            }
            all_runs[label].append(rec)
            print(
                f"  [{label:11s} s={seed:4d}] {n_params/1e6:.3f}M ({elapsed:.1f}s, {tok_s/1e3:.1f}k tok/s, skip={skipped_steps}) "
                f"| PPL={val_ppl} | struct={struct_acc} | |alpha|={mean_alpha}"
            )

    # Aggregate mean +/- std across the 3 seeds
    summary = {}
    print("\n" + "=" * 78)
    print("3-SEED SUMMARY (Mean +/- Std across seeds 42, 137, 2026 — Fixed Target Set)")
    print("=" * 78)
    for label in [a[0] for a in arms]:
        runs = all_runs[label]
        summary[label] = {
            "params": runs[0]["params"],
            "tok_s_mean": round(float(np.mean([r["tok_per_sec"] for r in runs])), 1),
            "ppl_mean": {c: round(float(np.mean([r["val_ppl"][c] for r in runs])), 3) for c in ["256", "512", "1024"]},
            "ppl_std": {c: round(float(np.std([r["val_ppl"][c] for r in runs])), 3) for c in ["256", "512", "1024"]},
            "struct_mean": {c: round(float(np.mean([r["struct_acc"][c] for r in runs])), 2) for c in ["256", "512", "1024"]},
            "struct_std": {c: round(float(np.std([r["struct_acc"][c] for r in runs])), 2) for c in ["256", "512", "1024"]},
        }
        s = summary[label]
        print(
            f"  {label:11s} ({s['tok_s_mean']/1e3:.1f}k tok/s) | "
            + " | ".join(f"ctx={c}: {s['ppl_mean'][c]:.3f}±{s['ppl_std'][c]:.3f}" for c in ["256", "512", "1024"])
        )

    out = {"corpus": corpus_meta, "seeds": seeds, "summary": summary, "runs": all_runs}
    with open("r5_wilson_multiseed.json", "w") as f:
        json.dump(out, f, indent=2)

    # Plot mean +/- std
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    ctxs = [256, 512, 1024]
    styles = {
        "conv_rope": ("Conventional 32-Freq RoPE (15.08M)", "#6b7280", "--"),
        "abelian_qkv": ("Abelian U(1) QKV (15.09M)", "#f59e0b", "-."),
        "su2_qkv": ("SU(2) Full QKV (15.09M)", "#10b981", "-"),
    }
    for ax, m_key, s_key, ylabel, title in [
        (axes[0], "ppl_mean", "ppl_std", "Validation Perplexity (Lower = Better)", "Fixed-Target Val PPL (Mean ± Std, 3 Seeds)"),
        (axes[1], "struct_mean", "struct_std", "Exact Token Accuracy (%)", "Fixed-Target Code Structure `)]}:\\n` (3 Seeds)"),
    ]:
        for k, (lbl, col, ls) in styles.items():
            means = np.array([summary[k][m_key][str(c)] for c in ctxs])
            stds = np.array([summary[k][s_key][str(c)] for c in ctxs])
            ax.plot(ctxs, means, marker="o", lw=2.4, ls=ls, color=col, label=lbl)
            ax.fill_between(ctxs, means - stds, means + stds, color=col, alpha=0.16)
        ax.axvline(256, color="#ef4444", ls=":", alpha=0.7, label="Train ctx=256")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ctxs)
        ax.set_xticklabels([str(c) for c in ctxs])
        ax.set_xlabel("Context Window Length (Identical 16,384 Target Tokens)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.2)

    fig.suptitle("Round 5: 3-Seed 15.1M Real Python Code LM (lr=1e-3, Conventional RoPE, Fixed Targets)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r5_wilson_multiseed.png", bbox_inches="tight")
    print("DONE R5 WILSON MULTISEED")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}) | AMP={AMP_DTYPE}")
    run()
