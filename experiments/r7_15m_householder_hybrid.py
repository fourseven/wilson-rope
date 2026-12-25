"""
Round 7: Strictly Controlled 15.1M Real Python Code LM Showdown (Zero Short-Conv Confounder!)
Races 5 parameter-matched (~15.1M, 8L d=384, H=6) models on the exact R5 fixed-target protocol
(identical 16,384 validation targets scored at ctx=256, 512, and 1024; identical per-step batch RNG):

  1. `conv_rope`      : Conventional 32-frequency RoPE (pure attention baseline)
  2. `su2_triton`     : wilson-rope SU(2) Full QKV (Fused Triton, det=+1)
  3. `o8_triton`      : HouseholderWYGaugeAttention O(8) (Register-Resident Fused Triton, det=+-1)
  4. `wy_rnn_noconv`  : HouseholderWYRecurrentMixer (beta in [0, 2], use_conv=False — zero conv confounder!)
  5. `hybrid_wy_o8`   : Alternating 4x WY-RNN (even layers, no-conv) + 4x O(8) Gauge-Attention (odd layers)
                        (2x smaller KV cache than full Transformer, combining O(1) WY state + O(8) attention!)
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

from wilson_rope import (
    HAS_TRITON,
    HouseholderWYGaugeAttention,
    HouseholderWYRecurrentMixer,
    WilsonGaugeAttention,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)
    else torch.float16
)
os.makedirs("results", exist_ok=True)


def set_seed(seed=42):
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
    chars = sorted(list(set(train_text)))
    stoi = {c: i for i, c in enumerate(chars)}
    train_ids = torch.tensor([stoi[c] for c in train_text], dtype=torch.uint8)
    val_ids = torch.tensor([stoi.get(c, 0) for c in val_text], dtype=torch.uint8)
    meta = {
        "n_files": len(chunks),
        "train_chars": len(train_ids),
        "val_chars": len(val_ids),
        "vocab_size": len(chars),
        "manifest_sha256_16": hashlib.sha256(",".join(hashes).encode()).hexdigest()[:16],
    }
    print(f"[CORPUS] {meta}", flush=True)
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


class R7CodeLM(nn.Module):
    def __init__(self, vocab_size, dim=384, n_layers=8, n_heads=6, mlp_hidden=1024, mode="o8_triton"):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList()
        for layer_i in range(n_layers):
            if mode == "conv_rope":
                mixer = ConventionalRoPEAttention(dim, n_heads)
            elif mode == "su2_triton":
                mixer = WilsonGaugeAttention(dim, n_heads, mode="su2_qkv", init_alpha=0.02, base_sign=-1.0)
            elif mode == "o8_triton":
                mixer = HouseholderWYGaugeAttention(dim, n_heads, block_d=8, use_base_rope=True, init_alpha=0.05)
            elif mode == "wy_rnn_noconv":
                mixer = HouseholderWYRecurrentMixer(dim, n_heads, chunk_size=32, use_conv=False)
            elif mode == "hybrid_wy_o8":
                if layer_i % 2 == 0:
                    mixer = HouseholderWYRecurrentMixer(dim, n_heads, chunk_size=32, use_conv=False)
                else:
                    mixer = HouseholderWYGaugeAttention(dim, n_heads, block_d=8, use_base_rope=True, init_alpha=0.05)
            else:
                raise ValueError(mode)
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(dim),
                "mixer": mixer,
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, mlp_hidden),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["mixer"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


def eval_fixed_targets(model, val_ids, vocab_size, struct_ids, stride=256, n_windows=64):
    model.eval()
    val_ppl, struct_acc = {}, {}
    max_windows = (len(val_ids) - 1025) // stride
    nw = min(n_windows, max_windows)
    with torch.no_grad():
        for ctx in [256, 512, 1024]:
            total_nll, total_toks, sc, st = 0.0, 0, 0, 0
            for i in range(nw):
                target_start = 1024 + i * stride
                target_end = target_start + 256
                inp_start = target_end - ctx - 1
                x = val_ids[inp_start:target_end - 1].long().unsqueeze(0).to(DEVICE)
                y_full = val_ids[inp_start + 1:target_end].long().unsqueeze(0).to(DEVICE)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    logits = model(x)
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
    print(f"R7 15.1M CONTROLLED SHOWDOWN (Zero Conv Confounder, HAS_TRITON={HAS_TRITON}, AMP={AMP_DTYPE})")
    print("Fixed-target cross-context eval across ctx=256 / 512 / 1024 (16,384 identical targets)")
    print("=" * 78)
    train_ids, val_ids, stoi, meta = load_real_python_corpus()
    vocab_size = len(stoi)
    struct_ids = torch.tensor([stoi[c] for c in [")", "]", "}", ":", "\n"] if c in stoi], device=DEVICE)

    # Tightly parameter-matched ~15.08M across ALL 5 arms!
    arms = [
        ("conv_rope",     1120),
        ("su2_triton",    1024),
        ("o8_triton",      992),
        ("wy_rnn_noconv",  992),
        ("hybrid_wy_o8",   992),
    ]
    B, T, steps = 32, 256, 900
    use_scaler = (AMP_DTYPE == torch.float16)

    results = {"corpus": meta, "arms": {}}
    for mode, mlp_h in arms:
        set_seed(42)
        data_rng = np.random.RandomState(2026)
        model = R7CodeLM(vocab_size=vocab_size, dim=384, n_layers=8, n_heads=6, mlp_hidden=mlp_h, mode=mode).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.05, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        warmup = 100
        def lr_fn(s):
            if s < warmup:
                return (s + 1) / warmup
            prog = (s - warmup) / max(1, steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        max_start = len(train_ids) - T - 2
        torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        skipped = 0
        for step in range(1, steps + 1):
            starts = data_rng.randint(0, max_start, size=B)
            x = torch.stack([train_ids[s:s+T] for s in starts]).long().to(DEVICE, non_blocking=True)
            y = torch.stack([train_ids[s+1:s+T+1] for s in starts]).long().to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            if use_scaler:
                sb = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < sb:
                    skipped += 1
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if step in (300, 600, steps):
                print(f"  [{mode:14s}] step {step:3d}/{steps} | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(), 10)):.2f}", flush=True)

        torch.cuda.synchronize()
        elapsed = time.time() - t0
        tok_s = (B * T * steps) / elapsed
        val_ppl, struct_acc = eval_fixed_targets(model, val_ids, vocab_size, struct_ids)
        results["arms"][mode] = {
            "params": n_params,
            "train_sec": round(elapsed, 1),
            "tok_per_sec": round(tok_s, 0),
            "skipped_steps": skipped,
            "val_ppl": val_ppl,
            "struct_acc": struct_acc,
        }
        print(
            f"==> {mode:14s} ({n_params/1e6:.2f}M, {tok_s/1e3:5.1f}k tok/s, skips={skipped}) | "
            f"PPL 256/512/1024 = {val_ppl['256']} / {val_ppl['512']} / {val_ppl['1024']} | "
            f"Struct = {struct_acc['256']}% / {struct_acc['512']}% / {struct_acc['1024']}%",
            flush=True,
        )

    with open("results/r7_15m_householder_hybrid.json", "w") as f:
        json.dump(results, f, indent=2)
    plot_results(results)
    print("DONE R7 15.1M SHOWDOWN!")


def plot_results(results):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {
        "conv_rope": "#6b7280",
        "su2_triton": "#2563eb",
        "o8_triton": "#7c3aed",
        "wy_rnn_noconv": "#059669",
        "hybrid_wy_o8": "#d97706",
    }
    labels = {
        "conv_rope": "Conv. 32-Freq RoPE",
        "su2_triton": "SU(2) Full QKV (Triton)",
        "o8_triton": "O(8) Householder-WY (Triton)",
        "wy_rnn_noconv": "WY-RNN (No Conv, O(1) Mem)",
        "hybrid_wy_o8": "Hybrid WY-RNN + O(8) Attn",
    }
    ctxs = [256, 512, 1024]

    for k, d in results["arms"].items():
        axes[0].plot(ctxs, [d["val_ppl"][str(c)] for c in ctxs], "o-", linewidth=2.4, color=colors[k], label=labels[k])
        axes[1].plot(ctxs, [d["struct_acc"][str(c)] for c in ctxs], "s-", linewidth=2.4, color=colors[k], label=labels[k])

    for ax, ylabel, title in [
        (axes[0], "Validation Perplexity (Lower = Better)", "Fixed-Target PPL Across Context (256 -> 1024)"),
        (axes[1], "Code Structure Token Acc % (Higher = Better)", "Syntax Structure `)]}:\\n` Accuracy (256 -> 1024)"),
    ]:
        ax.set_xscale("log", base=2); ax.set_xticks(ctxs); ax.set_xticklabels(["256\n(ID)", "512\n(2x OOD)", "1024\n(4x OOD)"])
        ax.set_xlabel("Context Length (Identical 16,384 Targets)")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(fontsize=7.8); ax.grid(True, alpha=0.35)

    # Panel 3: End-to-End Training Throughput vs 4x OOD PPL
    ax = axes[2]
    for k, d in results["arms"].items():
        ax.scatter(d["tok_per_sec"] / 1e3, d["val_ppl"]["1024"], s=140, color=colors[k], edgecolors="black", linewidth=0.8, zorder=4)
        ax.annotate(f"{labels[k]}\n({d['val_ppl']['1024']:.2f} @ {d['tok_per_sec']/1e3:.0f}k/s)",
                    (d["tok_per_sec"] / 1e3, d["val_ppl"]["1024"] + 0.18), fontsize=7.5, ha="center", fontweight="bold", color=colors[k])
    ax.set_xlabel("End-to-End Training Throughput (k tok/s, FP16 T4)")
    ax.set_ylabel("4x OOD Validation PPL (ctx=1024)")
    ax.set_title("Speed vs 4x OOD Quality Frontier (15.1M)")
    ax.grid(True, alpha=0.35)

    fig.suptitle("Round 7: Strictly Conv-Matched 15.1M Real Python Code LM (Zero Short-Conv Confounder)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("results/r7_15m_householder_hybrid.png", dpi=160)
    print("Saved results/r7_15m_householder_hybrid.png", flush=True)


if __name__ == "__main__":
    run()
