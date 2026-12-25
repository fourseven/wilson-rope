"""
Experiment 1: Yang-Mills Non-Abelian SU(2) Gauge-RoPE (Wilson Lines) vs RoPE
Tests:
  Axis A: Non-Abelian A_5 group state tracking (60 states, NC^1-complete, train L<=32, eval L=32/64/128/256)
  Axis B: TinyShakespeare / structured code-like char LM (perplexity + length extrapolation)
Models (parameter-matched 4-layer Llama-style backbone):
  1. RoPE (flat abelian U(1))
  2. Abelian U(1) Gauge-QKV (data-dependent, commutative 1-axis)
  3. SU(2) Gauge-QK (non-abelian Wilson line on Q, K only)
  4. SU(2) Gauge-QKV (full gauge-covariant parallel transport on Q, K, V + output)
"""

import json
import math
import os
import time
import urllib.request
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Quaternion / SU(2) primitives & exact parallel Wilson-line scan
# ---------------------------------------------------------------------------

def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions [..., 4] = (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def su2_exp(omega: torch.Tensor) -> torch.Tensor:
    """Map Lie algebra su(2) vector omega [..., 3] -> unit quaternion [..., 4].
    Uses half-angle phi = ||omega|| / 2 so omega = (2*theta, 0, 0) gives exact RoPE(theta).
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    half = 0.5 * theta
    # sinc-like factor sin(half)/theta = 0.5 * sin(half)/half
    scale = torch.where(
        theta > 1e-4,
        torch.sin(half) / theta,
        0.5 - (theta_sq / 48.0),
    )
    w = torch.cos(half)
    xyz = omega * scale
    return quat_normalize(torch.cat([w, xyz], dim=-1))


def wilson_line_scan(g: torch.Tensor) -> torch.Tensor:
    """Causal parallel Hillis-Steele prefix product in FP32:
       W_t = g_t * g_{t-1} * ... * g_0
    g: [B, H, T, K, 4] -> W: [B, H, T, K, 4]
    """
    orig_dtype = g.dtype
    w = g.float()
    T = w.shape[2]
    stride = 1
    while stride < T:
        left = w[:, :, stride:, :, :]
        right = w[:, :, :-stride, :, :]
        prod = quat_normalize(quat_mul(left, right))
        w = torch.cat([w[:, :, :stride, :, :], prod], dim=2)
        stride *= 2
    return w.to(orig_dtype)


def unit_test_wilson_line():
    """Verify exact non-abelian prefix cancellation, RoPE equivalence, and causality."""
    set_seed(0)
    B, H, T, K = 2, 2, 16, 4
    omega = torch.randn(B, H, T, K, 3) * 0.5
    g = su2_exp(omega)
    W = wilson_line_scan(g)

    # 1. Check unit norm
    norm_err = (W.norm(dim=-1) - 1.0).abs().max().item()
    assert norm_err < 1e-5, f"Unit norm error too large: {norm_err}"

    # 2. Check exact non-abelian cancellation: W_m * W_n^conj == g_m * ... * g_{n+1}
    m, n = 11, 4
    direct = g[:, :, m]
    for t in range(m - 1, n, -1):
        direct = quat_mul(direct, g[:, :, t])
    from_scan = quat_mul(W[:, :, m], quat_conj(W[:, :, n]))
    cancel_err = (direct - from_scan).abs().max().item()
    assert cancel_err < 1e-5, f"Wilson line cancellation failed: {cancel_err}"

    # 3. Check exact inner product identity: <W_m^dag q, W_n^dag k> == <q, (W_m W_n^dag) k>
    q = torch.randn(B, H, K, 4)
    k = torch.randn(B, H, K, 4)
    lhs = (quat_mul(quat_conj(W[:, :, m]), q) * quat_mul(quat_conj(W[:, :, n]), k)).sum(-1)
    rhs = (q * quat_mul(direct, k)).sum(-1)
    ip_err = (lhs - rhs).abs().max().item()
    assert ip_err < 1e-5, f"Inner product transport failed: {ip_err}"

    print(f"[UNIT TEST PASS] norm_err={norm_err:.2e}, cancel_err={cancel_err:.2e}, ip_err={ip_err:.2e}")


# ---------------------------------------------------------------------------
# Transformer Blocks (RoPE vs Abelian U(1) vs SU(2) QK vs SU(2) QKV)
# ---------------------------------------------------------------------------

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


class GaugeAttention(nn.Module):
    def __init__(self, dim, n_heads, mode="rope"):
        """
        mode:
          - 'rope': standard flat U(1) RoPE
          - 'abelian_qkv': data-dependent commutative U(1) gauge transport on Q, K, V + O
          - 'su2_qk': data-dependent non-abelian SU(2) Wilson line on Q, K only
          - 'su2_qkv': full gauge-covariant non-abelian SU(2) Wilson line on Q, K, V + O
        """
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim % 4 == 0
        self.n_quats = self.head_dim // 4
        self.mode = mode

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        # Base RoPE frequencies (half per quaternion block -> exact match to standard RoPE)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.n_quats).float() / self.n_quats))
        self.register_buffer("inv_freq", inv_freq)

        if mode != "rope":
            # Data-dependent Lie algebra generator
            gen_dim = 1 if mode == "abelian_qkv" else 3
            self.gen_dim = gen_dim
            self.gauge_proj = nn.Linear(dim, n_heads * self.n_quats * gen_dim, bias=True)
            # Initialize near zero so training starts smoothly near standard RoPE
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)

    def _apply_standard_rope(self, q, k):
        # q, k: [B, H, T, D]
        T = q.shape[2]
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        # Repeat each frequency twice to match 2D pairs in 4D blocks
        freqs = torch.einsum("t,k->tk", pos, self.inv_freq)  # [T, K]
        freqs = freqs.repeat_interleave(2, dim=-1)  # [T, D/2]
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        def rot(x):
            xf = x.float()
            x1, x2 = xf[..., 0::2], xf[..., 1::2]
            out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
            return out.flatten(-2).to(x.dtype)

        return rot(q), rot(k)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.mode == "rope":
            q, k = self._apply_standard_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Build local su(2) generator omega_t [B, H, T, K, 3]
            raw = self.gauge_proj(x).view(B, T, self.n_heads, self.n_quats, self.gen_dim)
            raw = raw.permute(0, 2, 1, 3, 4).float()  # [B, H, T, K, gen_dim]
            # Base drift along i-axis (2 * inv_freq -> exact RoPE(inv_freq))
            base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
            if self.mode == "abelian_qkv":
                wx = base + math.pi * torch.tanh(raw)
                zeros = torch.zeros_like(wx)
                omega = torch.cat([wx, zeros, zeros], dim=-1)
            else:
                # Allow full pi rotation per token in su(2)
                delta = math.pi * torch.tanh(raw)
                base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
                omega = base_vec + delta

            g = su2_exp(omega)  # [B, H, T, K, 4]
            W = wilson_line_scan(g)  # [B, H, T, K, 4]
            W_dag = quat_conj(W)

            qf = q.float().view(B, self.n_heads, T, self.n_quats, 4)
            kf = k.float().view(B, self.n_heads, T, self.n_quats, 4)
            q_rot = quat_mul(W_dag, qf).flatten(-2).to(q.dtype)
            k_rot = quat_mul(W_dag, kf).flatten(-2).to(k.dtype)

            if self.mode in ("abelian_qkv", "su2_qkv"):
                vf = v.float().view(B, self.n_heads, T, self.n_quats, 4)
                v_rot = quat_mul(W_dag, vf).flatten(-2).to(v.dtype)
                out = F.scaled_dot_product_attention(q_rot, k_rot, v_rot, is_causal=True)
                of = out.float().view(B, self.n_heads, T, self.n_quats, 4)
                out = quat_mul(W, of).flatten(-2).to(x.dtype)
            else:
                out = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, n_heads, mode="rope"):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GaugeAttention(dim, n_heads, mode=mode)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 8 / 3))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GaugeTransformer(nn.Module):
    def __init__(self, vocab_size, out_classes, dim=128, n_layers=4, n_heads=4, mode="rope"):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([Block(dim, n_heads, mode=mode) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, out_classes, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def test_causality(mode="su2_qkv"):
    set_seed(1)
    model = GaugeTransformer(16, 16, dim=64, n_layers=2, n_heads=2, mode=mode).eval()
    x = torch.randint(0, 16, (2, 20))
    with torch.no_grad():
        full = model(x)[:, :10]
        pref = model(x[:, :10])
    diff = (full - pref).abs().max().item()
    assert diff < 1e-5, f"Causality leak in {mode}: {diff}"
    print(f"[CAUSALITY PASS] {mode}: max prefix diff = {diff:.2e}")


# ---------------------------------------------------------------------------
# Task 1A: Non-Abelian A_5 Group State Tracking (NC^1-complete)
# ---------------------------------------------------------------------------

def build_a5_group():
    """Construct the 60 even permutations of {0,1,2,3,4} (the simple non-solvable group A_5)."""
    def is_even(p):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        return inv % 2 == 0

    elems = [p for p in permutations(range(5)) if is_even(p)]
    assert len(elems) == 60
    idx_map = {p: i for i, p in enumerate(elems)}

    def compose(p, q):
        # (p o q)(i) = p[q[i]]
        return tuple(p[q[i]] for i in range(5))

    mul_table = np.zeros((60, 60), dtype=np.int64)
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            mul_table[i, j] = idx_map[compose(p, q)]

    # Pick 12 generators (diverse 3-cycles and double transpositions + identity)
    # Using a rich generator subset of size 12 keeps mixing fast and nontrivial
    rng = np.random.RandomState(42)
    gens = np.array([0] + list(rng.choice(np.arange(1, 60), size=11, replace=False)), dtype=np.int64)
    return mul_table, gens


def sample_a5_batch(mul_table, gens, batch_size, seq_len, rng):
    """Input: [<BOS>=0, tok_1, ..., tok_{T-1}] where tok_t in 1..len(gens)
       Target: exact cumulative A_5 state (0..59) at every position t.
    """
    n_gens = len(gens)
    # Token 0 is BOS (applies identity = state 0)
    gen_idx = rng.randint(0, n_gens, size=(batch_size, seq_len - 1))
    tokens = np.zeros((batch_size, seq_len), dtype=np.int64)
    tokens[:, 1:] = gen_idx + 1  # shift by 1 for BOS

    states = np.zeros((batch_size, seq_len), dtype=np.int64)
    cur = np.zeros(batch_size, dtype=np.int64)  # identity = 0
    for t in range(1, seq_len):
        g = gens[gen_idx[:, t - 1]]
        cur = mul_table[g, cur]
        states[:, t] = cur
    return torch.from_numpy(tokens), torch.from_numpy(states)


def run_task_a5():
    print("\n" + "=" * 70)
    print("TASK 1A: Non-Abelian A_5 Group State Tracking (60 states, NC^1-complete)")
    print("Train L=32 -> Eval OOD L=32, 64, 128, 256")
    print("=" * 70)
    mul_table, gens = build_a5_group()
    vocab_size = len(gens) + 1  # BOS + 12 generators
    modes = ["rope", "abelian_qkv", "su2_qk", "su2_qkv"]
    results = {}

    for mode in modes:
        set_seed(SEED)
        model = GaugeTransformer(
            vocab_size=vocab_size, out_classes=60, dim=128, n_layers=3, n_heads=4, mode=mode
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        steps = 1200
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = np.random.RandomState(100)
        t0 = time.time()
        loss_hist = []

        model.train()
        for step in range(1, steps + 1):
            x, y = sample_a5_batch(mul_table, gens, batch_size=128, seq_len=32, rng=rng)
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            # Supervise all non-BOS positions
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, 60), y[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0 or step == 1:
                acc = (logits[:, 1:].argmax(-1) == y[:, 1:]).float().mean().item()
                loss_hist.append((step, loss.item(), acc))
                print(f"  [{mode:11s}] step {step:4d}/{steps} | loss={loss.item():.4f} | train_acc={acc*100:5.1f}%")

        # Eval across lengths 32, 64, 128, 256 (report both all-pos and last-quarter accuracy)
        model.eval()
        eval_rng = np.random.RandomState(999)
        length_acc = {}
        length_tail_acc = {}
        with torch.no_grad():
            for L in [32, 64, 128, 256]:
                correct_all, total_all = 0, 0
                correct_tail, total_tail = 0, 0
                for _ in range(8):
                    x, y = sample_a5_batch(mul_table, gens, batch_size=64, seq_len=L, rng=eval_rng)
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    preds = model(x).argmax(-1)
                    correct_all += (preds[:, 1:] == y[:, 1:]).sum().item()
                    total_all += y[:, 1:].numel()
                    tail = max(1, L // 4)
                    correct_tail += (preds[:, -tail:] == y[:, -tail:]).sum().item()
                    total_tail += y[:, -tail:].numel()
                length_acc[str(L)] = correct_all / total_all
                length_tail_acc[str(L)] = correct_tail / total_tail

        elapsed = time.time() - t0
        results[mode] = {
            "params": n_params,
            "time_s": round(elapsed, 1),
            "length_acc": length_acc,
            "length_tail_acc": length_tail_acc,
            "loss_hist": loss_hist,
        }
        print(
            f"  => [{mode:11s}] params={n_params:,} ({elapsed:.1f}s) | "
            + " | ".join(f"L={L}: {length_acc[str(L)]*100:5.1f}% (tail {length_tail_acc[str(L)]*100:5.1f}%)" for L in [32, 64, 128, 256])
        )
    return results


# ---------------------------------------------------------------------------
# Task 1B: Natural Language / TinyShakespeare Char-LM (PPL + Length Extrap)
# ---------------------------------------------------------------------------

def get_tinyshakespeare():
    path = "tinyshakespeare.txt"
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    text = open(path, "r", encoding="utf-8").read()
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def run_task_lm():
    print("\n" + "=" * 70)
    print("TASK 1B: TinyShakespeare Char-LM (Train ctx=128 -> Eval ctx=128, 256, 512)")
    print("=" * 70)
    train_data, val_data, vocab_size = get_tinyshakespeare()
    modes = ["rope", "abelian_qkv", "su2_qk", "su2_qkv"]
    results = {}

    for mode in modes:
        set_seed(SEED)
        model = GaugeTransformer(
            vocab_size=vocab_size, out_classes=vocab_size, dim=128, n_layers=4, n_heads=4, mode=mode
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05)
        steps = 800
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()

        model.train()
        B, T = 64, 128
        for step in range(1, steps + 1):
            ix = torch.randint(len(train_data) - T - 1, (B,))
            x = torch.stack([train_data[i:i + T] for i in ix]).to(DEVICE)
            y = torch.stack([train_data[i + 1:i + T + 1] for i in ix]).to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"  [{mode:11s}] step {step:4d}/{steps} | train_loss={loss.item():.4f} (ppl={math.exp(loss.item()):.2f})")

        model.eval()
        eval_ppl = {}
        with torch.no_grad():
            for ctx in [128, 256, 512]:
                losses = []
                # Fixed deterministic chunks from val_data
                n_chunks = min(32, (len(val_data) - 1) // ctx)
                for i in range(n_chunks):
                    s = i * ctx
                    x = val_data[s:s + ctx].unsqueeze(0).to(DEVICE)
                    y = val_data[s + 1:s + ctx + 1].unsqueeze(0).to(DEVICE)
                    logits = model(x)
                    losses.append(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)).item())
                eval_ppl[str(ctx)] = round(math.exp(float(np.mean(losses))), 3)

        elapsed = time.time() - t0
        results[mode] = {"params": n_params, "time_s": round(elapsed, 1), "val_ppl": eval_ppl}
        print(
            f"  => [{mode:11s}] ({elapsed:.1f}s) | "
            + " | ".join(f"ctx={c}: ppl={eval_ppl[str(c)]:.2f}" for c in [128, 256, 512])
        )
    return results


def plot_results(a5_res, lm_res):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)
    labels = {
        "rope": ("RoPE (flat U(1))", "#6b7280", "--"),
        "abelian_qkv": ("Abelian U(1) Gauge-QKV", "#f59e0b", "-."),
        "su2_qk": ("SU(2) Wilson-Line QK", "#3b82f6", "-"),
        "su2_qkv": ("SU(2) Gauge-Covariant QKV", "#10b981", "-"),
    }

    # Panel 1: A5 all-pos accuracy vs length
    ax = axes[0]
    Ls = [32, 64, 128, 256]
    for m, (lbl, col, ls) in labels.items():
        ys = [a5_res[m]["length_acc"][str(L)] * 100 for L in Ls]
        ax.plot(Ls, ys, marker="o", linewidth=2.2, linestyle=ls, color=col, label=lbl)
    ax.axvline(32, color="#ef4444", linestyle=":", alpha=0.7, label="Train L=32")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.set_ylim(-2, 105)
    ax.set_title("A5 Group Tracking (All Positions)")
    ax.set_xlabel("Sequence Length L (OOD > 32)")
    ax.set_ylabel("60-Way Exact State Acc (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: A5 tail-quarter accuracy vs length
    ax = axes[1]
    for m, (lbl, col, ls) in labels.items():
        ys = [a5_res[m]["length_tail_acc"][str(L)] * 100 for L in Ls]
        ax.plot(Ls, ys, marker="s", linewidth=2.2, linestyle=ls, color=col, label=lbl)
    ax.axvline(32, color="#ef4444", linestyle=":", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.set_ylim(-2, 105)
    ax.set_title("A5 Group Tracking (Final 25% Tail)")
    ax.set_xlabel("Sequence Length L (OOD > 32)")
    ax.set_ylabel("Tail Exact State Acc (%)")
    ax.grid(alpha=0.25)

    # Panel 3: TinyShakespeare Val PPL vs context length
    ax = axes[2]
    ctxs = [128, 256, 512]
    for m, (lbl, col, ls) in labels.items():
        ys = [lm_res[m]["val_ppl"][str(c)] for c in ctxs]
        ax.plot(ctxs, ys, marker="o", linewidth=2.2, linestyle=ls, color=col, label=lbl)
    ax.axvline(128, color="#ef4444", linestyle=":", alpha=0.7, label="Train ctx=128")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("TinyShakespeare Char-LM (Lower = Better)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Exp 1: Yang-Mills Non-Abelian SU(2) Gauge-RoPE (Wilson Lines)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("exp1_gauge_rope.png", bbox_inches="tight")
    print("Saved exp1_gauge_rope.png")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    unit_test_wilson_line()
    for m in ["rope", "abelian_qkv", "su2_qk", "su2_qkv"]:
        test_causality(m)
    a5_res = run_task_a5()
    lm_res = run_task_lm()
    out = {"a5": a5_res, "lm": lm_res}
    with open("exp1_gauge_rope.json", "w") as f:
        json.dump(out, f, indent=2)
    plot_results(a5_res, lm_res)
    print("DONE EXP 1")
