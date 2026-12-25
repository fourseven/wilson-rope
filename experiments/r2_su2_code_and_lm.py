"""
Round 2 Main Event Part 1: SU(2) Gauge-Covariant Wilson-Line Attention
  Task A: Realistic Mini-Python Variable-Swap & Cyclic-Shift Execution Trace
          Multi-token statements: `SWAP a b ;`, `ROT3 a b c ;`, `NOP a ;` -> `PRINT a..e`
          (Layer 1 must parse 4-token statements; Layers 2-3 must track non-abelian permutation state!)
          Train: 4..12 statements (~25..65 tokens) -> Eval OOD: 12, 24, 48, 96 statements (up to ~420 tokens!)
  Task B: Fixing In-Dist TinyShakespeare LM Gap via Zero-Init Curvature Gate & Hybrid Heads
          Tests FP32 Val PPL (ctx=128, 256, 512) + Causal Post-Training W4A4 Quantization.
"""

import copy
import json
import math
import os
import time
import urllib.request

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
# Quaternion / SU(2) Wilson Line primitives
# ---------------------------------------------------------------------------

def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    half = 0.5 * theta
    scale = torch.where(theta > 1e-4, torch.sin(half) / theta, 0.5 - (theta_sq / 48.0))
    return quat_normalize(torch.cat([torch.cos(half), omega * scale], dim=-1))


def wilson_line_scan(g: torch.Tensor) -> torch.Tensor:
    orig_dtype = g.dtype
    w = g.float()
    T = w.shape[2]
    stride = 1
    while stride < T:
        prod = quat_normalize(quat_mul(w[:, :, stride:], w[:, :, :-stride]))
        w = torch.cat([w[:, :, :stride], prod], dim=2)
        stride *= 2
    return w.to(orig_dtype)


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


class GaugeAttentionR2(nn.Module):
    def __init__(self, dim, n_heads=4, mode="rope", init_alpha=0.05):
        """
        mode:
          - 'rope': standard flat U(1) RoPE
          - 'abelian_qkv': data-dependent commutative U(1) gauge QKV
          - 'su2_qkv': full non-abelian SU(2) gauge-covariant QKV with learnable curvature gate alpha
          - 'su2_hybrid': half heads pure flat RoPE (local syntax), half heads SU(2) gauge-covariant QKV
        """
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
            self.n_gauge_heads = n_heads // 2 if mode == "su2_hybrid" else n_heads
            self.gen_dim = 1 if mode == "abelian_qkv" else 3
            self.gauge_proj = nn.Linear(dim, self.n_gauge_heads * self.n_quats * self.gen_dim, bias=True)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)
            # Learnable curvature gate alpha: starts small so training begins near exact RoPE!
            self.alpha = nn.Parameter(torch.full((1, self.n_gauge_heads, 1, self.n_quats, 1), init_alpha))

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

    def _apply_gauge_subset(self, x, q, k, v):
        B, Hg, T, D = q.shape
        raw = self.gauge_proj(x).view(B, T, Hg, self.n_quats, self.gen_dim).permute(0, 2, 1, 3, 4).float()
        base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
        gate = self.alpha.float()  # unconstrained learnable curvature amplitude
        if self.mode == "abelian_qkv":
            wx = base + gate * math.pi * torch.tanh(raw)
            z = torch.zeros_like(wx)
            omega = torch.cat([wx, z, z], dim=-1)
        else:
            delta = gate * math.pi * torch.tanh(raw)
            base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
            omega = base_vec + delta

        W = wilson_line_scan(su2_exp(omega))
        W_dag = quat_conj(W)
        qf = q.float().view(B, Hg, T, self.n_quats, 4)
        kf = k.float().view(B, Hg, T, self.n_quats, 4)
        vf = v.float().view(B, Hg, T, self.n_quats, 4)

        q_r = quat_mul(W_dag, qf).flatten(-2).to(q.dtype)
        k_r = quat_mul(W_dag, kf).flatten(-2).to(k.dtype)
        v_r = quat_mul(W_dag, vf).flatten(-2).to(v.dtype)
        out = F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=True)
        out = quat_mul(W, out.float().view(B, Hg, T, self.n_quats, 4)).flatten(-2).to(x.dtype)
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
            h_rope = self.n_heads - self.n_gauge_heads
            qr, kr = self._apply_rope(q[:, :h_rope], k[:, :h_rope])
            out_r = F.scaled_dot_product_attention(qr, kr, v[:, :h_rope], is_causal=True)
            out_g = self._apply_gauge_subset(x, q[:, h_rope:], k[:, h_rope:], v[:, h_rope:])
            out = torch.cat([out_r, out_g], dim=1)
        else:
            out = self._apply_gauge_subset(x, q, k, v)

        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class GaugeLM(nn.Module):
    def __init__(self, vocab_size, out_classes, dim=128, n_layers=4, n_heads=4, mode="rope", init_alpha=0.05):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": GaugeAttentionR2(dim, n_heads, mode=mode, init_alpha=init_alpha),
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, int(dim * 8 / 3)),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, out_classes, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["attn"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


# ---------------------------------------------------------------------------
# Task A: Realistic Multi-Token Mini-Python Execution Trace
# ---------------------------------------------------------------------------
# Vocab:
#   0: INIT, 1: SWAP, 2: ROT3, 3: NOP, 4: SEMI (;), 5: PRINT
#   6..10: vars a, b, c, d, e
#   11..15: literal values 0..4 (for PRINT answers, or we supervise 5-way class directly)
# Each statement is 4 tokens:
#   SWAP v1 v2 ;      -> state[v1], state[v2] = state[v2], state[v1]
#   ROT3 v1 v2 v3     -> state[v1], state[v2], state[v3] = state[v2], state[v3], state[v1]
#   NOP  v1 v2 ;      -> no-op distractor comment
# At the end: PRINT a PRINT b PRINT c PRINT d PRINT e (10 tokens; supervise at each var token!)

def sample_python_trace_batch(batch_size, n_stmts, rng):
    """Multi-token program execution benchmark.
    Every sequence has length: 1 (INIT) + 4*n_stmts + 10 (5 PRINT queries).
    """
    seq_len = 1 + 4 * n_stmts + 10
    seq = np.zeros((batch_size, seq_len), dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)

    for b in range(batch_size):
        state = [0, 1, 2, 3, 4]  # initial values: a=0, b=1, c=2, d=3, e=4
        seq[b, 0] = 0  # INIT
        pos = 1
        for _ in range(n_stmts):
            op = rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20])
            if op == 1:  # SWAP v1 v2 ;
                v1, v2 = rng.choice(5, size=2, replace=False)
                seq[b, pos:pos + 4] = [1, 6 + v1, 6 + v2, 4]
                state[v1], state[v2] = state[v2], state[v1]
            elif op == 2:  # ROT3 v1 v2 v3
                v1, v2, v3 = rng.choice(5, size=3, replace=False)
                seq[b, pos:pos + 4] = [2, 6 + v1, 6 + v2, 6 + v3]
                state[v1], state[v2], state[v3] = state[v2], state[v3], state[v1]
            else:  # NOP v1 v2 ;
                v1, v2 = rng.choice(5, size=2, replace=False)
                seq[b, pos:pos + 4] = [3, 6 + v1, 6 + v2, 4]
            pos += 4

        # Query all 5 variables in random order
        for vi in rng.permutation(5):
            seq[b, pos] = 5  # PRINT
            seq[b, pos + 1] = 6 + vi
            targets[b, pos + 1] = state[vi]
            pos += 2

    return torch.from_numpy(seq), torch.from_numpy(targets)


def run_task_python():
    print("=" * 74)
    print("TASK A: Multi-Token Mini-Python Variable Execution Trace (a..e swaps/rot3/nop)")
    print("Train: 4..12 statements (~25..59 toks) -> Eval OOD: 12, 24, 48, 80 stmts (~331 toks)")
    print("=" * 74)
    modes = [
        ("rope", "rope", 0.0),
        ("abelian_qkv", "abelian_qkv", 0.5),
        ("su2_qkv", "su2_qkv", 0.5),
    ]
    results = {}

    for label, mode, alpha in modes:
        set_seed(SEED)
        model = GaugeLM(vocab_size=12, out_classes=5, dim=128, n_layers=4, n_heads=4, mode=mode, init_alpha=alpha).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        steps = 1600
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = np.random.RandomState(42)
        t0 = time.time()

        model.train()
        for step in range(1, steps + 1):
            n_st = int(rng.randint(4, 13))
            x, y = sample_python_trace_batch(96, n_st, rng)
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 5), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 400 == 0:
                m = y != -100
                acc = (logits.argmax(-1)[m] == y[m]).float().mean().item()
                print(f"  [{label:11s}] step {step:4d}/{steps} | loss={loss.item():.4f} | train_acc={acc*100:5.1f}%")

        model.eval()
        eval_rng = np.random.RandomState(999)
        acc_by_st = {}
        exact_prog_by_st = {}
        with torch.no_grad():
            for n_st in [8, 12, 24, 48, 80]:
                c_var = t_var = c_prog = t_prog = 0
                for _ in range(8):
                    x, y = sample_python_trace_batch(64, n_st, eval_rng)
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    preds = model(x).argmax(-1)
                    m = y != -100
                    c_var += (preds[m] == y[m]).sum().item()
                    t_var += m.sum().item()
                    # Exact all-5-vars match per program
                    match = ((preds == y) | (~m)).all(dim=1)
                    c_prog += match.sum().item()
                    t_prog += x.shape[0]
                acc_by_st[str(n_st)] = round(c_var / t_var * 100, 2)
                exact_prog_by_st[str(n_st)] = round(c_prog / t_prog * 100, 2)

        elapsed = time.time() - t0
        results[label] = {
            "params": n_params, "time_s": round(elapsed, 1),
            "var_acc": acc_by_st, "exact_prog_acc": exact_prog_by_st,
        }
        print(f"  => [{label:11s}] ({elapsed:.1f}s) | var_acc={acc_by_st} | exact_5var={exact_prog_by_st}")
    return results


# ---------------------------------------------------------------------------
# Task B: Zero-Init & Hybrid SU(2) on TinyShakespeare + Causal W4A4 PTQ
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


def fake_quant_per_token(x, bits=4):
    qmax = (1 << (bits - 1)) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(x / scale).clamp(-qmax, qmax)) * scale


def fake_quant_weight(w, bits=4):
    qmax = (1 << (bits - 1)) - 1
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(w / scale).clamp(-qmax, qmax)) * scale


def eval_ptq_w4a4(model, val_data, vocab_size, ctx=128):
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
        n_chunks = min(32, (len(val_data) - 1) // ctx)
        for i in range(n_chunks):
            s = i * ctx
            x = val_data[s:s + ctx].unsqueeze(0).to(DEVICE)
            y = val_data[s + 1:s + ctx + 1].unsqueeze(0).to(DEVICE)
            losses.append(F.cross_entropy(qm(x).reshape(-1, vocab_size), y.reshape(-1)).item())
    for h in hooks:
        h.remove()
    return round(math.exp(float(np.mean(losses))), 3)


def run_task_lm_fix():
    print("\n" + "=" * 74)
    print("TASK B: Zero-Init Curvature Gate & Hybrid SU(2) on TinyShakespeare + W4A4 PTQ")
    print("=" * 74)
    train_data, val_data, vocab_size = get_tinyshakespeare()

    configs = [
        ("rope", "rope", 0.0),
        ("su2_raw_r1", "su2_qkv", 1.0),       # Round 1 behavior (alpha=1.0)
        ("su2_zeroinit", "su2_qkv", 0.02),    # Zero-init curvature gate!
        ("su2_hybrid", "su2_hybrid", 0.02),   # Half pure RoPE heads + half SU(2) gauge heads!
    ]
    results = {}

    for label, mode, alpha in configs:
        set_seed(SEED)
        model = GaugeLM(vocab_size=vocab_size, out_classes=vocab_size, dim=128, n_layers=4, n_heads=4, mode=mode, init_alpha=alpha).to(DEVICE)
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
            loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"  [{label:12s}] step {step:4d}/{steps} | train_ppl={math.exp(loss.item()):.2f}")

        model.eval()
        eval_ppl = {}
        with torch.no_grad():
            for ctx in [128, 256, 512]:
                losses = []
                n_chunks = min(32, (len(val_data) - 1) // ctx)
                for i in range(n_chunks):
                    s = i * ctx
                    x = val_data[s:s + ctx].unsqueeze(0).to(DEVICE)
                    y = val_data[s + 1:s + ctx + 1].unsqueeze(0).to(DEVICE)
                    losses.append(F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1)).item())
                eval_ppl[str(ctx)] = round(math.exp(float(np.mean(losses))), 3)

        w4a4_128 = eval_ptq_w4a4(model, val_data, vocab_size, ctx=128)
        # Log learned mean |alpha| if present
        alphas = [b["attn"].alpha.abs().mean().item() for b in model.blocks if hasattr(b["attn"], "alpha")]
        mean_alpha = round(float(np.mean(alphas)), 4) if alphas else 0.0
        elapsed = time.time() - t0

        results[label] = {
            "params": n_params, "time_s": round(elapsed, 1),
            "val_ppl": eval_ppl, "w4a4_128": w4a4_128, "mean_alpha": mean_alpha,
        }
        print(f"  => [{label:12s}] ({elapsed:.1f}s) | val_ppl={eval_ppl} | W4A4@128={w4a4_128:.2f} | learned|alpha|={mean_alpha}")
    return results


def plot_results(py_res, lm_res):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), dpi=150)

    # Panel 1: Python variable accuracy vs statements
    ax = axes[0]
    sts = [8, 12, 24, 48, 80]
    for k, lbl, col, ls in [
        ("rope", "RoPE (flat U(1))", "#6b7280", "--"),
        ("abelian_qkv", "Abelian U(1) Gauge-QKV", "#f59e0b", "-."),
        ("su2_qkv", "SU(2) Gauge-Covariant QKV", "#10b981", "-"),
    ]:
        ys = [py_res[k]["var_acc"][str(s)] for s in sts]
        ax.plot(sts, ys, marker="o", linewidth=2.3, linestyle=ls, color=col, label=lbl)
    ax.axvline(12, color="#ef4444", linestyle=":", alpha=0.7, label="Max Train (12 stmts)")
    ax.axhline(20, color="#9ca3af", linestyle=":", alpha=0.5, label="Chance (20%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sts)
    ax.set_xticklabels([str(s) for s in sts])
    ax.set_ylim(10, 105)
    ax.set_title("Mini-Python Execution (Per-Var Acc)")
    ax.set_xlabel("Program Length (# Statements, 4 toks/stmt)")
    ax.set_ylabel("Variable Value Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2: Exact 5-variable program match
    ax = axes[1]
    for k, lbl, col, ls in [
        ("rope", "RoPE (flat U(1))", "#6b7280", "--"),
        ("abelian_qkv", "Abelian U(1) Gauge-QKV", "#f59e0b", "-."),
        ("su2_qkv", "SU(2) Gauge-Covariant QKV", "#10b981", "-"),
    ]:
        ys = [py_res[k]["exact_prog_acc"][str(s)] for s in sts]
        ax.plot(sts, ys, marker="s", linewidth=2.3, linestyle=ls, color=col, label=lbl)
    ax.axvline(12, color="#ef4444", linestyle=":", alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sts)
    ax.set_xticklabels([str(s) for s in sts])
    ax.set_ylim(-2, 105)
    ax.set_title("Mini-Python Execution (Exact All-5 Vars)")
    ax.set_xlabel("Program Length (# Statements)")
    ax.set_ylabel("Exact Full-State Match (%)")
    ax.grid(alpha=0.25)

    # Panel 3: Zero-Init & Hybrid SU(2) on TinyShakespeare
    ax = axes[2]
    ctxs = [128, 256, 512]
    for k, lbl, col, ls in [
        ("rope", "Vanilla RoPE", "#6b7280", "--"),
        ("su2_raw_r1", "SU(2) R1 (alpha=1.0)", "#f59e0b", "-."),
        ("su2_zeroinit", "SU(2) Zero-Init (alpha=0.02)", "#3b82f6", "-"),
        ("su2_hybrid", "SU(2) Hybrid (2 RoPE + 2 SU(2))", "#10b981", "-"),
    ]:
        ys = [lm_res[k]["val_ppl"][str(c)] for c in ctxs]
        ax.plot(ctxs, ys, marker="o", linewidth=2.3, linestyle=ls, color=col, label=lbl)
    ax.axvline(128, color="#ef4444", linestyle=":", alpha=0.7, label="Train ctx=128")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels([str(c) for c in ctxs])
    ax.set_title("TinyShakespeare LM Fix (Lower = Better)")
    ax.set_xlabel("Eval Context Length")
    ax.set_ylabel("Validation Perplexity")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8)

    fig.suptitle("Round 2 Main Event: SU(2) Gauge-Covariant Attention — Program Execution & LM Fix", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r2_su2_code_and_lm.png", bbox_inches="tight")
    print("DONE R2 SU2 CODE AND LM")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    py_res = run_task_python()
    lm_res = run_task_lm_fix()
    with open("r2_su2_code_and_lm.json", "w") as f:
        json.dump({"python": py_res, "lm": lm_res}, f, indent=2)
    plot_results(py_res, lm_res)
