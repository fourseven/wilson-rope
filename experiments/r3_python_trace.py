"""
Round 3 Step 2: Multi-Token Mini-Python Program Execution Trace (S_4 = Octahedral Group in SO(3)/SU(2))
4 variables (a, b, c, d) initialized to (0, 1, 2, 3), manipulated by 4-token statements:
  - `SWAP v1 v2 ;`   (non-abelian transposition)
  - `ROT3 v1 v2 v3`  (3-cycle rotation)
  - `NOP  v1 v2 ;`   (distractor no-op)
Layer 1 must parse 4-token statements; deeper layers compose non-abelian state via Wilson lines.
Supervision: exact 4-variable state (a, b, c, d) at the end of EVERY statement (4-token stride),
             so models bootstrap multi-token parsing + state composition cleanly!
Train: 1..16 statements (~5..65 tokens)
Eval OOD: 16, 32, 64, 128 statements (~65..513 tokens = 8x training length!)
Uses our Fully Fused Triton wilson-rope kernel!
"""

import json
import math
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
SEED = 42


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class FusedGaugeAttention(nn.Module):
    def __init__(self, dim, n_heads=4, mode="rope", init_alpha=0.5):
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
            self.gen_dim = 1 if mode == "abelian_qkv" else 3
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

        if self.mode == "rope":
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            q, k = self._apply_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            q = q.view(B, T, self.n_heads, self.n_quats, 4).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.n_quats, 4).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.n_quats, 4).transpose(1, 2)
            raw = self.gauge_proj(x).view(B, T, self.n_heads, self.n_quats, self.gen_dim).permute(0, 2, 1, 3, 4).float()
            base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
            gate = self.alpha.float()
            if self.mode == "abelian_qkv":
                wx = base + gate * math.pi * torch.tanh(raw)
                z = torch.zeros_like(wx)
                omega = torch.cat([wx, z, z], dim=-1)
            else:
                delta = gate * math.pi * torch.tanh(raw)
                base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
                omega = base_vec + delta

            qr, kr, vr, w = fused_wilson_qkv(omega, q, k, v)
            out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
            out = fused_wilson_out(w, out.view(B, self.n_heads, T, self.n_quats, 4)).flatten(-2)

        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class TraceModel(nn.Module):
    def __init__(self, vocab_size=10, dim=128, n_layers=4, n_heads=4, mode="rope"):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": FusedGaugeAttention(dim, n_heads, mode=mode, init_alpha=0.5),
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, int(dim * 8 / 3)),
            })
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        # Predict all 4 variables simultaneously (4 vars x 4 values = 16 logits) at every statement boundary!
        self.head = nn.Linear(dim, 16, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["attn"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x)).view(idx.shape[0], idx.shape[1], 4, 4)


# Vocab: 0=INIT, 1=SWAP, 2=ROT3, 3=NOP, 4=SEMI, 5..8=vars a,b,c,d
def sample_s4_trace_batch(batch_size, n_stmts, rng):
    seq_len = 1 + 4 * n_stmts
    seq = np.zeros((batch_size, seq_len), dtype=np.int64)
    # targets[b, t, v] in 0..3 at statement-end positions t = 4, 8, 12, ... (-100 elsewhere)
    targets = np.full((batch_size, seq_len, 4), -100, dtype=np.int64)

    for b in range(batch_size):
        state = [0, 1, 2, 3]
        seq[b, 0] = 0
        for s in range(n_stmts):
            pos = 1 + 4 * s
            op = rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20])
            if op == 1:
                v1, v2 = rng.choice(4, size=2, replace=False)
                seq[b, pos:pos + 4] = [1, 5 + v1, 5 + v2, 4]
                state[v1], state[v2] = state[v2], state[v1]
            elif op == 2:
                v1, v2, v3 = rng.choice(4, size=3, replace=False)
                seq[b, pos:pos + 4] = [2, 5 + v1, 5 + v2, 5 + v3]
                state[v1], state[v2], state[v3] = state[v2], state[v3], state[v1]
            else:
                v1, v2 = rng.choice(4, size=2, replace=False)
                seq[b, pos:pos + 4] = [3, 5 + v1, 5 + v2, 4]
            targets[b, pos + 3] = state

    return torch.from_numpy(seq), torch.from_numpy(targets)


def run():
    print("=" * 74)
    print("R3 STEP 2: Multi-Token Mini-Python Execution Trace (S_4 = 4 vars, 4 toks/stmt)")
    print("Train: 16 stmts (65 toks) -> Eval OOD: 16, 32, 64, 128 stmts (up to 513 toks = 8x!)")
    print("=" * 74)
    modes = ["rope", "abelian_qkv", "su2_qkv"]
    results = {}

    for mode in modes:
        set_seed(SEED)
        model = TraceModel(dim=128, n_layers=4, n_heads=4, mode=mode).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        steps = 1500
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = np.random.RandomState(42)
        t0 = time.time()

        model.train()
        for step in range(1, steps + 1):
            x, y = sample_s4_trace_batch(128, 16, rng)
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                logits = model(x)  # [B, T, 4, 4]
                loss = F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 300 == 0:
                # Exact all-4-var match on statement-end positions
                end_pos = torch.arange(4, x.shape[1], 4, device=DEVICE)
                preds = logits[:, end_pos].argmax(-1)  # [B, S, 4]
                gold = y[:, end_pos]
                exact = (preds == gold).all(dim=-1).float().mean().item()
                print(f"  [{mode:11s}] step {step:4d}/{steps} | loss={loss.item():.4f} | stmt_exact={exact*100:5.1f}%")

        model.eval()
        eval_rng = np.random.RandomState(999)
        all_exact, final_exact = {}, {}
        with torch.no_grad():
            for n_st in [16, 32, 64, 128]:
                c_all = t_all = c_fin = t_fin = 0
                for _ in range(8):
                    x, y = sample_s4_trace_batch(64, n_st, eval_rng)
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    end_pos = torch.arange(4, x.shape[1], 4, device=DEVICE)
                    preds = model(x)[:, end_pos].argmax(-1)
                    gold = y[:, end_pos]
                    em = (preds == gold).all(dim=-1)  # [B, S]
                    c_all += em.sum().item()
                    t_all += em.numel()
                    # Final statement exact match (hardest — full accumulated state!)
                    c_fin += em[:, -1].sum().item()
                    t_fin += em.shape[0]
                all_exact[str(n_st)] = round(c_all / t_all * 100, 2)
                final_exact[str(n_st)] = round(c_fin / t_fin * 100, 2)

        elapsed = time.time() - t0
        results[mode] = {
            "params": n_params, "time_s": round(elapsed, 1),
            "all_stmt_exact": all_exact, "final_stmt_exact": final_exact,
        }
        print(f"  => [{mode:11s}] ({elapsed:.1f}s) | all_stmts={all_exact} | final_state={final_exact}")

    with open("r3_python_trace.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), dpi=150)
    sts = [16, 32, 64, 128]
    styles = {
        "rope": ("Vanilla RoPE (flat U(1))", "#6b7280", "--"),
        "abelian_qkv": ("Abelian U(1) Gauge-QKV", "#f59e0b", "-."),
        "su2_qkv": ("SU(2) Wilson-Line QKV (Triton)", "#10b981", "-"),
    }
    for ax, key, title in [
        (axes[0], "all_stmt_exact", "All Statements Exact 4-Var State (%)"),
        (axes[1], "final_stmt_exact", "Final Statement Exact 4-Var State (%)"),
    ]:
        for k, (lbl, col, ls) in styles.items():
            ys = [results[k][key][str(s)] for s in sts]
            ax.plot(sts, ys, marker="o", lw=2.4, ls=ls, color=col, label=lbl)
        ax.axvline(16, color="#ef4444", ls=":", alpha=0.7, label="Train length (16 stmts = 65 toks)")
        ax.axhline(100 / 24, color="#9ca3af", ls=":", alpha=0.5, label="Chance (4.2% = 1/24)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sts)
        ax.set_xticklabels([f"{s}\n({4*s+1} tok)" for s in sts])
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Program Length (# 4-Token Statements)")
        ax.set_ylabel("Exact 4-Variable State Match (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Round 3: Multi-Token Mini-Python Execution (SWAP / ROT3 / NOP, 8x OOD Extrapolation)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r3_python_trace.png", bbox_inches="tight")
    print("DONE R3 PYTHON TRACE")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
