"""
Round 4 Control 1: Zero-Base + Learned Write-Gate SU(2) on Multi-Token Mini-Python (S_4)
Tests our Round 3 diagnosis:
  Why did single-token A_5 hit 100% at 4x / 98.5% at 8x OOD while 4-token `SWAP a b ;` stalled at 0.8% OOD?
  Hypothesis: Fixed RoPE base drift doesn't commute with SU(2) delta AND non-boundary tokens
              (SWAP, a, b, NOP) polluted the Wilson line instead of emitting identity g_t = I.
  Fix: 2 flat RoPE heads (local 4-token parsing) + 2 Zero-Base Gated SU(2) heads where:
         omega_t = sigmoid(W_gate h_t) * pi * tanh(W_dir h_t)   (base_vec = 0!)
       so non-boundary tokens can close the gate -> exact identity g_t = (1, 0, 0, 0)!

4-Way Comparison (Train: 16 stmts = 65 toks -> Eval OOD: 16, 32, 64, 128 stmts = up to 513 toks):
  1. rope                (Vanilla flat U(1) RoPE)
  2. abelian_gated       (2 RoPE + 2 Zero-Base Gated Abelian U(1) QKV — commutative control!)
  3. su2_ungated_r3      (Round 3 baseline: all 4 heads SU(2) with fixed base drift, no gate)
  4. su2_gated_zerobase  (2 RoPE + 2 Zero-Base Gated SU(2) QKV!)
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


class GatedGaugeAttention(nn.Module):
    def __init__(self, dim=128, n_heads=4, mode="rope"):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_quats = self.head_dim // 4
        self.mode = mode

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.n_quats).float() / self.n_quats))
        self.register_buffer("inv_freq", inv_freq)

        if mode == "su2_ungated_r3":
            self.n_gauge = n_heads
            self.gen_dim = 3
            self.gauge_proj = nn.Linear(dim, self.n_gauge * self.n_quats * 3, bias=True)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)
            self.alpha = nn.Parameter(torch.full((1, self.n_gauge, 1, self.n_quats, 1), 0.5))
        elif mode in ("abelian_gated", "su2_gated_zerobase"):
            self.n_gauge = n_heads // 2  # 2 RoPE heads + 2 Zero-Base Gated State heads
            self.gen_dim = 1 if mode == "abelian_gated" else 3
            self.dir_proj = nn.Linear(dim, self.n_gauge * self.n_quats * self.gen_dim, bias=True)
            self.gate_proj = nn.Linear(dim, self.n_gauge * self.n_quats, bias=True)
            nn.init.normal_(self.dir_proj.weight, std=0.05)
            nn.init.zeros_(self.dir_proj.bias)
            # Initialize gate bias slightly negative (-1.5 -> sigmoid ~0.18) so non-boundary tokens default near identity!
            nn.init.normal_(self.gate_proj.weight, std=0.02)
            nn.init.constant_(self.gate_proj.bias, -1.5)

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

    def forward(self, x, return_gate=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        gate_vals = None

        if self.mode == "rope":
            q, k = self._apply_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "su2_ungated_r3":
            raw = self.gauge_proj(x).view(B, T, self.n_heads, self.n_quats, 3).permute(0, 2, 1, 3, 4).float()
            base = (2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
            base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
            omega = base_vec + self.alpha.float() * math.pi * torch.tanh(raw)
            q4 = q.view(B, self.n_heads, T, self.n_quats, 4)
            k4 = k.view(B, self.n_heads, T, self.n_quats, 4)
            v4 = v.view(B, self.n_heads, T, self.n_quats, 4)
            qr, kr, vr, w = fused_wilson_qkv(omega, q4, k4, v4)
            out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
            out = fused_wilson_out(w, out.view(B, self.n_heads, T, self.n_quats, 4)).flatten(-2)
        else:
            # Hybrid: first half pure RoPE (local parsing), second half Zero-Base Gated Gauge QKV!
            hr = self.n_heads - self.n_gauge
            qr_r, kr_r = self._apply_rope(q[:, :hr], k[:, :hr])
            out_r = F.scaled_dot_product_attention(qr_r, kr_r, v[:, :hr], is_causal=True)

            Hg = self.n_gauge
            raw_dir = self.dir_proj(x).view(B, T, Hg, self.n_quats, self.gen_dim).permute(0, 2, 1, 3, 4).float()
            gate = torch.sigmoid(self.gate_proj(x).view(B, T, Hg, self.n_quats, 1).permute(0, 2, 1, 3, 4).float())
            if return_gate:
                gate_vals = gate.detach().mean(dim=(1, 3, 4))  # [B, T]
            # Zero base drift! When gate -> 0, omega = 0 -> exact identity quaternion (1,0,0,0)!
            if self.mode == "abelian_gated":
                wx = gate * math.pi * torch.tanh(raw_dir)
                z = torch.zeros_like(wx)
                omega = torch.cat([wx, z, z], dim=-1)
            else:
                omega = gate * math.pi * torch.tanh(raw_dir)

            qg = q[:, hr:].contiguous().view(B, Hg, T, self.n_quats, 4)
            kg = k[:, hr:].contiguous().view(B, Hg, T, self.n_quats, 4)
            vg = v[:, hr:].contiguous().view(B, Hg, T, self.n_quats, 4)
            qr_g, kr_g, vr_g, w = fused_wilson_qkv(omega, qg, kg, vg)
            out_g = F.scaled_dot_product_attention(qr_g.flatten(-2), kr_g.flatten(-2), vr_g.flatten(-2), is_causal=True)
            out_g = fused_wilson_out(w, out_g.view(B, Hg, T, self.n_quats, 4)).flatten(-2)
            out = torch.cat([out_r, out_g], dim=1)

        proj = self.proj(out.transpose(1, 2).contiguous().view(B, T, C))
        if return_gate:
            return proj, gate_vals
        return proj


class GatedTraceModel(nn.Module):
    def __init__(self, vocab_size=10, dim=128, n_layers=4, n_heads=4, mode="rope"):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": RMSNorm(dim),
                "attn": GatedGaugeAttention(dim, n_heads, mode=mode),
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, int(dim * 8 / 3)),
            })
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, 16, bias=False)

    def forward(self, idx, return_gates=False):
        x = self.tok_emb(idx)
        gates = []
        for b in self.blocks:
            if return_gates:
                out, g = b["attn"](b["n1"](x), return_gate=True)
                if g is not None:
                    gates.append(g)
            else:
                out = b["attn"](b["n1"](x))
            x = x + out
            x = x + b["mlp"](b["n2"](x))
        logits = self.head(self.norm(x)).view(idx.shape[0], idx.shape[1], 4, 4)
        if return_gates:
            return logits, gates
        return logits


def sample_s4_trace_batch(batch_size, n_stmts, rng):
    seq_len = 1 + 4 * n_stmts
    seq = np.zeros((batch_size, seq_len), dtype=np.int64)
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
    print("=" * 76)
    print("R4 CONTROL 1: Zero-Base Gated SU(2) on Multi-Token Mini-Python (S_4, 4 toks/stmt)")
    print("Train: 16 stmts (65 toks) -> Eval OOD: 16, 32, 64, 128 stmts (up to 513 toks = 8x!)")
    print("=" * 76)
    modes = ["rope", "abelian_gated", "su2_ungated_r3", "su2_gated_zerobase"]
    results = {}

    for mode in modes:
        set_seed(SEED)
        model = GatedTraceModel(dim=128, n_layers=4, n_heads=4, mode=mode).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        steps = 1800
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
        rng = np.random.RandomState(42)
        t0 = time.time()

        model.train()
        for step in range(1, steps + 1):
            x, y = sample_s4_trace_batch(128, 16, rng)
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, 4), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 450 == 0:
                end_pos = torch.arange(4, x.shape[1], 4, device=DEVICE)
                exact = (logits[:, end_pos].argmax(-1) == y[:, end_pos]).all(dim=-1).float().mean().item()
                print(f"  [{mode:18s}] step {step:4d}/{steps} | loss={loss.item():.4f} | stmt_exact={exact*100:5.1f}%")

        model.eval()
        eval_rng = np.random.RandomState(999)
        all_exact, final_exact = {}, {}
        gate_diag = {}
        with torch.no_grad():
            for n_st in [16, 32, 64, 128]:
                c_all = t_all = c_fin = t_fin = 0
                for b_i in range(8):
                    x, y = sample_s4_trace_batch(64, n_st, eval_rng)
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    end_pos = torch.arange(4, x.shape[1], 4, device=DEVICE)
                    if n_st == 16 and b_i == 0 and mode in ("abelian_gated", "su2_gated_zerobase"):
                        logits, gates = model(x, return_gates=True)
                        # Inspect learned gate values at token offsets 0, 1, 2, 3 within statements (layer 2 & 3)!
                        g_deep = torch.stack(gates[1:]).mean(dim=0)  # [B, T]
                        # Positions 1..64 -> mod 4 offset 0=OP, 1=v1, 2=v2, 3=END(;/v3)
                        g_stmts = g_deep[:, 1:].view(-1, n_st, 4)
                        gate_diag = {
                            "op_tok": round(g_stmts[:, :, 0].mean().item(), 3),
                            "arg1_tok": round(g_stmts[:, :, 1].mean().item(), 3),
                            "arg2_tok": round(g_stmts[:, :, 2].mean().item(), 3),
                            "end_tok": round(g_stmts[:, :, 3].mean().item(), 3),
                        }
                    else:
                        logits = model(x)
                    preds = logits[:, end_pos].argmax(-1)
                    em = (preds == y[:, end_pos]).all(dim=-1)
                    c_all += em.sum().item()
                    t_all += em.numel()
                    c_fin += em[:, -1].sum().item()
                    t_fin += em.shape[0]
                all_exact[str(n_st)] = round(c_all / t_all * 100, 2)
                final_exact[str(n_st)] = round(c_fin / t_fin * 100, 2)

        elapsed = time.time() - t0
        results[mode] = {
            "params": n_params, "time_s": round(elapsed, 1),
            "all_stmt_exact": all_exact, "final_stmt_exact": final_exact,
            "gate_diag": gate_diag,
        }
        gstr = f" | gates={gate_diag}" if gate_diag else ""
        print(f"  => [{mode:18s}] ({elapsed:.1f}s) | all={all_exact} | final={final_exact}{gstr}")

    with open("r4_gated_python_trace.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), dpi=150)
    sts = [16, 32, 64, 128]
    styles = {
        "rope": ("Vanilla RoPE", "#6b7280", "--"),
        "abelian_gated": ("Abelian U(1) Zero-Base Gated", "#f59e0b", "-."),
        "su2_ungated_r3": ("SU(2) Ungated + Base Drift (R3)", "#3b82f6", ":"),
        "su2_gated_zerobase": ("SU(2) Zero-Base Gated (R4 Fix)", "#10b981", "-"),
    }
    for ax, key, title in [
        (axes[0], "all_stmt_exact", "All Statements Exact 4-Var State (%)"),
        (axes[1], "final_stmt_exact", "Final Statement Exact 4-Var State (%)"),
    ]:
        for k, (lbl, col, ls) in styles.items():
            ys = [results[k][key][str(s)] for s in sts]
            ax.plot(sts, ys, marker="o", lw=2.4, ls=ls, color=col, label=lbl)
        ax.axvline(16, color="#ef4444", ls=":", alpha=0.7, label="Train (16 stmts = 65 toks)")
        ax.axhline(100 / 24, color="#9ca3af", ls=":", alpha=0.5, label="Chance (4.2%)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sts)
        ax.set_xticklabels([f"{s}\n({4*s+1} tok)" for s in sts])
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Program Length (# 4-Token Statements)")
        ax.set_ylabel("Exact 4-Variable State Match (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Round 4 Control 1: Zero-Base Gated SU(2) on Multi-Token Mini-Python (8x OOD)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r4_gated_python_trace.png", bbox_inches="tight")
    print("DONE R4 GATED PYTHON TRACE")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}) | AMP={AMP_DTYPE}")
    run()
