"""
Round 6: Fused Register-Resident Triton O(d) Householder-WY Verification & Benchmark
Verifies forward & exact reverse-mode adjoint backward against PyTorch autograd across
T = 17, 128, 256, 512, 1024 (FP32 and FP16), then benchmarks full attention layer
Fwd+Bwd latency and peak VRAM against:
  1. Conventional RoPE
  2. wilson-rope SU(2) Fused Triton
  3. Householder-WY O(8) Unfused PyTorch (Block UT)
  4. Householder-WY O(8) Fused Register-Resident Triton
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from wilson_rope import (
    HAS_TRITON,
    HouseholderWYGaugeAttention,
    WilsonGaugeAttention,
    fused_householder_out,
    fused_householder_qkv,
    householder_wy_out_pytorch,
    householder_wy_qkv_pytorch,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("results", exist_ok=True)


def verify_triton_autograd():
    print("=" * 74)
    print(f"VERIFYING FUSED TRITON O(8) HOUSEHOLDER-WY vs PYTORCH AUTOGRAD (HAS_TRITON={HAS_TRITON})")
    print("=" * 74)
    assert HAS_TRITON and torch.cuda.is_available(), "Requires CUDA + Triton!"

    verify_rows = []
    for T in [17, 128, 256, 512, 1024]:
        torch.manual_seed(T)
        B, H, Kb, D = 2, 4, 4, 8
        u0 = torch.randn(B, H, T, Kb, D, device=DEVICE, dtype=torch.float32)
        q0 = torch.randn(B, H, T, Kb, D, device=DEVICE, dtype=torch.float32)
        k0 = torch.randn(B, H, T, Kb, D, device=DEVICE, dtype=torch.float32)
        v0 = torch.randn(B, H, T, Kb, D, device=DEVICE, dtype=torch.float32)
        g_out = torch.randn(B, H, T, Kb, D, device=DEVICE, dtype=torch.float32)

        # Reference PyTorch Block UT WY
        u_ref = u0.clone().requires_grad_(True)
        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        v_ref = v0.clone().requires_grad_(True)
        qr_r, kr_r, vr_r = householder_wy_qkv_pytorch(u_ref, q_ref, k_ref, v_ref)
        o_r = F.scaled_dot_product_attention(qr_r.flatten(-2), kr_r.flatten(-2), vr_r.flatten(-2), is_causal=True)
        out_r = householder_wy_out_pytorch(u_ref, o_r.view(B, H, T, Kb, D))
        (out_r * g_out).sum().backward()

        # Fused Register-Resident Triton
        u_tr = u0.clone().requires_grad_(True)
        q_tr = q0.clone().requires_grad_(True)
        k_tr = k0.clone().requires_grad_(True)
        v_tr = v0.clone().requires_grad_(True)
        qr_t, kr_t, vr_t = fused_householder_qkv(u_tr, q_tr, k_tr, v_tr)
        o_t = F.scaled_dot_product_attention(qr_t.flatten(-2), kr_t.flatten(-2), vr_t.flatten(-2), is_causal=True)
        out_t = fused_householder_out(u_tr, o_t.view(B, H, T, Kb, D))
        (out_t * g_out).sum().backward()

        fwd_err = (out_t - out_r).abs().max().item()
        du_err = (u_tr.grad - u_ref.grad).abs().max().item()
        dqkv_err = max(
            (q_tr.grad - q_ref.grad).abs().max().item(),
            (k_tr.grad - k_ref.grad).abs().max().item(),
            (v_tr.grad - v_ref.grad).abs().max().item(),
        )
        print(f"  [T={T:4d}] fwd_err={fwd_err:.2e} | dQKV_err={dqkv_err:.2e} | dU_err={du_err:.2e}", flush=True)
        assert fwd_err < 2e-4, f"Forward mismatch at T={T}: {fwd_err}"
        assert dqkv_err < 5e-4, f"dQKV mismatch at T={T}: {dqkv_err}"
        assert du_err < 5e-3, f"dU mismatch at T={T}: {du_err}"
        verify_rows.append({"T": T, "fwd_err": fwd_err, "dqkv_err": dqkv_err, "du_err": du_err})

    # Verify FP16 AMP finite forward & backward
    torch.manual_seed(99)
    mod = HouseholderWYGaugeAttention(dim=256, n_heads=4, block_d=8, use_base_rope=True).to(DEVICE)
    x = torch.randn(4, 256, 256, device=DEVICE, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y = mod(x)
        loss = y.pow(2).mean()
    loss.backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    print("[PASS] FP16 AMP HouseholderWYGaugeAttention forward + backward finite!", flush=True)
    return verify_rows


class UnfusedHouseholderAttention(HouseholderWYGaugeAttention):
    """Exact same module forcing the unfused PyTorch Block UT path for apples-to-apples timing."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_base_rope:
            q, k = self._apply_conv_rope(q, k)
        raw = self.refl_proj(x).view(B, T, self.n_heads, self.n_blocks, self.block_d).permute(0, 2, 1, 3, 4).float()
        e_last = torch.zeros(self.block_d, device=x.device, dtype=torch.float32)
        e_last[-1] = 1.0
        u = e_last.view(1, 1, 1, 1, self.block_d) + self.alpha.float() * raw
        qb = q.contiguous().view(B, self.n_heads, T, self.n_blocks, self.block_d)
        kb = k.contiguous().view(B, self.n_heads, T, self.n_blocks, self.block_d)
        vb = v.contiguous().view(B, self.n_heads, T, self.n_blocks, self.block_d)
        qr, kr, vr = householder_wy_qkv_pytorch(u, qb, kb, vb, chunk_size=self.chunk_size)
        out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
        out_b = out.contiguous().view(B, self.n_heads, T, self.n_blocks, self.block_d)
        out_unrot = householder_wy_out_pytorch(u, out_b, chunk_size=self.chunk_size).flatten(-2)
        return self.proj(out_unrot.transpose(1, 2).contiguous().view(B, T, C))


def benchmark_layers():
    print("\n" + "=" * 74)
    print("BENCHMARKING FULL ATTENTION LAYER (FWD+BWD, B=8, dim=384, H=6, FP16)")
    print("=" * 74)
    dim, n_heads, B = 384, 6, 8
    Ts = [256, 512, 1024, 2048]
    mods = {
        "rope": WilsonGaugeAttention(dim, n_heads, mode="rope").to(DEVICE),
        "su2_triton": WilsonGaugeAttention(dim, n_heads, mode="su2_qkv").to(DEVICE),
        "hh_pytorch": UnfusedHouseholderAttention(dim, n_heads, block_d=8).to(DEVICE),
        "hh_triton": HouseholderWYGaugeAttention(dim, n_heads, block_d=8).to(DEVICE),
    }

    bench = {k: {} for k in mods}
    for T in Ts:
        print(f"\n--- Sequence Length T = {T} ---", flush=True)
        x = torch.randn(B, T, dim, device=DEVICE, dtype=torch.float16, requires_grad=True)
        for name, mod in mods.items():
            # Warmup
            for _ in range(5):
                mod.zero_grad(set_to_none=True)
                if x.grad is not None:
                    x.grad = None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    y = mod(x)
                    y.sum().backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            iters = 20 if T <= 1024 else 10
            t0 = time.time()
            for _ in range(iters):
                mod.zero_grad(set_to_none=True)
                if x.grad is not None:
                    x.grad = None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    y = mod(x)
                    y.sum().backward()
            torch.cuda.synchronize()
            ms = (time.time() - t0) * 1000.0 / iters
            vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            bench[name][str(T)] = {"ms": round(ms, 2), "vram_mb": round(vram_mb, 1)}
            print(f"  {name:12s} | {ms:7.2f} ms | peak VRAM = {vram_mb:6.1f} MB", flush=True)

        ratio_vs_rope = bench["hh_triton"][str(T)]["ms"] / bench["rope"][str(T)]["ms"]
        speedup_vs_pt = bench["hh_pytorch"][str(T)]["ms"] / bench["hh_triton"][str(T)]["ms"]
        vram_save = bench["hh_pytorch"][str(T)]["vram_mb"] / bench["hh_triton"][str(T)]["vram_mb"]
        print(
            f"  ==> hh_triton: {speedup_vs_pt:.2f}x faster & {vram_save:.2f}x less VRAM vs PyTorch "
            f"({ratio_vs_rope:.2f}x Vanilla RoPE)",
            flush=True,
        )
    return bench


def plot_bench(bench):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    plt.style.use("seaborn-v0_8-whitegrid")
    Ts = [256, 512, 1024, 2048]
    colors = {
        "rope": "#6b7280",
        "su2_triton": "#2563eb",
        "hh_pytorch": "#dc2626",
        "hh_triton": "#7c3aed",
    }
    labels = {
        "rope": "Vanilla RoPE",
        "su2_triton": "SU(2) Fused Triton",
        "hh_pytorch": "O(8) Householder-WY (PyTorch)",
        "hh_triton": "O(8) Householder-WY (Fused Triton)",
    }

    for k in colors:
        axes[0].plot(Ts, [bench[k][str(t)]["ms"] for t in Ts], marker="o", linewidth=2.3, color=colors[k], label=labels[k])
        axes[1].plot(Ts, [bench[k][str(t)]["vram_mb"] for t in Ts], marker="s", linewidth=2.3, color=colors[k], label=labels[k])

    for ax, ylabel, title in [
        (axes[0], "Full Attention Layer Fwd+Bwd (ms)", "Latency vs Sequence Length (FP16, B=8, d=384)"),
        (axes[1], "Peak GPU VRAM (MB)", "Memory Footprint vs Sequence Length"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ts); ax.set_xticklabels([str(t) for t in Ts])
        ax.set_xlabel("Sequence Length T")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Round 6: Register-Resident Fused Triton O(8) Householder-WY Kernel Benchmark (T4)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("results/r6_householder_triton.png", dpi=160)
    print("Saved results/r6_householder_triton.png", flush=True)


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    v = verify_triton_autograd()
    b = benchmark_layers()
    with open("results/r6_householder_triton.json", "w") as f:
        json.dump({"verify": v, "bench": b}, f, indent=2)
    plot_bench(b)
    print("DONE R6 TRITON BENCH!")
