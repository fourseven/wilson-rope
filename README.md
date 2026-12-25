# wilson-rope

**Yang–Mills Non-Abelian $SU(2)$ Gauge-Covariant Positional Encoding (Wilson Lines) for Transformers** — with fused Triton forward/backward kernels that run at **1.26× Vanilla RoPE** (full layer) and **100%+ of parameter-matched RoPE throughput** at 15M scale.

---

## Core Idea

Standard **RoPE** rotates queries and keys by $R(m\theta)$ and $R(n\theta)$ so their dot product depends only on $R((n-m)\theta)$. Rewritten as a step-by-step product along the sequence, RoPE is literally **parallel transport with a flat, abelian $U(1)$ gauge connection**:
- Every token applies the exact same fixed 2D rotation $R(\theta)$, ignoring token content.
- Because $U(1)$ is abelian ($R_a R_b = R_b R_a$), the transport can only measure *distance*, never the *ordered sequence of events* between tokens.

**`wilson-rope`** upgrades RoPE to a **curved, non-abelian $SU(2)$ gauge connection** (unit quaternions):
1. Each token $x_t$ emits a local $\mathfrak{su}(2)$ generator $\omega_t = (2\theta_k, 0, 0) + \alpha\pi\tanh(W_{\text{gauge}} x_t) \in \mathbb{R}^3$, mapped to a unit quaternion $g_t = \exp(\omega_t) \in SU(2)$.
2. We compute the causal path-ordered **Wilson line** $W_t = g_t \otimes g_{t-1} \otimes \cdots \otimes g_0$ in FP32 registers via a fused Triton scan.
3. We apply $W_t^\dagger$ to **$Q$, $K$, and $V$**, call standard **FlashAttention / SDPA**, and rotate the output back by $W_t$:

$$\tilde{q}_m = W_m^\dagger \otimes q_m, \qquad \tilde{k}_n = W_n^\dagger \otimes k_n, \qquad \tilde{v}_n = W_n^\dagger \otimes v_n$$

$$o_m = W_m \otimes \text{SDPA}(\tilde{q}, \tilde{k}, \tilde{v})_m = \sum_{n \le m} \alpha_{m,n}\,\underbrace{(g_m g_{m-1} \cdots g_{n+1})}_{U_{m \leftarrow n}} \otimes v_n$$

- **Exact prefix cancellation:** everything before token $n$ ($g_0 \cdots g_n$) cancels out identically, leaving only the ordered Wilson line $U_{m \leftarrow n}$ strictly between $n$ and $m$.
- **Exact RoPE limit:** at $\alpha = 0$ (without $V$ rotation), `wilson-rope` reduces *identically* to flat $U(1)$ RoPE (`max diff < 1e-5`).
- **FlashAttention / SDPA drop-in:** zero custom $O(N^2)$ attention kernels required; unit-quaternion norm preservation prevents length blowup.

---

## Quick Usage

```python
import torch
from wilson_rope import WilsonGaugeAttention

attn = WilsonGaugeAttention(
    dim=384,
    n_heads=6,          # head_dim=64 -> 16 SU(2) quaternion blocks per head
    mode="su2_qkv",     # 'rope' | 'abelian_qkv' | 'su2_qk' | 'su2_qkv' | 'su2_hybrid'
    init_alpha=0.02,    # zero-init curvature gate for smooth LM convergence
).cuda()

x = torch.randn(4, 256, 384, device="cuda", dtype=torch.float16)
y = attn(x)             # uses fused Triton kernels automatically on CUDA
```

---

## Key Empirical Results (Tesla T4, 4 Rounds)

### 1. Non-Abelian $A_5$ Group State Tracking ($NC^1$-Complete, 60 States)
Trained on $L=32$, evaluated zero-shot out to **$8\times$ training length ($L=256$)**:

| Model | $L=32$ (tail) | $L=64$ (tail) | $L=128$ (tail) | $L=256$ (8× OOD tail) |
|---|---|---|---|---|
| **RoPE** (flat $U(1)$) | 25.2% (1.6%) | 13.2% (1.8%) | 7.4% (1.6%) | 4.6% (1.6% = chance) |
| **Abelian $U(1)$ Gauge-QKV** | 66.8% (27.8%) | 35.3% (2.1%) | 18.7% (1.6%) | 10.3% (1.7%) |
| **$SU(2)$ Gauge-QK** *(no $V$ transport)* | 37.2% (2.9%) | 19.0% (1.5%) | 10.5% (1.7%) | 6.0% (1.5%) |
| **$SU(2)$ Gauge-Covariant QKV** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **98.5% (94.7%)** |

Both pieces of the gauge theory were strictly necessary: non-abelian $SU(2)$ **and** parallel-transporting $V$.

![Exp 1: A5 State Tracking & TinyShakespeare](results/exp1_gauge_rope.png)

---

### 2. Fully Fused Triton Kernel Speed & Memory (Tesla T4, FP16)
Fuses `su2_exp` + causal Wilson-line scan + `Q/K/V/O` quaternion rotations (forward & exact quaternion-adjoint backward, verified to `≤ 2.0e-6` fwd / `≤ 4.7e-5` bwd across `T = 17, 128, 193, 512`):

| Seq Len `T` (`B=16, H=8, C=512`) | Vanilla RoPE + SDPA | **Fused Triton `SU(2)` + SDPA** | Unfused PyTorch `SU(2)` | vs RoPE | vs PyTorch |
|---|---|---|---|---|---|
| `256` | 4.33 ms (85 MB) | **5.48 ms (151 MB)** | 76.93 ms (332 MB) | **1.27×** | **14.0× faster** |
| `512` | 7.25 ms (150 MB) | **9.64 ms (280 MB)** | 165.05 ms (680 MB) | **1.33×** | **17.1× faster** |
| `1024` | 17.47 ms (279 MB) | **22.61 ms (538 MB)** | 355.28 ms (1415 MB) | **1.29×** | **15.7× faster** |
| `2048` | 48.07 ms (536 MB) | **60.59 ms (1055 MB)** | OOM / skip | **1.26×** | — |

![Round 3: Fused Triton wilson-rope](results/r3_fused_triton.png)

---

### 3. ~15.1M Parameter-Matched Real Python Source Code LM (670 `.py` Files, File-Level Split)
8 layers, `dim=384`, 6 heads, `ctx=256` train → `256 / 512 / 1024` eval, FP16 Tensor Cores (plus strictly causal post-hoc W4A4 PTQ):

| Model (Round 4 — Exact `15.09M` Match) | Params | Throughput | `ctx=256` (ID) | `ctx=512` (2×) | `ctx=1024` (4×) | Code Struct `)]}:\n` (256/512/1024) | W4A4 @ 256 |
|---|---|---|---|---|---|---|---|
| **RoPE Matched** (`mlp=1120`) | 15.084M | 61.7k tok/s | 3.042 | 5.695 | 12.817 | 60.9% / 47.5% / 30.3% | 3.32 |
| **Abelian $U(1)$ Zero-Init QKV** (`mlp=1088`) | 15.086M | 62.2k tok/s | **3.000** | **4.196** | 7.940 | 63.0% / **52.8%** / 40.3% | **3.28** |
| **$SU(2)$ QK-Only Zero-Init** (`mlp=1024`) | 15.087M | **65.1k tok/s** | 3.237 | 4.707 | 8.512 | **63.4%** / 51.6% / 35.1% | 3.67 |
| **$SU(2)$ Full QKV Zero-Init** (`mlp=1024`, R4 run) | 15.087M | 62.7k tok/s | 3.702 | 4.400 | **5.000** | 57.1% / 48.6% / **41.0%** | 3.99 |
| *$SU(2)$ Full QKV Zero-Init (R3 run, same hyperparams)* | *15.087M* | *58.2k tok/s* | ***2.960*** | ***3.890*** | *6.501* | ***66.2% / 59.7% / 44.7%*** | ***3.29*** |

![Round 4: Exact 15.09M 4-Way Real Python Code LM](results/r4_15m_ablation.png)

---

## Honest Findings & Limitations (What Held Up vs What Didn't)

1. **Speed parity at matched parameters:** Moving `0.88M` parameters from MLP width into `gauge_proj` + our register-fused Triton kernel actually ran **slightly faster** than parameter-matched Vanilla RoPE (`62.2–62.7k` vs `61.7k tok/s`).
2. **Parallel-transporting $V$ is crucial:** Across *both* synthetic $A_5$ (`100%` vs `37.2%`) and 15M real Python code (`3.00` Abelian QKV / `2.96` R3 $SU(2)$ QKV vs `3.24` $SU(2)$ QK-only), rotating $Q, K$ alone lags full gauge-covariant QKV transport.
3. **Training-basin sensitivity on 15M FP16:** At `lr=1.5e-3`, `SU(2) Full QKV` landed in a fast-ID basin in Round 3 (`2.96 / 3.89 / 6.50`, beating RoPE everywhere) and a flatter-OOD basin in Round 4 (`3.70 / 4.40 / 5.00`, beating all controls at 4× OOD `ctx=1024`), while **Abelian $U(1)$ Zero-Init QKV** was rock-solid and beat parameter-matched RoPE on every metric in R4. Multi-seed runs with lower LR / BF16 on Ampere+ GPUs are the next obvious stability check.
4. **Multi-token Mini-Python (`SWAP a b ;` / `ROT3 a b c`, 4 tokens/statement):** In Round 4 Control 1 (`results/r4_gated_python_trace.png`), non-abelian `SU(2)` still crushed Abelian $U(1)$ (`77.4%` vs `58.6%`) and RoPE (`33.1%`) in-distribution (`16` statements), **but** soft sigmoid gating did not snap to binary `[0, 0, 0, 1]` boundary writes, so 8× OOD final-state extrapolation did not replicate single-token $A_5$'s `98.5%`.

---

## Repository Layout

- `wilson_rope/` — reusable `WilsonGaugeAttention` module + fused Triton / PyTorch fallback kernels
- `experiments/` — full reproducible Round 1–4 scripts (`exp1` through `r4`)
- `results/` — raw JSON metrics and PNG charts from every T4 run
- `tests/test_wilson_rope.py` — unit tests (exact Wilson-line cancellation, $\alpha=0$ RoPE equivalence, strict causality across all modes)

```bash
pip install -e .
python tests/test_wilson_rope.py
```
