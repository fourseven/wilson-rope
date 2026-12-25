# wilson-rope

**Non-Abelian $SU(2)$ Wilson-Line Positional Encoding for Transformers** — with fused Triton forward/backward kernels that run **14–17× faster than unfused PyTorch $SU(2)$** (with **26–33% attention-layer latency overhead** vs our repeated-frequency RoPE microbenchmark on a Tesla T4, and comparable end-to-end training throughput at ~15.1M approximately parameter-matched scale).

---

## Core Idea

Standard **RoPE** rotates queries and keys by $R(m\theta)$ and $R(n\theta)$ so their dot product depends only on the relative rotation $R((n-m)\theta)$. Rewritten as a step-by-step product along the sequence, RoPE's positional transform is **parallel transport with a flat, abelian $U(1)$ connection**:
- Every token applies the same fixed 2D rotation $R(\theta)$, independent of the intermediate tokens.
- Because $U(1)$ is abelian ($R_a R_b = R_b R_a$), a fixed multiset of commuting increments depends only on their sum, never on their order.

**`wilson-rope`** replaces flat $U(1)$ transport with a **content-dependent, non-abelian $SU(2)$ Wilson-line transport** (unit quaternions acting on 4D blocks of each head):
1. Each token $x_t$ generates a local $\mathfrak{su}(2)$ element $\omega_t = (-2\theta_k, 0, 0) + \alpha\pi\tanh(W_{\text{gauge}} x_t) \in \mathbb{R}^3$, mapped to a unit quaternion $g_t = \exp(\omega_t) \in SU(2)$.
2. A fused Triton scan computes the causal path-ordered **Wilson line** $W_t = g_t \otimes g_{t-1} \otimes \cdots \otimes g_0$ in FP32 registers.
3. We apply $W_t^\dagger$ to **$Q$, $K$, and $V$**, call standard causal **FlashAttention / SDPA**, and rotate the output back by $W_t$:

$$\tilde{q}_m = W_m^\dagger \otimes q_m, \qquad \tilde{k}_n = W_n^\dagger \otimes k_n, \qquad \tilde{v}_n = W_n^\dagger \otimes v_n$$

$$o_m = W_m \otimes \text{SDPA}(\tilde{q}, \tilde{k}, \tilde{v})_m = \sum_{n \le m} \alpha_{m,n}\,\underbrace{(g_m g_{m-1} \cdots g_{n+1})}_{U_{m \leftarrow n}} \otimes v_n$$

- **Exact transport prefix cancellation:** for $m \ge n$, $W_m W_n^\dagger = g_m g_{m-1} \cdots g_{n+1}$ depends only on the ordered local generators on $(n, m]$ (upstream contextual representations still carry earlier context as usual).
- **Exact repeated-frequency RoPE limit:** with default `base_sign=-1.0`, the inclusive scan gives $W_m^\dagger = R((m+1)\theta_k)$ on each 2D sub-pair; the constant $+\theta_k$ offset cancels in $W_m W_n^\dagger = R((m-n)\theta_k)$, matching repeated-frequency RoPE (`n_quats = head_dim // 4` distinct frequencies, each repeated twice) to `< 1e-6` when $\alpha = 0$ and $V$ transport is disabled (`mode="su2_qk"`). *(Note: `base_sign=+1.0` matches the rotation chirality of the historical R2–R4 LM scripts; R1 additionally used fixed scale `1.0` without a learned `alpha` parameter.)*
- **FlashAttention / SDPA drop-in:** no custom $O(N^2)$ attention kernel is required, and unit-quaternion multiplication is strictly norm-preserving. *(This construction borrows the path-ordered $SU(2)$ Wilson-line transport algebra from gauge theory; no Yang–Mills field action or local basis-change gauge invariance of the full learned network is implemented.)*

---

## Quick Usage

```python
import torch
from wilson_rope import WilsonGaugeAttention

attn = WilsonGaugeAttention(
    dim=384,
    n_heads=6,          # head_dim=64 -> 16 SU(2) quaternion blocks per head
    mode="su2_qkv",     # 'rope' | 'abelian_qkv' | 'su2_qk' | 'su2_qkv' | 'su2_hybrid'
    init_alpha=0.02,    # small nonzero gate initialization for smooth LM training
).cuda()

x = torch.randn(4, 256, 384, device="cuda")
with torch.autocast("cuda", dtype=torch.float16):
    y = attn(x)         # uses fused Triton kernels automatically on CUDA
```

---

## Key Empirical Results (Tesla T4, 4 Rounds)

### 1. Non-Abelian $A_5$ Group State Tracking ($NC^1$-Complete, 60 States)
Trained on $L=32$, evaluated zero-shot out to **$8\times$ training length ($L=256$)**:

| Model (`dim=128, 3L, 4H`) | Params | $L=32$ (tail) | $L=64$ (tail) | $L=128$ (tail) | $L=256$ (8× OOD tail) |
|---|---:|---|---|---|---|
| **Repeated-Freq RoPE** (flat $U(1)$) | 599,680 | 25.2% (1.6%) | 13.2% (1.8%) | 7.4% (1.6%) | 4.6% (1.6% = chance) |
| **Abelian $U(1)$ Gauge-QKV** | 612,064 | 66.8% (27.8%) | 35.3% (2.1%) | 18.7% (1.6%) | 10.3% (1.7%) |
| **$SU(2)$ Gauge-QK** *(no $V$ transport)* | 636,832 | 37.2% (2.9%) | 19.0% (1.5%) | 10.5% (1.7%) | 6.0% (1.5%) |
| **$SU(2)$ Gauge-Covariant QKV** | 636,832 | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **98.5% (94.7%)** |

*(Raw `L=128` values for `SU(2) QKV` are `99.998%` overall / `99.994%` final-quarter tail; `L=256` is `98.46%` overall / `94.72%` tail. Only `SU(2) QK` vs `SU(2) QKV` is parameter-matched at `636,832` params, directly isolating the large benefit of $V$ transport here; the `Abelian U(1)` arm had `612,064` params, so that contrast is directional rather than strictly parameter-matched.)*

![Exp 1: A5 State Tracking & TinyShakespeare](results/exp1_gauge_rope.png)

---

### 2. Fused Triton Kernel Microbenchmark (Tesla T4, FP16)
Fuses `su2_exp` + causal Wilson-line scan + `Q/K/V/O` quaternion rotations (forward & reverse quaternion-adjoint backward). In FP32 verification (`T = 17, 128, 193, 512`) and independent CPU kernel emulation, forward and gradient errors stayed within `~1e-6`–`5e-5` relative to PyTorch autograd (note: the benchmark script `experiments/r3_fused_triton_bench.py` verifies FP32 correctness separately and benchmarks the core kernel + SDPA path in FP16 with `omega = gproj(x)` directly, omitting the `tanh`/bias generator wrapper):

| Seq Len `T` (`B=16, H=8, C=512`) | Repeated-Freq RoPE + SDPA | **Fused Triton `SU(2)` + SDPA** | Unfused PyTorch `SU(2)` | Latency vs RoPE | Speedup vs PyTorch |
|---:|---:|---:|---:|---:|---:|
| `256` | 4.33 ms (85 MiB) | **5.48 ms (151 MiB)** | 76.93 ms (332 MiB) | 1.27× (+26.6%) | **14.0× faster** |
| `512` | 7.25 ms (150 MiB) | **9.64 ms (280 MiB)** | 165.05 ms (680 MiB) | 1.33× (+33.0%) | **17.1× faster** |
| `1024` | 17.47 ms (279 MiB) | **22.61 ms (538 MiB)** | 355.28 ms (1415 MiB) | 1.29× (+29.4%) | **15.7× faster** |
| `2048` | 48.07 ms (536 MiB) | **60.59 ms (1055 MiB)** | *skipped* | 1.26× (+26.0%) | — |

![Round 3: Fused Triton wilson-rope](results/r3_fused_triton.png)

---

### 3. ~15.1M Approximately Parameter-Matched Python Code LM (Host-Harvested `.py` Files, File-Level Split)
8 layers, `dim=384`, 6 heads, `ctx=256` train → `256 / 512 / 1024` eval on 670 Python source files harvested from the Colab host's stdlib + `torch.nn` + `numpy` (file-level split, FP16 Tensor Cores, plus strictly causal **fake-quantized linear-layer** W4A4 evaluation):

| Model (Round 4 — `15.084M–15.087M`, ≈0.02% diff) | Params | Throughput | `ctx=256` (ID) | `ctx=512` (2×) | `ctx=1024` (4×) | Code Struct `)]}:\n` (256/512/1024) | Fake W4A4 @ 256 |
|---|---:|---:|---:|---:|---:|---|---:|
| **Repeated-Freq RoPE** (`mlp=1120`) | 15,084,288 | 61.7k tok/s | 3.042 | 5.695 | 12.817 | 60.9% / 47.5% / 30.3% | 3.32 |
| **Abelian $U(1)$ QKV** (`α₀=0.02, mlp=1088`) | 15,085,824 | 62.2k tok/s | **3.000** | **4.196** | 7.940 | 63.0% / **52.8%** / 40.3% | **3.28** |
| **$SU(2)$ QK-Only** (`α₀=0.02, mlp=1024`) | 15,087,360 | **65.1k tok/s** | 3.237 | 4.707 | 8.512 | **63.4%** / 51.6% / 35.1% | 3.67 |
| **$SU(2)$ Full QKV** (`α₀=0.02, mlp=1024`, R4 run) | 15,087,360 | 62.7k tok/s | 3.702 | 4.400 | **5.000** | 57.1% / 48.6% / **41.0%** | 3.99 |
| *$SU(2)$ Full QKV (R3 run, same hparams/seed 42)* | *15,087,360* | *58.2k tok/s* | ***2.960*** | ***3.890*** | *6.501* | ***66.2% / 59.7% / 44.7%*** | ***3.29*** |

![Round 4: Exact 15.09M 4-Way Real Python Code LM](results/r4_15m_ablation.png)

---

### 4. Round 5: 3-Seed Controlled Stability Sweep (Conventional 32-Freq RoPE + Fixed Target Tokens)
To resolve the R3/R4 single-seed variance and all peer-review control items, we ran **3 independent seeds (`42, 137, 2026`)** at `lr=1e-3` using the packaged `WilsonGaugeAttention` (`base_sign=-1.0`), a **conventional 32-frequency RoPE** baseline, an **independent per-seed data RNG** (identical batches across models), `GradScaler` skip tracking, a SHA-256 corpus manifest (`8d7e8ee1bc9038ce`), and **fixed-target evaluation** (scoring the exact same `16,384` validation target tokens at `ctx=256`, `512`, and `1024`):

| Model (`15.084M–15.087M`, 3 seeds, `900` steps) | Mean Speed | `ctx=256` (ID) | `ctx=512` (2× OOD) | `ctx=1024` (4× OOD) |
|---|---:|---|---|---|
| **Conventional 32-Freq RoPE** | 60.3k tok/s | 4.387 ± 0.605 | 5.113 ± 0.328 | 7.844 ± 1.052 |
| **Abelian $U(1)$ QKV** (`α₀=0.02`) | 58.4k tok/s | **3.915 ± 0.447** | 4.900 ± 0.232 | 11.226 ± 4.157 |
| **$SU(2)$ Full QKV** (`α₀=0.02`) | **59.3k tok/s** *(98.3% RoPE)* | 4.017 ± 0.225 | **4.326 ± 0.050** *(3/3 seeds)* | **5.687 ± 0.633** *(3/3 seeds)* |

At `lr=1e-3`, **`SU(2)` Full QKV** beat both conventional 32-frequency RoPE and Abelian $U(1)$ QKV on **all 3 out of 3 seeds** at both `ctx=512` and `ctx=1024`, achieved the lowest seed-to-seed variance at every length, and ran at **98.3% of conventional RoPE's end-to-end training throughput**.

![Round 5: 3-Seed Fixed-Target 15.1M Python Code LM](results/r5_wilson_multiseed.png)

---

## Honest Limitations & Open Controls

1. **Unexplained run-to-run variability between R3 and R4 `SU(2) Full QKV`:** Both runs used seed 42, identical initial weights, and identical architecture (`15,087,360` params), yet R3 converged to `2.960 / 3.890 / 6.501` while R4 converged to `3.702 / 4.400 / 5.000`. These are **not** independent seed replicates; FP16 `GradScaler` step skips or GPU nondeterminism remain plausible causes. In the directly controlled R4 run alone, `SU(2) QKV` beat `SU(2) QK-Only` at long context (`ctx=512, 1024`) while `SU(2) QK-Only` had lower in-distribution PPL (`3.237` vs `3.702`), and `Abelian U(1) QKV` beat repeated-frequency RoPE across all metrics.
2. **Repeated-frequency RoPE baseline:** The RoPE baseline uses 16 frequencies repeated twice per 64-dim head to match the 16 quaternion blocks; a conventional 32-frequency RoPE baseline is not yet included.
3. **Evaluation corpus & context-length slicing:** The Python corpus was harvested from the Colab VM's local Python environment (no archived file manifest), and each context length scored the first 40 validation chunks (so `ctx=256/512/1024` evaluated 10k / 20k / 41k tokens respectively — within-context comparisons use identical text, while cross-context slopes include changing validation prefixes).
4. **Fake W4A4 evaluation:** Post-training quantization applies per-channel weight and strictly causal per-token activation fake quantization to non-head `nn.Linear` layers only (embeddings, output head, attention, and quaternion ops remain FP16/FP32).
5. **Multi-token Mini-Python (`SWAP / ROT3 / NOP`, 4 tokens/statement):** In `results/r4_gated_python_trace.png`, non-abelian `SU(2)` beat Abelian $U(1)$ (`77.4%` vs `58.6%` mean per-statement accuracy) and RoPE (`33.1%`) at `16` statements, but final-statement accuracy was only `19.0%–21.1%` ID and dropped to `0.59%–0.78%` at 8× length (`128` statements).

---

## Related Work

- **PaTH Attention** (Yang et al., 2025) accumulates data-dependent non-commuting Householder reflections for state tracking using a custom chunked attention kernel; `wilson-rope` explores compact block-diagonal $SU(2)$ unit quaternions with full $Q/K/V$ + output transport so standard unmodified FlashAttention / SDPA can be reused directly.
- **LieRE** (Ostmeier et al., 2024) and **Quaternion / Clifford RoPE** generalize RoPE via Lie groups and rotors for static relative positions.
- **Attention as Lattice Gauge Theory** (Sarkar et al., 2026) formalizes relational attention through Wilson lines and Wilson loops.

---

## Repository Layout

- `wilson_rope/` — reusable `WilsonGaugeAttention` module + fused Triton / PyTorch fallback kernels
- `experiments/` — historical Round 1–4 scripts (`exp1` through `r4`)
- `results/` — raw JSON metrics and PNG charts from every T4 run
- `tests/test_wilson_rope.py` — unit tests (Wilson-line cancellation, $\alpha=0$ repeated-frequency RoPE equivalence, strict causality, `T=1`, non-contiguous inputs, FP16/BF16 zero-vector gradients, and input validation)

```bash
pip install -e .
python tests/test_wilson_rope.py
```
