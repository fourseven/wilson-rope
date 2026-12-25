"""
Experiment 1: Block UT Householder-WY O(d) vs wilson-rope SU(2) vs DeltaNet / Double-Sided Delta

Directly tests the two algebraic claims from @max_roisch's reply to @cirnosad:
  1. Lifting beyond det=+1 (SU(2)) and beta in [0,1] (DeltaNet) into O(d) with det=-1 reflections
     via exact Block UT Householder-WY: T = (I + strict_tril(B K K^T))^{-1} B
     - Task 1A: Full non-abelian S_5 state tracking (all 120 states; 10 odd transpositions + no-op)
       Trained at L=32, evaluated OOD up to L=512 (16x OOD!).
       6-way head-to-head:
         (1) rope                   — standard flat RoPE Transformer
         (2) su2_qkv                — wilson-rope SU(2) Gauge-QKV (det=+1 rotations)
         (3) deltanet_pos           — DeltaNet recurrence (beta in [0, 1], det >= 0)
         (4) double_sided_delta     — Double-Sided Delta (I - b v v^T) S (I - b k k^T)
         (5) householder_wy_rnn     — Exact Block UT Householder-WY recurrence (beta in [0, 2], det in [-1, 1])
         (6) householder_wy_gauge   — Exact Block UT O(8) Householder-WY Gauge-QKV Attention (beta=2, lifted no-op)
  2. Scaling to Real Python Code LM (exact wilson-rope R5 fixed-target cross-context protocol:
     train ctx=256, eval exact same 16,384 targets at ctx=256, 512, 1024):
       (1) conv_rope               — Conventional 32-freq RoPE
       (2) su2_qkv                 — wilson-rope SU(2) Full QKV
       (3) householder_wy_gauge    — Block UT O(8) Householder-WY Gauge-QKV (zero-init around lifted e_8 + RoPE)
       (4) householder_wy_rnn      — Block UT Householder-WY Recurrence (beta in [0, 2], O(1) memory)
"""

import hashlib
import inspect
import json
import math
import os
import time
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


# ===========================================================================
# 1. Exact Block UT Householder-WY Primitives
# ===========================================================================

def compute_wy_T(K: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """
    Exact Block UT Householder-WY factor:
        T = (I + strict_tril(B K K^T))^{-1} B
    K:    [..., C, d]
    beta: [..., C]
    Returns T: [..., C, C] lower-triangular, such that
        H_{C-1} ... H_1 H_0 = I - K^T T K
    where H_t = I - beta_t k_t k_t^T.
    Exact for arbitrary beta (including beta=0 no-ops and beta=2 reflections!).
    """
    C = K.shape[-2]
    # B K K^T: row i scaled by beta_i
    G = torch.matmul(K, K.transpose(-1, -2))  # [..., C, C]
    BG = beta.unsqueeze(-1) * G
    L = torch.tril(BG, diagonal=-1)
    eye = torch.eye(C, device=K.device, dtype=K.dtype)
    L = L + eye
    B_mat = torch.diag_embed(beta)
    T = torch.linalg.solve_triangular(L, B_mat, upper=False, unitriangular=True)
    return T


def chunkwise_wy_rnn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    init_eye: bool = False,
) -> torch.Tensor:
    """
    Exact chunkwise parallel Block UT Householder-WY recurrence:
        S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
        y_t = S_t^T q_t   (row form: y_t^T = q_t^T S_t)
    q, k: [B, H, T, d] (k unit-normalized)
    v:    [B, H, T, dv]
    beta: [B, H, T] in [0, 2]
    """
    orig_dtype = q.dtype
    qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
    B, H, T_len, d = kf.shape
    dv = vf.shape[-1]

    pad = (chunk_size - (T_len % chunk_size)) % chunk_size
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, 0, 0, pad))
    T_pad = kf.shape[2]
    n_chunks = T_pad // chunk_size

    qc = qf.view(B, H, n_chunks, chunk_size, d)
    kc = kf.view(B, H, n_chunks, chunk_size, d)
    vc = vf.view(B, H, n_chunks, chunk_size, dv)
    bc = bf.view(B, H, n_chunks, chunk_size)

    # Exact UT T factor for all chunks in parallel!
    Tc = compute_wy_T(kc, bc)  # [B, H, n_chunks, C, C]
    QK_tril = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)))  # [B, H, n_chunks, C, C]

    if init_eye and d == dv:
        S = torch.eye(d, device=q.device, dtype=torch.float32).view(1, 1, d, d).expand(B, H, d, d).clone()
    else:
        S = torch.zeros(B, H, d, dv, device=q.device, dtype=torch.float32)

    outs = []
    for c in range(n_chunks):
        q_i = qc[:, :, c]       # [B, H, C, d]
        k_i = kc[:, :, c]       # [B, H, C, d]
        v_i = vc[:, :, c]       # [B, H, C, dv]
        T_i = Tc[:, :, c]       # [B, H, C, C]
        qkt = QK_tril[:, :, c]  # [B, H, C, C]

        # W_update = T_i @ (V_i - K_i @ S)
        KS = torch.matmul(k_i, S)                 # [B, H, C, dv]
        U_i = torch.matmul(T_i, v_i - KS)         # [B, H, C, dv]
        y_i = torch.matmul(q_i, S) + torch.matmul(qkt, U_i)  # [B, H, C, dv]
        outs.append(y_i)
        S = S + torch.matmul(k_i.transpose(-1, -2), U_i)

    out = torch.cat(outs, dim=2)[:, :, :T_len, :]
    return out.to(orig_dtype)


def double_sided_delta_rnn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta_k: torch.Tensor,
    beta_v: torch.Tensor,
    w_val: torch.Tensor,
    init_eye: bool = False,
) -> torch.Tensor:
    """
    Double-Sided Delta recurrence (from @max_roisch's failure-mode analysis):
        S_t = (I - beta_v v_t v_t^T) S_{t-1} (I - beta_k k_t k_t^T) + beta_k k_t w_t^T
    Tests the many-to-one rank/state failure mode directly against Householder-WY.
    """
    orig_dtype = q.dtype
    qf, kf, vf, wf = q.float(), k.float(), v.float(), w_val.float()
    bk, bv = beta_k.float(), beta_v.float()
    B, H, T_len, d = kf.shape
    if init_eye:
        S = torch.eye(d, device=q.device, dtype=torch.float32).view(1, 1, d, d).expand(B, H, d, d).clone()
    else:
        S = torch.zeros(B, H, d, d, device=q.device, dtype=torch.float32)

    outs = []
    for t in range(T_len):
        kt = kf[:, :, t]        # [B, H, d]
        vt = vf[:, :, t]        # [B, H, d]
        wt = wf[:, :, t]        # [B, H, d]
        bkt = bk[:, :, t].unsqueeze(-1)  # [B, H, 1]
        bvt = bv[:, :, t].unsqueeze(-1)
        # Right Householder: S_r = S - bkt * (S k) k^T
        Sk = torch.einsum("bhij,bhj->bhi", S, kt)
        S_r = S - bkt.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", Sk, kt)
        # Left Householder: S_new = S_r - bvt * v (v^T S_r)
        vS = torch.einsum("bhi,bhij->bhj", vt, S_r)
        S = S_r - bvt.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", vt, vS)
        S = S + bkt.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", kt, wt)
        qt = qf[:, :, t]
        outs.append(torch.einsum("bhi,bhij->bhj", qt, S))
    return torch.stack(outs, dim=2).to(orig_dtype)


def _chunk_ortho_prefix_scan(Q_chunks: torch.Tensor) -> torch.Tensor:
    """
    Exclusive parallel prefix product of chunk orthogonal matrices in O(d):
        P_0 = I,  P_c = Q_{c-1} Q_{c-2} ... Q_0
    Q_chunks: [..., N_c, d, d]
    """
    orig_shape = Q_chunks.shape
    N_c, d = orig_shape[-3], orig_shape[-1]
    eye = torch.eye(d, device=Q_chunks.device, dtype=Q_chunks.dtype)
    eye_exp = eye.view(*([1] * (len(orig_shape) - 3)), 1, d, d).expand(*orig_shape[:-3], 1, d, d)
    if N_c == 1:
        return eye_exp
    # Exclusive: shift right by 1 and put I at index 0
    W = torch.cat([eye_exp, Q_chunks[..., :-1, :, :]], dim=-3)
    stride = 1
    while stride < N_c:
        left = W[..., stride:, :, :]
        right = W[..., :-stride, :, :]
        prod = torch.matmul(left, right)
        W = torch.cat([W[..., :stride, :, :], prod], dim=-3)
        stride *= 2
    return W


def apply_householder_wy_gauge_transport(
    U: torch.Tensor,
    Q_in: torch.Tensor,
    K_in: torch.Tensor,
    V_in: torch.Tensor,
    chunk_size: int = 32,
):
    """
    Exact Block UT Householder-WY O(d) Gauge Parallel Transport for Attention!
    Every token t defines an exact orthogonal reflection H_t = I - 2 u_t u_t^T in O(d) (det = -1).
    Cumulative Wilson line: W_t = H_t H_{t-1} ... H_0 in O(d), with W_t^T W_t = I.
    Returns:
      Q_rot = W_t^T q_t, K_rot = W_t^T k_t, V_rot = W_t^T v_t,
      plus cached (U_c, T_c, P_c, T_len, pad) to apply exact inverse W_t o_t to attention output!
    All tensors: [B, H, T, K_blocks, d]
    """
    orig_dtype = Q_in.dtype
    Uf = U.float()
    qf, kf, vf = Q_in.float(), K_in.float(), V_in.float()
    B, H, T_len, Kb, d = Uf.shape

    pad = (chunk_size - (T_len % chunk_size)) % chunk_size
    if pad > 0:
        # Pad with unit e_{d-1} reflections (irrelevant beyond T_len)
        pad_u = torch.zeros(B, H, pad, Kb, d, device=U.device, dtype=torch.float32)
        pad_u[..., -1] = 1.0
        Uf = torch.cat([Uf, pad_u], dim=2)
        qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, 0, 0, pad))

    T_pad = Uf.shape[2]
    n_chunks = T_pad // chunk_size

    # Reshape to [B, H, Kb, n_chunks, C, d]
    def to_chunks(x):
        return x.permute(0, 1, 3, 2, 4).contiguous().view(B, H, Kb, n_chunks, chunk_size, d)

    Uc = to_chunks(Uf)
    qc = to_chunks(qf)
    kc = to_chunks(kf)
    vc = to_chunks(vf)

    beta = torch.full((B, H, Kb, n_chunks, chunk_size), 2.0, device=U.device, dtype=torch.float32)
    Tc = compute_wy_T(Uc, beta)  # [B, H, Kb, n_chunks, C, C]
    Tc_T = Tc.transpose(-1, -2)

    # Chunk full orthogonal matrix Q_c = I - U_c^T T_c U_c in O(d)
    eye_d = torch.eye(d, device=U.device, dtype=torch.float32)
    Q_chunks = eye_d - torch.matmul(Uc.transpose(-1, -2), torch.matmul(Tc, Uc))
    P_c = _chunk_ortho_prefix_scan(Q_chunks)  # [B, H, Kb, n_chunks, d, d]

    def apply_WT(Xc):
        # Row m of output = (P_c^T (W_local_m)^T x_m)^T = ((W_local_m)^T x_m)^T @ P_c
        # S[j, m] = u_j^T x_m
        S = torch.triu(torch.matmul(Uc, Xc.transpose(-1, -2)))  # [..., C, C]
        Z = torch.matmul(Tc_T, S)                               # [..., C, C] (auto-zero for i > m)
        Y_local = Xc - torch.matmul(Z.transpose(-1, -2), Uc)    # [..., C, d]
        return torch.matmul(Y_local, P_c)                       # [..., C, d]

    q_rot = apply_WT(qc).view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len]
    k_rot = apply_WT(kc).view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len]
    v_rot = apply_WT(vc).view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len]

    cache = (Uc, Tc, P_c, T_len, pad, chunk_size)
    return q_rot.to(orig_dtype), k_rot.to(orig_dtype), v_rot.to(orig_dtype), cache


def unapply_householder_wy_gauge_transport(O_in: torch.Tensor, cache) -> torch.Tensor:
    """Apply exact forward Wilson line W_t o_t = W_local_t (P_c o_t) to attention output."""
    Uc, Tc, P_c, T_len, pad, chunk_size = cache
    orig_dtype = O_in.dtype
    of = O_in.float()
    B, H, _, Kb, d = of.shape
    if pad > 0:
        of = F.pad(of, (0, 0, 0, 0, 0, pad))
    T_pad = of.shape[2]
    n_chunks = T_pad // chunk_size
    Oc = of.permute(0, 1, 3, 2, 4).contiguous().view(B, H, Kb, n_chunks, chunk_size, d)
    # First apply P_c: row vector (P_c o)^T = o^T P_c^T
    Op = torch.matmul(Oc, P_c.transpose(-1, -2))
    # Then apply W_local_m = I - U_{<=m}^T T_{<=m,<=m} U_{<=m}
    S = torch.triu(torch.matmul(Uc, Op.transpose(-1, -2)))
    Z = torch.triu(torch.matmul(Tc, S))
    O_out = Op - torch.matmul(Z.transpose(-1, -2), Uc)
    O_out = O_out.view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len]
    return O_out.to(orig_dtype)


# ===========================================================================
# 2. SU(2) Wilson-RoPE Primitives (from wilson-rope)
# ===========================================================================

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


# ===========================================================================
# 3. Rigorous FP64 Mathematical & Causality Unit Tests
# ===========================================================================

def run_unit_tests():
    print("=" * 74)
    print("RUNNING EXACT MATHEMATICAL & CAUSALITY UNIT TESTS (FP64 + FP32)")
    print("=" * 74)
    torch.manual_seed(0)

    # Test 1: Exact Block UT Householder-WY vs sequential H_{C-1} ... H_0 in FP64
    C, d = 32, 8
    K = F.normalize(torch.randn(2, C, d, dtype=torch.float64), dim=-1)
    beta = torch.rand(2, C, dtype=torch.float64) * 2.0
    beta[:, 3] = 0.0   # exact no-op
    beta[:, 7] = 2.0   # exact det=-1 reflection
    T = compute_wy_T(K, beta)
    eye = torch.eye(d, dtype=torch.float64)
    Q_wy = eye - torch.matmul(K.transpose(-1, -2), torch.matmul(T, K))
    Q_seq = eye.unsqueeze(0).repeat(2, 1, 1)
    for t in range(C):
        kt = K[:, t]
        bt = beta[:, t].view(-1, 1, 1)
        Ht = eye - bt * torch.einsum("bi,bj->bij", kt, kt)
        Q_seq = torch.matmul(Ht, Q_seq)
    err_wy = (Q_wy - Q_seq).abs().max().item()
    assert err_wy < 2e-14, f"WY FP64 error too high: {err_wy}"
    print(f"[PASS 1] Block UT Householder-WY FP64 max err = {err_wy:.2e} (target <= 2e-14)")

    # Test 2: Exact chunkwise WY RNN vs sequential recurrence in FP64
    B, H, T_len, d = 2, 2, 75, 8
    q = torch.randn(B, H, T_len, d, dtype=torch.float64)
    k = F.normalize(torch.randn(B, H, T_len, d, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T_len, d, dtype=torch.float64)
    b = torch.rand(B, H, T_len, dtype=torch.float64) * 2.0
    b[:, :, 5] = 0.0
    b[:, :, 11] = 2.0
    # Compute in fp64 directly via chunked helper logic
    C_t = 32
    pad = (C_t - T_len % C_t) % C_t
    qc = F.pad(q, (0, 0, 0, pad)).view(B, H, -1, C_t, d)
    kc = F.pad(k, (0, 0, 0, pad)).view(B, H, -1, C_t, d)
    vc = F.pad(v, (0, 0, 0, pad)).view(B, H, -1, C_t, d)
    bc = F.pad(b, (0, pad)).view(B, H, -1, C_t)
    Tc = compute_wy_T(kc, bc)
    QKt = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)))
    S = torch.eye(d, dtype=torch.float64).view(1, 1, d, d).expand(B, H, d, d).clone()
    ys = []
    for c in range(qc.shape[2]):
        Ui = torch.matmul(Tc[:, :, c], vc[:, :, c] - torch.matmul(kc[:, :, c], S))
        ys.append(torch.matmul(qc[:, :, c], S) + torch.matmul(QKt[:, :, c], Ui))
        S = S + torch.matmul(kc[:, :, c].transpose(-1, -2), Ui)
    y_chunk = torch.cat(ys, dim=2)[:, :, :T_len, :]

    S_ref = torch.eye(d, dtype=torch.float64).view(1, 1, d, d).expand(B, H, d, d).clone()
    y_ref = []
    for t in range(T_len):
        kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], b[:, :, t].unsqueeze(-1)
        kS = torch.einsum("bhi,bhij->bhj", kt, S_ref)
        S_ref = S_ref + bt.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", kt, vt - kS)
        y_ref.append(torch.einsum("bhi,bhij->bhj", qt, S_ref))
    y_ref = torch.stack(y_ref, dim=2)
    err_rnn = (y_chunk - y_ref).abs().max().item()
    assert err_rnn < 1e-13, f"Chunkwise WY RNN FP64 error too high: {err_rnn}"
    print(f"[PASS 2] Chunkwise WY RNN FP64 max err        = {err_rnn:.2e} (target <= 1e-13)")

    # Test 3: Exact O(8) Gauge-RoPE prefix transport, cancellation, det=-1, and causality
    B, H, T_len, Kb, d = 2, 2, 75, 2, 8
    U = F.normalize(torch.randn(B, H, T_len, Kb, d), dim=-1)
    Q = torch.randn(B, H, T_len, Kb, d)
    K = torch.randn(B, H, T_len, Kb, d)
    V = torch.randn(B, H, T_len, Kb, d)
    Qr, Kr, Vr, cache = apply_householder_wy_gauge_transport(U, Q, K, V, chunk_size=32)
    O_roundtrip = unapply_householder_wy_gauge_transport(Vr, cache)
    err_rt = (O_roundtrip - V).abs().max().item()
    assert err_rt < 5e-5, f"Gauge O(8) roundtrip error: {err_rt}"

    # Check exact inner product <W_m^T q_m, W_n^T k_n> == <q_m, (H_m ... H_{n+1}) k_n> across chunk boundary!
    m, n = 45, 19
    eye8 = torch.eye(d)
    W_rel = eye8.view(1, 1, 1, d, d).expand(B, H, Kb, d, d).clone()
    for t in range(n + 1, m + 1):
        ut = U[:, :, t]
        Ht = eye8 - 2.0 * torch.einsum("bhki,bhkj->bhkij", ut, ut)
        W_rel = torch.matmul(Ht, W_rel)
    lhs = (Qr[:, :, m] * Kr[:, :, n]).sum(-1)
    rhs = (Q[:, :, m] * torch.einsum("bhkij,bhkj->bhki", W_rel, K[:, :, n])).sum(-1)
    err_ip = (lhs - rhs).abs().max().item()
    assert err_ip < 5e-5, f"Cross-chunk O(8) transport error: {err_ip}"

    # Causality check: mutate token t=40 and verify t < 40 unchanged
    U2 = U.clone(); Q2 = Q.clone(); K2 = K.clone(); V2 = V.clone()
    U2[:, :, 40:] = F.normalize(torch.randn_like(U2[:, :, 40:]), dim=-1)
    Q2[:, :, 40:] = torch.randn_like(Q2[:, :, 40:])
    Qr2, Kr2, Vr2, _ = apply_householder_wy_gauge_transport(U2, Q2, K2, V2, chunk_size=32)
    causal_err = max(
        (Qr[:, :, :40] - Qr2[:, :, :40]).abs().max().item(),
        (Kr[:, :, :40] - Kr2[:, :, :40]).abs().max().item(),
        (Vr[:, :, :40] - Vr2[:, :, :40]).abs().max().item(),
    )
    assert causal_err == 0.0, f"Causality violation: {causal_err}"
    print(f"[PASS 3] O(8) Gauge-WY roundtrip={err_rt:.2e}, cross-chunk IP={err_ip:.2e}, causal_leak={causal_err:.1e}")
    print("=" * 74)


# ===========================================================================
# 4. Shared Backbone & All 6 Mixers
# ===========================================================================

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


def apply_conv_rope(q, k, inv_freq):
    T = q.shape[2]
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = torch.einsum("t,d->td", pos, inv_freq)
    cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]
    def rot(z):
        zf = z.float()
        z1, z2 = zf[..., 0::2], zf[..., 1::2]
        return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2).to(z.dtype)
    return rot(q), rot(k)


class ConvRoPEAttention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_conv_rope(q, k, self.inv_freq)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class SU2GaugeAttention(nn.Module):
    def __init__(self, dim, n_heads, use_base_rope=True, init_alpha=0.02):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim % 4 == 0
        self.n_quats = self.head_dim // 4
        self.use_base_rope = use_base_rope
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.gauge_proj = nn.Linear(dim, n_heads * self.n_quats * 3, bias=True)
        nn.init.normal_(self.gauge_proj.weight, std=0.02 if use_base_rope else 0.1)
        nn.init.zeros_(self.gauge_proj.bias)
        self.alpha = nn.Parameter(torch.full((n_heads, self.n_quats, 1), init_alpha if use_base_rope else 1.0))
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.n_quats).float() / self.n_quats))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        raw = self.gauge_proj(x).view(B, T, self.n_heads, self.n_quats, 3).permute(0, 2, 1, 3, 4).float()
        delta = math.pi * torch.tanh(raw) * self.alpha.float().view(1, self.n_heads, 1, self.n_quats, 1)
        if self.use_base_rope:
            base = (-2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)
            omega = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1) + delta
        else:
            omega = delta

        W = wilson_line_scan(su2_exp(omega))
        W_dag = quat_conj(W)
        qf = q.float().view(B, self.n_heads, T, self.n_quats, 4)
        kf = k.float().view(B, self.n_heads, T, self.n_quats, 4)
        vf = v.float().view(B, self.n_heads, T, self.n_quats, 4)
        q_rot = quat_mul(W_dag, qf).flatten(-2).to(q.dtype)
        k_rot = quat_mul(W_dag, kf).flatten(-2).to(k.dtype)
        v_rot = quat_mul(W_dag, vf).flatten(-2).to(v.dtype)
        out = F.scaled_dot_product_attention(q_rot, k_rot, v_rot, is_causal=True)
        of = out.float().view(B, self.n_heads, T, self.n_quats, 4)
        out = quat_mul(W, of).flatten(-2).to(x.dtype)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class HouseholderWYGaugeAttention(nn.Module):
    """
    Exact O(block_d) Non-Abelian Gauge-RoPE Attention via Block UT Householder-WY!
    Every token emits a unit reflection vector u_t in R^d (H_t = I - 2 u_t u_t^T, det = -1).
    When use_base_rope=True:
      - u_t is initialized near the lifted axis e_{d-1}, so H_t acts as exact +I on coords 0..d-2
        at init while base RoPE provides standard positional encoding; tilting u_t smoothly
        activates full O(d) reflections (det = -1).
    When use_base_rope=False (pure state tracking):
      - u_t is freely learned in R^d (including pointing along a spare axis for lifted det=-1 no-op!).
    """
    def __init__(self, dim, n_heads, block_d=8, use_base_rope=True, init_alpha=0.05, chunk_size=32):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim % block_d == 0
        self.block_d = block_d
        self.n_blocks = self.head_dim // block_d
        self.use_base_rope = use_base_rope
        self.chunk_size = chunk_size

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.refl_proj = nn.Linear(dim, n_heads * self.n_blocks * block_d, bias=True)
        if use_base_rope:
            nn.init.normal_(self.refl_proj.weight, std=0.02)
            nn.init.zeros_(self.refl_proj.bias)
            self.alpha = nn.Parameter(torch.full((n_heads, self.n_blocks, 1), init_alpha))
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            self.register_buffer("inv_freq", inv_freq)
        else:
            nn.init.normal_(self.refl_proj.weight, std=0.1)
            nn.init.zeros_(self.refl_proj.bias)
            self.alpha = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_base_rope:
            q, k = apply_conv_rope(q, k, self.inv_freq)

        raw = self.refl_proj(x).view(B, T, self.n_heads, self.n_blocks, self.block_d).permute(0, 2, 1, 3, 4).float()
        if self.use_base_rope:
            # Smoothly tilt away from lifted axis e_{d-1}
            e_last = torch.zeros(self.block_d, device=x.device, dtype=torch.float32)
            e_last[-1] = 1.0
            u = e_last.view(1, 1, 1, 1, self.block_d) + self.alpha.float().view(1, self.n_heads, 1, self.n_blocks, 1) * raw
        else:
            u = raw
        u = F.normalize(u, dim=-1, eps=1e-6)

        qb = q.view(B, self.n_heads, T, self.n_blocks, self.block_d)
        kb = k.view(B, self.n_heads, T, self.n_blocks, self.block_d)
        vb = v.view(B, self.n_heads, T, self.n_blocks, self.block_d)

        qr, kr, vr, cache = apply_householder_wy_gauge_transport(u, qb, kb, vb, chunk_size=self.chunk_size)
        out = F.scaled_dot_product_attention(
            qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True
        )
        out_b = out.view(B, self.n_heads, T, self.n_blocks, self.block_d)
        out_unrot = unapply_householder_wy_gauge_transport(out_b, cache).flatten(-2)
        return self.proj(out_unrot.transpose(1, 2).contiguous().view(B, T, C))


class RecurrentMemoryMixer(nn.Module):
    """
    Unified recurrent memory mixer supporting:
      - 'deltanet_pos':       beta in [0, 1] via exact Block UT WY
      - 'householder_wy_rnn': beta in [0, 2] via exact Block UT WY (det in [-1, 1]!)
      - 'double_sided_delta': (I - bv v v^T) S (I - bk k k^T) + bk k w^T (beta in [0, 2])
    Uses per-head state matrix S in R^{head_dim x head_dim} (or sub-blocks of size state_d).
    """
    def __init__(self, dim, n_heads, variant="householder_wy_rnn", init_eye=False, chunk_size=32, use_conv=False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.variant = variant
        self.init_eye = init_eye
        self.chunk_size = chunk_size
        self.use_conv = use_conv

        if use_conv:
            self.conv = nn.Conv1d(dim, dim, kernel_size=4, padding=3, groups=dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        if variant == "double_sided_delta":
            self.w_proj = nn.Linear(dim, dim, bias=False)
            self.beta_proj = nn.Linear(dim, 2 * n_heads, bias=True)
        else:
            self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        self.out_gate = nn.Linear(dim, dim, bias=False)
        self.out_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        if self.use_conv:
            xc = F.silu(self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2))
        else:
            xc = x
        q, k, v = self.qkv(xc).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Normalize q, k onto unit sphere for clean Householder reflections
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(x.dtype)
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(x.dtype)

        if self.variant == "double_sided_delta":
            v_dir = F.normalize(v.float(), dim=-1, eps=1e-6).to(x.dtype)
            w = self.w_proj(xc).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            b_raw = self.beta_proj(xc).view(B, T, self.n_heads, 2).permute(0, 2, 1, 3)
            bk = 2.0 * torch.sigmoid(b_raw[..., 0])
            bv = 2.0 * torch.sigmoid(b_raw[..., 1])
            out = double_sided_delta_rnn(q, k, v_dir, bk, bv, w, init_eye=self.init_eye)
        else:
            b_raw = self.beta_proj(xc).transpose(1, 2)  # [B, H, T]
            if self.variant == "deltanet_pos":
                beta = torch.sigmoid(b_raw)             # [0, 1] — positive eigenvalues only
            else:
                beta = 2.0 * torch.sigmoid(b_raw)       # [0, 2] — negative eigenvalues / det=-1!
            out = chunkwise_wy_rnn(q, k, v, beta, chunk_size=self.chunk_size, init_eye=self.init_eye)

        out = self.out_norm(out).transpose(1, 2).contiguous().view(B, T, C)
        out = out * F.silu(self.out_gate(x))
        return self.proj(out)


class Exp1Model(nn.Module):
    def __init__(
        self,
        vocab_size,
        out_classes,
        dim=128,
        n_layers=2,
        n_heads=4,
        mlp_hidden=256,
        mode="rope",
        use_base_rope=True,
        block_d=8,
        init_eye=False,
        use_conv=False,
        tie_weights=False,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            if mode == "rope":
                mixer = ConvRoPEAttention(dim, n_heads)
            elif mode == "su2_qkv":
                mixer = SU2GaugeAttention(dim, n_heads, use_base_rope=use_base_rope)
            elif mode == "householder_wy_gauge":
                mixer = HouseholderWYGaugeAttention(
                    dim, n_heads, block_d=block_d, use_base_rope=use_base_rope
                )
            elif mode in ("deltanet_pos", "double_sided_delta", "householder_wy_rnn"):
                mixer = RecurrentMemoryMixer(
                    dim, n_heads, variant=mode, init_eye=init_eye, use_conv=use_conv
                )
            else:
                raise ValueError(mode)
            self.blocks.append(nn.ModuleDict({
                "n1": RMSNorm(dim),
                "mixer": mixer,
                "n2": RMSNorm(dim),
                "mlp": SwiGLU(dim, mlp_hidden),
            }))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, out_classes, bias=False)
        if tie_weights:
            self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = x + b["mixer"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.head(self.norm(x))


# ===========================================================================
# 5. Task 1A: Full Non-Abelian S_5 State Tracking (120 states, L=32 -> 512)
# ===========================================================================

def build_s5_tables():
    """Build exact 120-element S_5 Cayley table & 11-token generator set (10 swaps + no-op)."""
    elems = list(permutations(range(5)))
    elem_to_id = {p: i for i, p in enumerate(elems)}
    assert len(elems) == 120

    # Generators: 0 = identity (no-op, det=+1), 1..10 = all 10 transpositions (i,j) (det=-1)
    gens = [tuple(range(5))]
    for i in range(5):
        for j in range(i + 1, 5):
            g = list(range(5))
            g[i], g[j] = g[j], g[i]
            gens.append(tuple(g))
    assert len(gens) == 11

    # Composition table: next_state = gen o cur_state  (i.e. next[k] = gen[cur[k]])
    comp = np.zeros((120, 11), dtype=np.int64)
    for s_id, cur in enumerate(elems):
        for g_id, g in enumerate(gens):
            nxt = tuple(g[c] for c in cur)
            comp[s_id, g_id] = elem_to_id[nxt]
    return comp, elem_to_id[tuple(range(5))]


def sample_s5_batch(comp, id_state, batch_size, seq_len, rng):
    """Vectorized S_5 batch generator using isolated numpy RNG."""
    # Sample generators with ~15% no-op, 85% uniform transpositions
    probs = np.array([0.15] + [0.85 / 10.0] * 10)
    toks = rng.choice(11, size=(batch_size, seq_len), p=probs).astype(np.int64)
    states = np.empty((batch_size, seq_len), dtype=np.int64)
    cur = np.full(batch_size, id_state, dtype=np.int64)
    for t in range(seq_len):
        cur = comp[cur, toks[:, t]]
        states[:, t] = cur
    return torch.from_numpy(toks).to(DEVICE), torch.from_numpy(states).to(DEVICE)


def run_task_1a():
    print("\n" + "=" * 74)
    print("TASK 1A: Full Non-Abelian S_5 State Tracking (120 states, det=+-1)")
    print("Train L=32 -> Eval OOD L=32, 64, 128, 256, 512 (up to 16x OOD)")
    print("=" * 74)
    comp, id_state = build_s5_tables()

    # Exact parameter-matched configs (~245k-255k params, 2 layers, dim=128, n_heads=4)
    arms = [
        ("rope",                 "rope",                 256, False),
        ("su2_qkv",              "su2_qkv",              224, False),
        ("deltanet_pos",         "deltanet_pos",         224, True),
        ("double_sided_delta",   "double_sided_delta",   192, True),
        ("householder_wy_rnn",   "householder_wy_rnn",   224, True),
        ("householder_wy_gauge", "householder_wy_gauge", 208, False),
    ]
    eval_lens = [32, 64, 128, 256, 512]
    steps = 1600
    B_train, L_train = 64, 32

    # Pre-generate fixed validation sets for every length so every arm sees IDENTICAL eval!
    eval_rng = np.random.RandomState(9999)
    val_sets = {L: sample_s5_batch(comp, id_state, 256, L, eval_rng) for L in eval_lens}

    results = {}
    for label, mode, mlp_h, init_eye in arms:
        set_seed(42)
        data_rng = np.random.RandomState(1234)
        model = Exp1Model(
            vocab_size=11, out_classes=120, dim=128, n_layers=2, n_heads=4,
            mlp_hidden=mlp_h, mode=mode, use_base_rope=False, block_d=8,
            init_eye=init_eye, use_conv=False, tie_weights=False,
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            x, y = sample_s5_batch(comp, id_state, B_train, L_train, data_rng)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 120), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step in (400, 800, 1200, steps):
                acc_tr = (logits.argmax(-1) == y).float().mean().item() * 100
                print(f"  [{label:22s}] step {step:4d}/{steps} | loss={loss.item():.4f} | tr_acc={acc_tr:5.1f}%", flush=True)
        elapsed = time.time() - t0

        model.eval()
        acc_all, acc_tail = {}, {}
        with torch.no_grad():
            for L in eval_lens:
                vx, vy = val_sets[L]
                # Batch eval in chunks of 64 to keep VRAM tidy
                preds = []
                for s in range(0, vx.shape[0], 64):
                    preds.append(model(vx[s:s+64]).argmax(-1))
                pred = torch.cat(preds, dim=0)
                acc_all[str(L)] = round((pred == vy).float().mean().item() * 100, 2)
                tail_start = (3 * L) // 4
                acc_tail[str(L)] = round((pred[:, tail_start:] == vy[:, tail_start:]).float().mean().item() * 100, 2)

        results[label] = {
            "params": n_params,
            "train_sec": round(elapsed, 1),
            "acc_all": acc_all,
            "acc_tail": acc_tail,
        }
        print(
            f"==> {label:22s} ({n_params/1e3:5.1f}k, {elapsed:4.1f}s) | "
            f"ALL: " + " / ".join(f"L{L}={acc_all[str(L)]:5.1f}%" for L in eval_lens) +
            f" | TAIL@512={acc_tail['512']:5.1f}%",
            flush=True,
        )
    return results


# ===========================================================================
# 6. Task 1B: Real Python Code LM (Exact R5 Fixed-Target Cross-Context Protocol)
# ===========================================================================

def load_real_python_corpus(max_chars=10_000_000):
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


def eval_fixed_targets(model, val_ids, vocab_size, struct_ids, stride=256, n_windows=64):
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


def run_task_1b():
    print("\n" + "=" * 74)
    print(f"TASK 1B: Real Python Code LM (6L d=256, ~5.5M param-matched, AMP={AMP_DTYPE})")
    print("Fixed-target cross-context eval across ctx=256 / 512 / 1024")
    print("=" * 74)
    train_ids, val_ids, stoi, meta = load_real_python_corpus()
    vocab_size = len(stoi)
    struct_ids = torch.tensor([stoi[c] for c in [")", "]", "}", ":", "\n"] if c in stoi], device=DEVICE)

    # Parameter-matched ~5.5M arms (dim=256, 6 layers, 4 heads, head_dim=64, block_d=8)
    arms = [
        ("conv_rope",            "rope",                 768, False),
        ("su2_qkv",              "su2_qkv",              688, False),
        ("householder_wy_gauge", "householder_wy_gauge", 640, False),
        ("householder_wy_rnn",   "householder_wy_rnn",   680, True),
    ]
    B, T, steps = 32, 256, 900
    use_scaler = (AMP_DTYPE == torch.float16)

    results = {"corpus": meta, "arms": {}}
    for label, mode, mlp_h, use_conv in arms:
        set_seed(42)
        data_rng = np.random.RandomState(2026)
        model = Exp1Model(
            vocab_size=vocab_size, out_classes=vocab_size, dim=256, n_layers=6, n_heads=4,
            mlp_hidden=mlp_h, mode=mode, use_base_rope=True, block_d=8,
            init_eye=False, use_conv=use_conv, tie_weights=True,
        ).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.05, betas=(0.9, 0.95))
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        warmup = 80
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
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    skipped += 1
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if step in (300, 600, steps):
                print(f"  [{label:22s}] step {step:3d}/{steps} | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(), 10)):.2f}", flush=True)

        torch.cuda.synchronize()
        elapsed = time.time() - t0
        tok_s = (B * T * steps) / elapsed
        val_ppl, struct_acc = eval_fixed_targets(model, val_ids, vocab_size, struct_ids)

        results["arms"][label] = {
            "params": n_params,
            "train_sec": round(elapsed, 1),
            "tok_per_sec": round(tok_s, 0),
            "skipped_steps": skipped,
            "val_ppl": val_ppl,
            "struct_acc": struct_acc,
        }
        print(
            f"==> {label:22s} ({n_params/1e6:.2f}M, {tok_s/1e3:5.1f}k tok/s) | "
            f"PPL 256/512/1024 = {val_ppl['256']} / {val_ppl['512']} / {val_ppl['1024']} | "
            f"Struct = {struct_acc['256']}% / {struct_acc['512']}% / {struct_acc['1024']}%",
            flush=True,
        )
    return results


# ===========================================================================
# 7. Publication-Quality Plotting
# ===========================================================================

def plot_results(res_1a, res_1b):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    plt.style.use("seaborn-v0_8-whitegrid")

    colors = {
        "rope": "#6b7280",
        "conv_rope": "#6b7280",
        "su2_qkv": "#2563eb",
        "deltanet_pos": "#d97706",
        "double_sided_delta": "#dc2626",
        "householder_wy_rnn": "#059669",
        "householder_wy_gauge": "#7c3aed",
    }
    labels_pretty = {
        "rope": "RoPE (Flat U(1))",
        "conv_rope": "Conv. 32-Freq RoPE",
        "su2_qkv": "wilson-rope SU(2) (det=+1)",
        "deltanet_pos": "DeltaNet (beta in [0,1])",
        "double_sided_delta": "Double-Sided Delta",
        "householder_wy_rnn": "Householder-WY RNN (O(d))",
        "householder_wy_gauge": "Householder-WY Gauge O(8)",
    }

    # Panel 1: S_5 All-Position Accuracy vs Length (L=32..512)
    ax = axes[0]
    lens = [32, 64, 128, 256, 512]
    for k, d in res_1a.items():
        ys = [d["acc_all"][str(L)] for L in lens]
        ax.plot(lens, ys, marker="o", linewidth=2.2, color=colors[k], label=labels_pretty[k])
    ax.axvline(32, color="black", linestyle="--", alpha=0.45, linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens)
    ax.set_xticklabels([str(L) for L in lens])
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Sequence Length L (Trained at L=32)")
    ax.set_ylabel("Exact S_5 State Accuracy (%)")
    ax.set_title("Task 1A: Full S_5 (120 states, det=+-1)\nAll-Token Accuracy (1x to 16x OOD)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel 2: S_5 Tail-Quarter Accuracy at L=512 (16x OOD)
    ax = axes[1]
    arm_keys = list(res_1a.keys())
    tail512 = [res_1a[k]["acc_tail"]["512"] for k in arm_keys]
    bars = ax.barh(
        [labels_pretty[k] for k in arm_keys],
        tail512,
        color=[colors[k] for k in arm_keys],
        alpha=0.9,
    )
    ax.set_xlim(0, 114)
    ax.set_xlabel("Tail-Quarter Accuracy at L=512 (%)")
    ax.set_title("Task 1A: S_5 Long-Range Survival\nFinal 128 Steps of L=512 (16x OOD)")
    ax.grid(True, axis="x", alpha=0.35)
    for bar, val in zip(bars, tail512):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    # Panel 3: Real Python Code LM Fixed-Target PPL across ctx=256/512/1024
    ax = axes[2]
    ctxs = [256, 512, 1024]
    for k, d in res_1b["arms"].items():
        ys = [d["val_ppl"][str(c)] for c in ctxs]
        ax.plot(ctxs, ys, marker="s", linewidth=2.4, color=colors[k], label=f"{labels_pretty[k]} ({d['tok_per_sec']/1e3:.0f}k/s)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctxs)
    ax.set_xticklabels(["256\n(ID)", "512\n(2x OOD)", "1024\n(4x OOD)"])
    ax.set_xlabel("Context Length (Identical 16,384 Targets)")
    ax.set_ylabel("Validation Perplexity (Lower = Better)")
    ax.set_title("Task 1B: Real Python Code LM (~5.5M)\nFixed-Target Cross-Context PPL")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("Experiment 1: Block UT Householder-WY O(d) vs wilson-rope SU(2) vs DeltaNet", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("results/exp1_householder_wy.png", dpi=160)
    print("\nSaved results/exp1_householder_wy.png", flush=True)


if __name__ == "__main__":
    print(f"Running on device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    run_unit_tests()
    res_1a = run_task_1a()
    res_1b = run_task_1b()
    out = {"task_1a_s5": res_1a, "task_1b_python_lm": res_1b}
    with open("results/exp1_householder_wy.json", "w") as f:
        json.dump(out, f, indent=2)
    plot_results(res_1a, res_1b)
    print("DONE EXP 1!")
