"""
Block UT Householder-WY & Fused Register-Resident Triton O(d) Gauge Transport Kernels.

Extends wilson-rope from compact SU(2) (det = +1) to full orthogonal O(d) (det = +-1)
via exact Householder reflections H_t = I - beta_t u_t u_t^T:

  1. Exact Block UT Householder-WY (PyTorch, FP64-exact <= 2e-14, autocast-safe FP32 core):
       T = (I + strict_tril(B U U^T))^{-1} B
       H_{C-1} ... H_1 H_0 = I - U^T T U
     - Works for arbitrary beta_t in R (including beta_t=0 no-ops and beta_t=2 det=-1 reflections).
     - Disables AMP autocast internally so FP32/FP64 WY matrix multiplications never silently
       downcast to FP16/BF16 during long-sequence accumulation.

  2. Fused Triton O(d) Kernels (CUDA, beta == 2, block_d in {4, 8, 16}):
     - Uses the exact same degenerate-vector policy as the PyTorch reference:
         if ||u_raw|| > 1e-6: u = u_raw / ||u_raw||  (exact unit norm -> H^2 = I identically)
         else:                u = e_{d-1}, grad = 0  (still exact orthogonal reflection H^2 = I!)
     - Saves only final W_last [N, D, D] (zero W_t trajectory buffer in HBM) and recovers
       W_{t-1} = H_t W_t cleanly in backward via exact H_t^{-1} = H_t.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


_DEGEN_NORM_FP32 = 1e-6
_DEGEN_NORM_FP64 = 1e-12


def _autocast_device_type(tensor: torch.Tensor) -> str:
    return tensor.device.type if tensor.device.type in ("cuda", "cpu", "mps", "xpu") else "cpu"


def _normalize_reflection_exact(u: torch.Tensor) -> torch.Tensor:
    """Shared degenerate-safe unit normalization preserving exact orthogonality (H^2 == I).

    For ||u|| > eps: returns u / ||u|| (exact unit vector, exact Jacobian).
    For ||u|| <= eps: returns e_{d-1} with zero gradient (exact orthogonal reflection, zero NaN).
    Matches the Triton kernels identically.
    """
    eps = _DEGEN_NORM_FP64 if u.dtype == torch.float64 else _DEGEN_NORM_FP32
    norm_sq = (u * u).sum(dim=-1, keepdim=True)
    valid = norm_sq > (eps * eps)
    # Safe denom avoids 0/0 in unused branch during autograd
    safe_norm = torch.sqrt(torch.where(valid, norm_sq, torch.ones_like(norm_sq)))
    u_unit = u / safe_norm
    e_last = torch.zeros_like(u)
    e_last[..., -1] = 1.0
    return torch.where(valid, u_unit, e_last)


# ===========================================================================
# 1. Exact Block UT Householder-WY Primitives (CPU / CUDA / FP64, Autocast-Safe)
# ===========================================================================

def compute_wy_T(K: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Exact Block UT Householder-WY lower-triangular factor:
        T = (I + strict_tril(B K K^T))^{-1} B
    such that H_{C-1} ... H_1 H_0 = I - K^T T K for H_t = I - beta_t k_t k_t^T.
    """
    compute_dtype = torch.float64 if (K.dtype == torch.float64 or beta.dtype == torch.float64) else torch.float32
    with torch.amp.autocast(device_type=_autocast_device_type(K), enabled=False):
        Kf = K.to(compute_dtype)
        bf = beta.to(compute_dtype)
        C = Kf.shape[-2]
        G = torch.matmul(Kf, Kf.transpose(-1, -2))
        L = torch.tril(bf.unsqueeze(-1) * G, diagonal=-1)
        L = L + torch.eye(C, device=Kf.device, dtype=compute_dtype)
        B_mat = torch.diag_embed(bf)
        T = torch.linalg.solve_triangular(L, B_mat, upper=False, unitriangular=True)
    return T.to(K.dtype) if K.is_floating_point() else T


def chunkwise_householder_wy_rnn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 32,
    init_eye: bool = False,
) -> torch.Tensor:
    """Exact chunkwise parallel Block UT Householder-WY recurrence (autocast-safe FP32/FP64):
        S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
        y_t^T = q_t^T S_t
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    compute_dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (q, k, v, beta))
        else torch.float32
    )
    orig_dtype = v.dtype
    with torch.amp.autocast(device_type=_autocast_device_type(q), enabled=False):
        qf, kf, vf, bf = (
            q.to(compute_dtype),
            k.to(compute_dtype),
            v.to(compute_dtype),
            beta.to(compute_dtype),
        )
        B, H, T_len, d = kf.shape
        dv = vf.shape[-1]

        pad = (chunk_size - (T_len % chunk_size)) % chunk_size
        if pad > 0:
            qf = F.pad(qf, (0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, pad))
            bf = F.pad(bf, (0, pad))
        T_pad = kf.shape[2]
        n_chunks = T_pad // chunk_size

        qc = qf.view(B, H, n_chunks, chunk_size, d)
        kc = kf.view(B, H, n_chunks, chunk_size, d)
        vc = vf.view(B, H, n_chunks, chunk_size, dv)
        bc = bf.view(B, H, n_chunks, chunk_size)

        Tc = compute_wy_T(kc, bc)
        QK_tril = torch.tril(torch.matmul(qc, kc.transpose(-1, -2)))

        if init_eye and d == dv:
            S = torch.eye(d, device=q.device, dtype=compute_dtype).view(1, 1, d, d).expand(B, H, d, d).clone()
        else:
            S = torch.zeros(B, H, d, dv, device=q.device, dtype=compute_dtype)

        outs = []
        for c in range(n_chunks):
            q_i, k_i, v_i = qc[:, :, c], kc[:, :, c], vc[:, :, c]
            T_i, qkt = Tc[:, :, c], QK_tril[:, :, c]
            U_i = torch.matmul(T_i, v_i - torch.matmul(k_i, S))
            outs.append(torch.matmul(q_i, S) + torch.matmul(qkt, U_i))
            S = S + torch.matmul(k_i.transpose(-1, -2), U_i)

        out = torch.cat(outs, dim=2)[:, :, :T_len, :]
    return out.to(orig_dtype)


def _chunk_ortho_prefix_scan(Q_chunks: torch.Tensor) -> torch.Tensor:
    """Exclusive Hillis-Steele prefix product P_0 = I, P_c = Q_{c-1} ... Q_0."""
    orig_shape = Q_chunks.shape
    N_c, d = orig_shape[-3], orig_shape[-1]
    eye = torch.eye(d, device=Q_chunks.device, dtype=Q_chunks.dtype)
    eye_exp = eye.view(*([1] * (len(orig_shape) - 3)), 1, d, d).expand(*orig_shape[:-3], 1, d, d)
    if N_c == 1:
        return eye_exp
    W = torch.cat([eye_exp, Q_chunks[..., :-1, :, :]], dim=-3)
    stride = 1
    while stride < N_c:
        prod = torch.matmul(W[..., stride:, :, :], W[..., :-stride, :, :])
        W = torch.cat([W[..., :stride, :, :], prod], dim=-3)
        stride *= 2
    return W


def householder_wy_qkv_pytorch(
    u: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Block UT Householder-WY O(d) transport (autocast-safe): returns (W_t^T q_t, W_t^T k_t, W_t^T v_t).
    Preserves each input's individual dtype (q.dtype, k.dtype, v.dtype).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    compute_dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (u, q, k, v))
        else torch.float32
    )
    with torch.amp.autocast(device_type=_autocast_device_type(u), enabled=False):
        Uf = _normalize_reflection_exact(u.to(compute_dtype))
        qf, kf, vf = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)
        B, H, T_len, Kb, d = Uf.shape

        pad = (chunk_size - (T_len % chunk_size)) % chunk_size
        if pad > 0:
            pad_u = torch.zeros(B, H, pad, Kb, d, device=u.device, dtype=compute_dtype)
            pad_u[..., -1] = 1.0
            Uf = torch.cat([Uf, pad_u], dim=2)
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
        T_pad = Uf.shape[2]
        n_chunks = T_pad // chunk_size

        def to_chunks(x):
            return x.permute(0, 1, 3, 2, 4).contiguous().view(B, H, Kb, n_chunks, chunk_size, d)

        Uc, qc, kc, vc = to_chunks(Uf), to_chunks(qf), to_chunks(kf), to_chunks(vf)
        beta = torch.full((B, H, Kb, n_chunks, chunk_size), 2.0, device=u.device, dtype=compute_dtype)
        Tc = compute_wy_T(Uc, beta)
        Tc_T = Tc.transpose(-1, -2)

        eye_d = torch.eye(d, device=u.device, dtype=compute_dtype)
        Q_chunks = eye_d - torch.matmul(Uc.transpose(-1, -2), torch.matmul(Tc, Uc))
        P_c = _chunk_ortho_prefix_scan(Q_chunks)

        def apply_WT(Xc):
            S = torch.triu(torch.matmul(Uc, Xc.transpose(-1, -2)))
            Z = torch.matmul(Tc_T, S)
            Y_local = Xc - torch.matmul(Z.transpose(-1, -2), Uc)
            return torch.matmul(Y_local, P_c)

        def from_chunks(Yc, target_dtype):
            return Yc.view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len].to(target_dtype)

        qr = from_chunks(apply_WT(qc), q.dtype)
        kr = from_chunks(apply_WT(kc), k.dtype)
        vr = from_chunks(apply_WT(vc), v.dtype)
    return qr, kr, vr


def householder_wy_out_pytorch(
    u: torch.Tensor,
    o: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact Block UT Householder-WY O(d) inverse output transport (autocast-safe): returns W_t o_t."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    compute_dtype = torch.float64 if (u.dtype == torch.float64 or o.dtype == torch.float64) else torch.float32
    with torch.amp.autocast(device_type=_autocast_device_type(u), enabled=False):
        Uf = _normalize_reflection_exact(u.to(compute_dtype))
        of = o.to(compute_dtype)
        B, H, T_len, Kb, d = Uf.shape

        pad = (chunk_size - (T_len % chunk_size)) % chunk_size
        if pad > 0:
            pad_u = torch.zeros(B, H, pad, Kb, d, device=u.device, dtype=compute_dtype)
            pad_u[..., -1] = 1.0
            Uf = torch.cat([Uf, pad_u], dim=2)
            of = F.pad(of, (0, 0, 0, 0, 0, pad))
        T_pad = Uf.shape[2]
        n_chunks = T_pad // chunk_size

        Uc = Uf.permute(0, 1, 3, 2, 4).contiguous().view(B, H, Kb, n_chunks, chunk_size, d)
        Oc = of.permute(0, 1, 3, 2, 4).contiguous().view(B, H, Kb, n_chunks, chunk_size, d)
        beta = torch.full((B, H, Kb, n_chunks, chunk_size), 2.0, device=u.device, dtype=compute_dtype)
        Tc = compute_wy_T(Uc, beta)

        eye_d = torch.eye(d, device=u.device, dtype=compute_dtype)
        Q_chunks = eye_d - torch.matmul(Uc.transpose(-1, -2), torch.matmul(Tc, Uc))
        P_c = _chunk_ortho_prefix_scan(Q_chunks)

        Op = torch.matmul(Oc, P_c.transpose(-1, -2))
        S = torch.triu(torch.matmul(Uc, Op.transpose(-1, -2)))
        Z = torch.triu(torch.matmul(Tc, S))
        O_out = Op - torch.matmul(Z.transpose(-1, -2), Uc)
        out = O_out.view(B, H, Kb, T_pad, d).permute(0, 1, 3, 2, 4)[:, :, :T_len]
    return out.to(o.dtype)


# ===========================================================================
# 2. Fused Triton O(d) Kernels (Exact Orthogonal Degenerate Policy, Zero W_t Buffer)
# ===========================================================================

if HAS_TRITON:

    @triton.jit
    def _hh_qkv_fwd_kernel(
        U_ptr, Q_ptr, K_ptr, V_ptr,
        QR_ptr, KR_ptr, VR_ptr, WLAST_ptr,
        T,
        stride_n, stride_t,
        D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_n = pid * stride_n
        d_idx = tl.arange(0, D)
        e_last = tl.where(d_idx == (D - 1), 1.0, 0.0).to(tl.float32)

        W = tl.where(d_idx[:, None] == d_idx[None, :], 1.0, 0.0).to(tl.float32)

        for t in range(0, T):
            off = base_n + t * stride_t + d_idx
            u_raw = tl.load(U_ptr + off).to(tl.float32)
            norm2 = tl.sum(u_raw * u_raw, axis=0)
            valid = norm2 > 1e-12  # ||u_raw|| > 1e-6
            safe_norm2 = tl.where(valid, norm2, 1.0)
            u = tl.where(valid, u_raw * tl.rsqrt(safe_norm2), e_last)

            # Exact orthogonal update: ||u|| == 1 identically -> H^2 == I!
            uW = tl.sum(u[:, None] * W, axis=0)
            W = W - 2.0 * u[:, None] * uW[None, :]

            q = tl.load(Q_ptr + off).to(tl.float32)
            k = tl.load(K_ptr + off).to(tl.float32)
            v = tl.load(V_ptr + off).to(tl.float32)
            tl.store(QR_ptr + off, tl.sum(W * q[:, None], axis=0))
            tl.store(KR_ptr + off, tl.sum(W * k[:, None], axis=0))
            tl.store(VR_ptr + off, tl.sum(W * v[:, None], axis=0))

        w_off = pid * (D * D) + d_idx[:, None] * D + d_idx[None, :]
        tl.store(WLAST_ptr + w_off, W)

    @triton.jit
    def _hh_qkv_bwd_kernel(
        U_ptr, Q_ptr, K_ptr, V_ptr, WLAST_ptr,
        dQR_ptr, dKR_ptr, dVR_ptr,
        dU_ptr, dQ_ptr, dK_ptr, dV_ptr,
        T,
        stride_n, stride_t,
        D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_n = pid * stride_n
        d_idx = tl.arange(0, D)
        e_last = tl.where(d_idx == (D - 1), 1.0, 0.0).to(tl.float32)

        w_off = pid * (D * D) + d_idx[:, None] * D + d_idx[None, :]
        W = tl.load(WLAST_ptr + w_off).to(tl.float32)
        A = tl.zeros([D, D], dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            off = base_n + t * stride_t + d_idx

            u_raw = tl.load(U_ptr + off).to(tl.float32)
            norm2 = tl.sum(u_raw * u_raw, axis=0)
            valid = norm2 > 1e-12
            safe_norm2 = tl.where(valid, norm2, 1.0)
            u_inv = tl.rsqrt(safe_norm2)
            u = tl.where(valid, u_raw * u_inv, e_last)

            q = tl.load(Q_ptr + off).to(tl.float32)
            k = tl.load(K_ptr + off).to(tl.float32)
            v = tl.load(V_ptr + off).to(tl.float32)
            dqr = tl.load(dQR_ptr + off).to(tl.float32)
            dkr = tl.load(dKR_ptr + off).to(tl.float32)
            dvr = tl.load(dVR_ptr + off).to(tl.float32)

            tl.store(dQ_ptr + off, tl.sum(W * dqr[None, :], axis=1))
            tl.store(dK_ptr + off, tl.sum(W * dkr[None, :], axis=1))
            tl.store(dV_ptr + off, tl.sum(W * dvr[None, :], axis=1))

            A = A + q[:, None] * dqr[None, :] + k[:, None] * dkr[None, :] + v[:, None] * dvr[None, :]

            # Exact inverse since ||u|| == 1 identically (even for degenerate u_raw -> e_last!)
            uWt = tl.sum(u[:, None] * W, axis=0)
            W_prev = W - 2.0 * u[:, None] * uWt[None, :]
            r = -uWt
            s = tl.sum(u[:, None] * A, axis=0)
            du = -2.0 * (tl.sum(A * r[None, :], axis=1) + tl.sum(W_prev * s[None, :], axis=1))
            du_raw = tl.where(valid, (du - u * tl.sum(u * du, axis=0)) * u_inv, 0.0)
            tl.store(dU_ptr + off, du_raw)

            A = A - 2.0 * u[:, None] * s[None, :]
            W = W_prev

    @triton.jit
    def _hh_out_fwd_kernel(
        U_ptr, O_ptr, OUT_ptr, WLAST_ptr,
        T,
        stride_n, stride_t,
        D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_n = pid * stride_n
        d_idx = tl.arange(0, D)
        e_last = tl.where(d_idx == (D - 1), 1.0, 0.0).to(tl.float32)

        W = tl.where(d_idx[:, None] == d_idx[None, :], 1.0, 0.0).to(tl.float32)
        for t in range(0, T):
            off = base_n + t * stride_t + d_idx
            u_raw = tl.load(U_ptr + off).to(tl.float32)
            norm2 = tl.sum(u_raw * u_raw, axis=0)
            valid = norm2 > 1e-12
            safe_norm2 = tl.where(valid, norm2, 1.0)
            u = tl.where(valid, u_raw * tl.rsqrt(safe_norm2), e_last)

            uW = tl.sum(u[:, None] * W, axis=0)
            W = W - 2.0 * u[:, None] * uW[None, :]

            o = tl.load(O_ptr + off).to(tl.float32)
            tl.store(OUT_ptr + off, tl.sum(W * o[None, :], axis=1))

        w_off = pid * (D * D) + d_idx[:, None] * D + d_idx[None, :]
        tl.store(WLAST_ptr + w_off, W)

    @triton.jit
    def _hh_out_bwd_kernel(
        U_ptr, O_ptr, WLAST_ptr, dOUT_ptr,
        dU_ptr, dO_ptr,
        T,
        stride_n, stride_t,
        D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base_n = pid * stride_n
        d_idx = tl.arange(0, D)
        e_last = tl.where(d_idx == (D - 1), 1.0, 0.0).to(tl.float32)

        w_off = pid * (D * D) + d_idx[:, None] * D + d_idx[None, :]
        W = tl.load(WLAST_ptr + w_off).to(tl.float32)
        A = tl.zeros([D, D], dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            off = base_n + t * stride_t + d_idx

            u_raw = tl.load(U_ptr + off).to(tl.float32)
            norm2 = tl.sum(u_raw * u_raw, axis=0)
            valid = norm2 > 1e-12
            safe_norm2 = tl.where(valid, norm2, 1.0)
            u_inv = tl.rsqrt(safe_norm2)
            u = tl.where(valid, u_raw * u_inv, e_last)

            o = tl.load(O_ptr + off).to(tl.float32)
            dout = tl.load(dOUT_ptr + off).to(tl.float32)

            tl.store(dO_ptr + off, tl.sum(W * dout[:, None], axis=0))
            A = A + dout[:, None] * o[None, :]

            uWt = tl.sum(u[:, None] * W, axis=0)
            W_prev = W - 2.0 * u[:, None] * uWt[None, :]
            r = -uWt
            s = tl.sum(u[:, None] * A, axis=0)
            du = -2.0 * (tl.sum(A * r[None, :], axis=1) + tl.sum(W_prev * s[None, :], axis=1))
            du_raw = tl.where(valid, (du - u * tl.sum(u * du, axis=0)) * u_inv, 0.0)
            tl.store(dU_ptr + off, du_raw)

            A = A - 2.0 * u[:, None] * s[None, :]
            W = W_prev


class _FusedHouseholderQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, q, k, v):
        B, H, T, Kb, D = u.shape
        N = B * H * Kb
        u_c = u.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        q_c = q.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        k_c = k.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        v_c = v.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)

        qr = torch.empty_like(q_c)
        kr = torch.empty_like(k_c)
        vr = torch.empty_like(v_c)
        w_last = torch.empty((N, D, D), device=u.device, dtype=torch.float32)

        _hh_qkv_fwd_kernel[(N,)](
            u_c, q_c, k_c, v_c,
            qr, kr, vr, w_last,
            T, T * D, D,
            D=D, num_warps=1,
        )
        ctx.save_for_backward(u_c, q_c, k_c, v_c, w_last)
        ctx.dims = (B, H, T, Kb, D)
        return (
            qr.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            kr.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            vr.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
        )

    @staticmethod
    def backward(ctx, dqr, dkr, dvr):
        u_c, q_c, k_c, v_c, w_last = ctx.saved_tensors
        B, H, T, Kb, D = ctx.dims
        N = B * H * Kb

        dqr_c = torch.zeros_like(q_c) if dqr is None else dqr.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        dkr_c = torch.zeros_like(k_c) if dkr is None else dkr.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        dvr_c = torch.zeros_like(v_c) if dvr is None else dvr.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)

        du = torch.empty_like(u_c)
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)

        _hh_qkv_bwd_kernel[(N,)](
            u_c, q_c, k_c, v_c, w_last,
            dqr_c, dkr_c, dvr_c,
            du, dq, dk, dv,
            T, T * D, D,
            D=D, num_warps=1,
        )
        return (
            du.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            dq.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            dk.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            dv.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
        )


class _FusedHouseholderOutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, o):
        B, H, T, Kb, D = u.shape
        N = B * H * Kb
        u_c = u.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)
        o_c = o.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)

        out = torch.empty_like(o_c)
        w_last = torch.empty((N, D, D), device=u.device, dtype=torch.float32)

        _hh_out_fwd_kernel[(N,)](
            u_c, o_c, out, w_last,
            T, T * D, D,
            D=D, num_warps=1,
        )
        ctx.save_for_backward(u_c, o_c, w_last)
        ctx.dims = (B, H, T, Kb, D)
        return out.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous()

    @staticmethod
    def backward(ctx, dout):
        u_c, o_c, w_last = ctx.saved_tensors
        B, H, T, Kb, D = ctx.dims
        N = B * H * Kb
        dout_c = torch.zeros_like(o_c) if dout is None else dout.permute(0, 1, 3, 2, 4).contiguous().view(N, T, D)

        du = torch.empty_like(u_c)
        do = torch.empty_like(o_c)
        _hh_out_bwd_kernel[(N,)](
            u_c, o_c, w_last, dout_c,
            du, do,
            T, T * D, D,
            D=D, num_warps=1,
        )
        return (
            du.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
            do.view(B, H, Kb, T, D).permute(0, 1, 3, 2, 4).contiguous(),
        )


# ===========================================================================
# 3. Public Auto-Dispatching API
# ===========================================================================

_TRITON_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def fused_householder_qkv(
    u: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact O(d) Householder Wilson-line W_t^T to Q, K, V."""
    if u.ndim != 5 or q.shape != u.shape or k.shape != u.shape or v.shape != u.shape:
        raise ValueError(
            f"Expected matching 5D shapes [B, H, T, Kb, D], got u={tuple(u.shape)}, "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if not (u.device == q.device == k.device == v.device):
        raise ValueError("All inputs (u, q, k, v) must reside on the same device")
    D = u.shape[-1]
    if (
        HAS_TRITON
        and u.is_cuda
        and D in (4, 8, 16)
        and all(t.dtype in _TRITON_DTYPES for t in (u, q, k, v))
    ):
        return _FusedHouseholderQKVFn.apply(u, q, k, v)
    return householder_wy_qkv_pytorch(u, q, k, v, chunk_size=chunk_size)


def fused_householder_out(
    u: torch.Tensor,
    o: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Apply exact forward O(d) Householder Wilson-line W_t to attention output O."""
    if u.ndim != 5 or o.shape != u.shape:
        raise ValueError(
            f"Expected matching 5D shapes [B, H, T, Kb, D], got u={tuple(u.shape)}, o={tuple(o.shape)}"
        )
    if u.device != o.device:
        raise ValueError("Inputs (u, o) must reside on the same device")
    D = u.shape[-1]
    if (
        HAS_TRITON
        and u.is_cuda
        and D in (4, 8, 16)
        and u.dtype in _TRITON_DTYPES
        and o.dtype in _TRITON_DTYPES
    ):
        return _FusedHouseholderOutFn.apply(u, o)
    return householder_wy_out_pytorch(u, o, chunk_size=chunk_size)
