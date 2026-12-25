"""
Fused Triton & PyTorch kernels for Non-Abelian SU(2) Wilson-Line Parallel Transport.

Given local Lie algebra generators omega_t in su(2) (R^3):
  1. g_t = su2_exp(omega_t) in SU(2)  (unit quaternion)
  2. W_t = normalize(g_t (x) W_{t-1}) (causal path-ordered Wilson line)
  3. Q_rot = W_t^dag (x) Q_t, K_rot = W_t^dag (x) K_t, V_rot = W_t^dag (x) V_t
  4. Out   = W_t (x) SDPA(Q_rot, K_rot, V_rot)_t

Automatically dispatches to fused Triton GPU kernels on CUDA when Triton is installed,
and falls back cleanly to exact PyTorch Hillis-Steele scan on CPU / non-Triton devices.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# Pure PyTorch Reference Primitives (CPU & CUDA fallback)
# ---------------------------------------------------------------------------

def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions [..., 4] = (w, x, y, z)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (inverse for unit quaternions) [..., 4]."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def su2_exp(omega: torch.Tensor) -> torch.Tensor:
    """Exponential map su(2) -> SU(2): omega [..., 3] -> unit quaternion [..., 4].
    Uses half-angle phi = ||omega|| / 2 so omega = (-2*theta, 0, 0) gives W_t^dag = R(+(t+1)*theta).
    Preserves FP64 precision when given float64 inputs, promotes low-precision/integer inputs
    to FP32 for safe norm/trig arithmetic, and returns a floating-point unit quaternion.
    """
    compute_dtype = torch.float64 if omega.dtype == torch.float64 else torch.float32
    out_dtype = omega.dtype if omega.is_floating_point() else torch.float32
    om = omega.to(compute_dtype)
    theta_sq = (om * om).sum(dim=-1, keepdim=True)
    # Safe sqrt: clamp theta_sq away from 0 in the trig branch so unused branch never yields NaN grad
    small = theta_sq <= 1e-8
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_theta_sq)
    half = 0.5 * theta
    scale = torch.where(small, 0.5 - theta_sq / 48.0, torch.sin(half) / theta)
    w = torch.where(small, 1.0 - theta_sq / 8.0, torch.cos(half))
    g = torch.cat([w, om * scale], dim=-1)
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12 if compute_dtype == torch.float64 else 1e-8)
    return g.to(out_dtype)


def wilson_scan_pytorch(g: torch.Tensor) -> torch.Tensor:
    """Causal Hillis-Steele parallel prefix product in FP32: W_t = g_t (x) ... (x) g_0.
    g: [B, H, T, K, 4] -> W: [B, H, T, K, 4]
    """
    w = g.float()
    w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    T = w.shape[2]
    stride = 1
    while stride < T:
        prod = quat_mul(w[:, :, stride:], w[:, :, :-stride])
        prod = prod / prod.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        w = torch.cat([w[:, :, :stride], prod], dim=2)
        stride *= 2
    return w.to(g.dtype)


def wilson_apply_qkv_pytorch(
    omega: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = su2_exp(omega.float())
    w = wilson_scan_pytorch(g)
    w_dag = quat_conj(w)
    qr = quat_mul(w_dag, q.float()).to(q.dtype)
    kr = quat_mul(w_dag, k.float()).to(k.dtype)
    vr = quat_mul(w_dag, v.float()).to(v.dtype)
    return qr, kr, vr, w.to(q.dtype)


def wilson_apply_out_pytorch(w: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    return quat_mul(w.float(), o.float()).to(o.dtype)


# ---------------------------------------------------------------------------
# Fused Triton GPU Kernels (Forward + Exact Quaternion-Adjoint Backward)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _fused_scan_qkv_fwd_kernel(
        OM_ptr, Q_ptr, K_ptr, V_ptr,
        G_ptr, W_ptr, QR_ptr, KR_ptr, VR_ptr,
        T, N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N

        rw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
        rx = tl.zeros([BLOCK_N], dtype=tl.float32)
        ry = tl.zeros([BLOCK_N], dtype=tl.float32)
        rz = tl.zeros([BLOCK_N], dtype=tl.float32)

        stride_t3 = N * 3
        stride_t4 = N * 4
        base_n3 = offs_n * 3
        base_n4 = offs_n * 4

        for t in range(0, T):
            off3 = t * stride_t3 + base_n3
            off4 = t * stride_t4 + base_n4

            ox = tl.load(OM_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
            oy = tl.load(OM_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
            oz = tl.load(OM_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

            th2 = ox * ox + oy * oy + oz * oz
            th = tl.sqrt(th2 + 1e-12)
            half = 0.5 * th
            sc = tl.where(th > 1e-4, tl.sin(half) / th, 0.5 - th2 * (1.0 / 48.0))
            gw = tl.cos(half)
            gx = ox * sc
            gy = oy * sc
            gz = oz * sc
            ginv = tl.rsqrt(gw * gw + gx * gx + gy * gy + gz * gz + 1e-16)
            gw *= ginv
            gx *= ginv
            gy *= ginv
            gz *= ginv

            tl.store(G_ptr + off4 + 0, gw, mask=mask)
            tl.store(G_ptr + off4 + 1, gx, mask=mask)
            tl.store(G_ptr + off4 + 2, gy, mask=mask)
            tl.store(G_ptr + off4 + 3, gz, mask=mask)

            nw = gw * rw - gx * rx - gy * ry - gz * rz
            nx = gw * rx + gx * rw + gy * rz - gz * ry
            ny = gw * ry - gx * rz + gy * rw + gz * rx
            nz = gw * rz + gx * ry - gy * rx + gz * rw
            winv = tl.rsqrt(nw * nw + nx * nx + ny * ny + nz * nz + 1e-16)
            rw = nw * winv
            rx = nx * winv
            ry = ny * winv
            rz = nz * winv

            tl.store(W_ptr + off4 + 0, rw, mask=mask)
            tl.store(W_ptr + off4 + 1, rx, mask=mask)
            tl.store(W_ptr + off4 + 2, ry, mask=mask)
            tl.store(W_ptr + off4 + 3, rz, mask=mask)

            qw = tl.load(Q_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            qx = tl.load(Q_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            qy = tl.load(Q_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            qz = tl.load(Q_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(QR_ptr + off4 + 0, rw * qw + rx * qx + ry * qy + rz * qz, mask=mask)
            tl.store(QR_ptr + off4 + 1, rw * qx - rx * qw - ry * qz + rz * qy, mask=mask)
            tl.store(QR_ptr + off4 + 2, rw * qy + rx * qz - ry * qw - rz * qx, mask=mask)
            tl.store(QR_ptr + off4 + 3, rw * qz - rx * qy + ry * qx - rz * qw, mask=mask)

            kw = tl.load(K_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            kx = tl.load(K_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            ky = tl.load(K_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            kz = tl.load(K_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(KR_ptr + off4 + 0, rw * kw + rx * kx + ry * ky + rz * kz, mask=mask)
            tl.store(KR_ptr + off4 + 1, rw * kx - rx * kw - ry * kz + rz * ky, mask=mask)
            tl.store(KR_ptr + off4 + 2, rw * ky + rx * kz - ry * kw - rz * kx, mask=mask)
            tl.store(KR_ptr + off4 + 3, rw * kz - rx * ky + ry * kx - rz * kw, mask=mask)

            vw = tl.load(V_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            vx = tl.load(V_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            vy = tl.load(V_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            vz = tl.load(V_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(VR_ptr + off4 + 0, rw * vw + rx * vx + ry * vy + rz * vz, mask=mask)
            tl.store(VR_ptr + off4 + 1, rw * vx - rx * vw - ry * vz + rz * vy, mask=mask)
            tl.store(VR_ptr + off4 + 2, rw * vy + rx * vz - ry * vw - rz * vx, mask=mask)
            tl.store(VR_ptr + off4 + 3, rw * vz - rx * vy + ry * vx - rz * vw, mask=mask)

    @triton.jit
    def _fused_scan_qkv_bwd_kernel(
        OM_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, W_ptr,
        dQR_ptr, dKR_ptr, dVR_ptr, dW_ext_ptr,
        dOM_ptr, dQ_ptr, dK_ptr, dV_ptr,
        T, N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N

        aw = tl.zeros([BLOCK_N], dtype=tl.float32)
        ax = tl.zeros([BLOCK_N], dtype=tl.float32)
        ay = tl.zeros([BLOCK_N], dtype=tl.float32)
        az = tl.zeros([BLOCK_N], dtype=tl.float32)

        stride_t3 = N * 3
        stride_t4 = N * 4
        base_n3 = offs_n * 3
        base_n4 = offs_n * 4

        for rev in range(0, T):
            t = T - 1 - rev
            off3 = t * stride_t3 + base_n3
            off4 = t * stride_t4 + base_n4

            ww = tl.load(W_ptr + off4 + 0, mask=mask, other=1.0).to(tl.float32)
            wx = tl.load(W_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            wy = tl.load(W_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            wz = tl.load(W_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)

            aw += tl.load(dW_ext_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            ax += tl.load(dW_ext_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            ay += tl.load(dW_ext_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            az += tl.load(dW_ext_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)

            # Q
            qw = tl.load(Q_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            qx = tl.load(Q_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            qy = tl.load(Q_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            qz = tl.load(Q_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            dqw = tl.load(dQR_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            dqx = tl.load(dQR_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            dqy = tl.load(dQR_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            dqz = tl.load(dQR_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(dQ_ptr + off4 + 0, ww * dqw - wx * dqx - wy * dqy - wz * dqz, mask=mask)
            tl.store(dQ_ptr + off4 + 1, ww * dqx + wx * dqw + wy * dqz - wz * dqy, mask=mask)
            tl.store(dQ_ptr + off4 + 2, ww * dqy - wx * dqz + wy * dqw + wz * dqx, mask=mask)
            tl.store(dQ_ptr + off4 + 3, ww * dqz + wx * dqy - wy * dqx + wz * dqw, mask=mask)
            aw += qw * dqw + qx * dqx + qy * dqy + qz * dqz
            ax += -qw * dqx + qx * dqw - qy * dqz + qz * dqy
            ay += -qw * dqy + qx * dqz + qy * dqw - qz * dqx
            az += -qw * dqz - qx * dqy + qy * dqx + qz * dqw

            # K
            kw = tl.load(K_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            kx = tl.load(K_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            ky = tl.load(K_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            kz = tl.load(K_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            dkw = tl.load(dKR_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            dkx = tl.load(dKR_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            dky = tl.load(dKR_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            dkz = tl.load(dKR_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(dK_ptr + off4 + 0, ww * dkw - wx * dkx - wy * dky - wz * dkz, mask=mask)
            tl.store(dK_ptr + off4 + 1, ww * dkx + wx * dkw + wy * dkz - wz * dky, mask=mask)
            tl.store(dK_ptr + off4 + 2, ww * dky - wx * dkz + wy * dkw + wz * dkx, mask=mask)
            tl.store(dK_ptr + off4 + 3, ww * dkz + wx * dky - wy * dkx + wz * dkw, mask=mask)
            aw += kw * dkw + kx * dkx + ky * dky + kz * dkz
            ax += -kw * dkx + kx * dkw - ky * dkz + kz * dky
            ay += -kw * dky + kx * dkz + ky * dkw - kz * dkx
            az += -kw * dkz - kx * dky + ky * dkx + kz * dkw

            # V
            vw = tl.load(V_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            vx = tl.load(V_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            vy = tl.load(V_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            vz = tl.load(V_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            dvw = tl.load(dVR_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
            dvx = tl.load(dVR_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            dvy = tl.load(dVR_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            dvz = tl.load(dVR_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            tl.store(dV_ptr + off4 + 0, ww * dvw - wx * dvx - wy * dvy - wz * dvz, mask=mask)
            tl.store(dV_ptr + off4 + 1, ww * dvx + wx * dvw + wy * dvz - wz * dvy, mask=mask)
            tl.store(dV_ptr + off4 + 2, ww * dvy - wx * dvz + wy * dvw + wz * dvx, mask=mask)
            tl.store(dV_ptr + off4 + 3, ww * dvz + wx * dvy - wy * dvx + wz * dvw, mask=mask)
            aw += vw * dvw + vx * dvx + vy * dvy + vz * dvz
            ax += -vw * dvx + vx * dvw - vy * dvz + vz * dvy
            ay += -vw * dvy + vx * dvz + vy * dvw - vz * dvx
            az += -vw * dvz - vx * dvy + vy * dvx + vz * dvw

            dot = aw * ww + ax * wx + ay * wy + az * wz
            uw = aw - dot * ww
            ux = ax - dot * wx
            uy = ay - dot * wy
            uz = az - dot * wz

            if t > 0:
                poff = (t - 1) * stride_t4 + base_n4
                pw = tl.load(W_ptr + poff + 0, mask=mask, other=1.0).to(tl.float32)
                px = tl.load(W_ptr + poff + 1, mask=mask, other=0.0).to(tl.float32)
                py = tl.load(W_ptr + poff + 2, mask=mask, other=0.0).to(tl.float32)
                pz = tl.load(W_ptr + poff + 3, mask=mask, other=0.0).to(tl.float32)
            else:
                pw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
                px = tl.zeros([BLOCK_N], dtype=tl.float32)
                py = tl.zeros([BLOCK_N], dtype=tl.float32)
                pz = tl.zeros([BLOCK_N], dtype=tl.float32)

            dgw = uw * pw + ux * px + uy * py + uz * pz
            dgx = -uw * px + ux * pw - uy * pz + uz * py
            dgy = -uw * py + ux * pz + uy * pw - uz * px
            dgz = -uw * pz - ux * py + uy * px + uz * pw

            ox = tl.load(OM_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
            oy = tl.load(OM_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
            oz = tl.load(OM_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
            th2 = ox * ox + oy * oy + oz * oz
            th = tl.sqrt(th2 + 1e-12)
            half = 0.5 * th
            s_half = tl.sin(half)
            c_half = tl.cos(half)
            sc = tl.where(th > 1e-4, s_half / th, 0.5 - th2 * (1.0 / 48.0))
            dsc_div_th = tl.where(
                th > 1e-2,
                (0.5 * th * c_half - s_half) / (th2 * th),
                (-1.0 / 24.0) + th2 * (1.0 / 960.0),
            )
            dg_dot_o = dgx * ox + dgy * oy + dgz * oz
            coeff_o = (-0.5 * sc) * dgw + dsc_div_th * dg_dot_o
            tl.store(dOM_ptr + off3 + 0, sc * dgx + coeff_o * ox, mask=mask)
            tl.store(dOM_ptr + off3 + 1, sc * dgy + coeff_o * oy, mask=mask)
            tl.store(dOM_ptr + off3 + 2, sc * dgz + coeff_o * oz, mask=mask)

            gw = tl.load(G_ptr + off4 + 0, mask=mask, other=1.0).to(tl.float32)
            gx = tl.load(G_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
            gy = tl.load(G_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
            gz = tl.load(G_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)
            aw = gw * uw + gx * ux + gy * uy + gz * uz
            ax = gw * ux - gx * uw - gy * uz + gz * uy
            ay = gw * uy + gx * uz - gy * uw - gz * ux
            az = gw * uz - gx * uy + gy * ux - gz * uw

    @triton.jit
    def _quat_mul_fwd_kernel(W_ptr, O_ptr, Y_ptr, M, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M
        base = offs * 4
        ww = tl.load(W_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        wx = tl.load(W_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        wy = tl.load(W_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        wz = tl.load(W_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        ow = tl.load(O_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        ox = tl.load(O_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        oy = tl.load(O_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        oz = tl.load(O_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y_ptr + base + 0, ww * ow - wx * ox - wy * oy - wz * oz, mask=mask)
        tl.store(Y_ptr + base + 1, ww * ox + wx * ow + wy * oz - wz * oy, mask=mask)
        tl.store(Y_ptr + base + 2, ww * oy - wx * oz + wy * ow + wz * ox, mask=mask)
        tl.store(Y_ptr + base + 3, ww * oz + wx * oy - wy * ox + wz * ow, mask=mask)

    @triton.jit
    def _quat_mul_bwd_kernel(W_ptr, O_ptr, dY_ptr, dW_ptr, dO_ptr, M, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M
        base = offs * 4
        ww = tl.load(W_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        wx = tl.load(W_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        wy = tl.load(W_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        wz = tl.load(W_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        ow = tl.load(O_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        ox = tl.load(O_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        oy = tl.load(O_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        oz = tl.load(O_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        yw = tl.load(dY_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        yx = tl.load(dY_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        yy = tl.load(dY_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        yz = tl.load(dY_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tl.store(dW_ptr + base + 0, yw * ow + yx * ox + yy * oy + yz * oz, mask=mask)
        tl.store(dW_ptr + base + 1, -yw * ox + yx * ow - yy * oz + yz * oy, mask=mask)
        tl.store(dW_ptr + base + 2, -yw * oy + yx * oz + yy * ow - yz * ox, mask=mask)
        tl.store(dW_ptr + base + 3, -yw * oz - yx * oy + yy * ox + yz * ow, mask=mask)
        tl.store(dO_ptr + base + 0, ww * yw + wx * yx + wy * yy + wz * yz, mask=mask)
        tl.store(dO_ptr + base + 1, ww * yx - wx * yw - wy * yz + wz * yy, mask=mask)
        tl.store(dO_ptr + base + 2, ww * yy + wx * yz - wy * yw - wz * yx, mask=mask)
        tl.store(dO_ptr + base + 3, ww * yz - wx * yy + wy * yx - wz * yw, mask=mask)

    class _FusedWilsonQKV(torch.autograd.Function):
        @staticmethod
        def forward(ctx, omega, q, k, v):
            B, H, T, K, _ = q.shape
            N = B * H * K
            dtype = q.dtype
            om_tn = omega.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 3)
            q_tn = q.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4)
            k_tn = k.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4)
            v_tn = v.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4)

            g_tn = torch.empty((T, N, 4), device=q.device, dtype=torch.float32)
            w_tn = torch.empty((T, N, 4), device=q.device, dtype=torch.float32)
            qr_tn = torch.empty_like(q_tn)
            kr_tn = torch.empty_like(k_tn)
            vr_tn = torch.empty_like(v_tn)

            BLOCK_N = 64
            _fused_scan_qkv_fwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                om_tn, q_tn, k_tn, v_tn, g_tn, w_tn, qr_tn, kr_tn, vr_tn,
                T, N, BLOCK_N=BLOCK_N,
            )
            ctx.save_for_backward(om_tn, q_tn, k_tn, v_tn, g_tn, w_tn)
            ctx.meta = (B, H, T, K, dtype, omega.dtype)

            return (
                qr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
                kr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
                vr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
                w_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4).to(dtype),
            )

        @staticmethod
        def backward(ctx, dqr, dkr, dvr, dw_ext):
            om_tn, q_tn, k_tn, v_tn, g_tn, w_tn = ctx.saved_tensors
            B, H, T, K, dtype, om_dtype = ctx.meta
            N = B * H * K

            dqr_tn = dqr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dqr is not None else torch.zeros_like(q_tn)
            dkr_tn = dkr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dkr is not None else torch.zeros_like(k_tn)
            dvr_tn = dvr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dvr is not None else torch.zeros_like(v_tn)
            dw_tn = dw_ext.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dw_ext is not None else torch.zeros_like(w_tn)

            dom_tn = torch.empty((T, N, 3), device=q_tn.device, dtype=om_dtype)
            dq_tn = torch.empty_like(q_tn)
            dk_tn = torch.empty_like(k_tn)
            dv_tn = torch.empty_like(v_tn)

            BLOCK_N = 64
            _fused_scan_qkv_bwd_kernel[(triton.cdiv(N, BLOCK_N),)](
                om_tn, q_tn, k_tn, v_tn, g_tn, w_tn,
                dqr_tn, dkr_tn, dvr_tn, dw_tn,
                dom_tn, dq_tn, dk_tn, dv_tn,
                T, N, BLOCK_N=BLOCK_N,
            )
            return (
                dom_tn.view(T, B, H, K, 3).permute(1, 2, 0, 3, 4),
                dq_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
                dk_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
                dv_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4),
            )

    class _FusedWilsonOut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, w, o):
            w_c = w.contiguous()
            o_c = o.contiguous()
            M = w_c.numel() // 4
            y = torch.empty_like(o_c)
            BLOCK = 256
            _quat_mul_fwd_kernel[(triton.cdiv(M, BLOCK),)](w_c, o_c, y, M, BLOCK=BLOCK)
            ctx.save_for_backward(w_c, o_c)
            return y

        @staticmethod
        def backward(ctx, dy):
            w_c, o_c = ctx.saved_tensors
            dy_c = dy.contiguous()
            M = w_c.numel() // 4
            dw = torch.empty_like(w_c)
            do = torch.empty_like(o_c)
            BLOCK = 256
            _quat_mul_bwd_kernel[(triton.cdiv(M, BLOCK),)](w_c, o_c, dy_c, dw, do, M, BLOCK=BLOCK)
            return dw, do


def fused_wilson_qkv(
    omega: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute causal SU(2) Wilson line W_t and apply W_t^dag to Q, K, V."""
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k, v shapes must match, got {q.shape}, {k.shape}, {v.shape}")
    if q.ndim != 5 or q.shape[-1] != 4:
        raise ValueError(f"Expected q, k, v shape [B, H, T, K, 4], got {q.shape}")
    if omega.shape != (*q.shape[:-1], 3):
        raise ValueError(f"Expected omega shape {(*q.shape[:-1], 3)}, got {omega.shape}")
    if not (omega.device == q.device == k.device == v.device):
        raise ValueError("omega, q, k, v must be on the same device")
    if HAS_TRITON and q.is_cuda:
        return _FusedWilsonQKV.apply(omega, q, k, v)
    return wilson_apply_qkv_pytorch(omega, q, k, v)


def fused_wilson_out(w: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
    """Apply W_t to SDPA output O_t."""
    if w.shape != o.shape or w.shape[-1] != 4:
        raise ValueError(f"Expected matching quaternion shapes [..., 4], got w={w.shape}, o={o.shape}")
    if w.device != o.device:
        raise ValueError(f"w and o must be on the same device, got {w.device} vs {o.device}")
    if HAS_TRITON and o.is_cuda:
        return _FusedWilsonOut.apply(w, o)
    return wilson_apply_out_pytorch(w, o)
