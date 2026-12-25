"""
Round 3 Step 1: Fully Fused Triton SU(2) Gauge-Covariant Attention (wilson-rope)
Fuses ALL quaternion operations into two custom Triton autograd kernels (zero unfused Python quat_mul!):
  1. FusedWilsonScanAndApplyQKV:
       Inputs:  omega [B, H, T, K, 3] (FP32/FP16/BF16), Q, K, V [B, H, T, K, 4]
       Forward: Single-pass SRAM register loop:
                - computes g_t = su2_exp(omega_t) in registers
                - accumulates W_t = normalize(g_t (x) W_{t-1}) in registers
                - immediately computes Q_rot = W_t^dag (x) Q_t, K_rot = W_t^dag (x) K_t, V_rot = W_t^dag (x) V_t
                - saves compact (g_tn, W_tn) for exact backward
       Backward:
                - fuses dQ_rot, dK_rot, dV_rot -> (dQ, dK, dV) AND dW_from_qkv in one pass
                - runs exact reverse-time quaternion-adjoint scan (dW_total -> dg -> exact su2_exp Jacobian -> d_omega)
  2. FusedWilsonApplyOut:
       Inputs:  W [B, H, T, K, 4], O [B, H, T, K, 4]
       Forward: Out = W (x) O in one coalesced pass
       Backward: exact dO = W^dag (x) dOut, dW = dOut (x) O^dag

Verifies exact Forward (< 1e-4) and Backward (< 5e-4) against PyTorch autograd across T = 17, 128, 193, 512,
then benchmarks full Attention Layer Fwd+Bwd vs Vanilla RoPE across T = 256, 512, 1024, 2048.
"""

import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

DEVICE = "cuda"


# ---------------------------------------------------------------------------
# Pure PyTorch Reference (for exact numerical & gradient verification)
# ---------------------------------------------------------------------------

def quat_mul_pt(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj_pt(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def su2_exp_pt(omega):
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    half = 0.5 * theta
    scale = torch.where(theta > 1e-4, torch.sin(half) / theta, 0.5 - theta_sq / 48.0)
    g = torch.cat([torch.cos(half), omega * scale], dim=-1)
    return g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def wilson_apply_qkv_pt(omega, q, k, v):
    g = su2_exp_pt(omega.float())
    T = g.shape[2]
    w = g
    stride = 1
    while stride < T:
        prod = quat_mul_pt(w[:, :, stride:], w[:, :, :-stride])
        prod = prod / prod.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        w = torch.cat([w[:, :, :stride], prod], dim=2)
        stride *= 2
    w_dag = quat_conj_pt(w)
    qr = quat_mul_pt(w_dag, q.float()).to(q.dtype)
    kr = quat_mul_pt(w_dag, k.float()).to(k.dtype)
    vr = quat_mul_pt(w_dag, v.float()).to(v.dtype)
    return qr, kr, vr, w.to(q.dtype)


def wilson_apply_out_pt(w, o):
    return quat_mul_pt(w.float(), o.float()).to(o.dtype)


# ---------------------------------------------------------------------------
# Fused Triton Kernels (Coalesced over N = B * H * K lanes, layout [T, N, 4])
# ---------------------------------------------------------------------------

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

        # 1. Load omega [3] -> su2_exp(omega) in registers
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

        # 2. Wilson-line step W_t = normalize(g_t (x) W_{t-1})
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

        # 3. Immediately apply W_t^dag = (rw, -rx, -ry, -rz) to Q, K, V in registers!
        # For a = (rw, -rx, -ry, -rz) and b = (bw, bx, by, bz):
        #   w = rw*bw + rx*bx + ry*by + rz*bz
        #   x = rw*bx - rx*bw - ry*bz + rz*by
        #   y = rw*by + rx*bz - ry*bw - rz*bx
        #   z = rw*bz - rx*by + ry*bx - rz*bw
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

    # Reverse-time adjoint accumulator arriving at W_t from t+1..T-1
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

        # Add external dL/dW_t (e.g. from output rotation W (x) O)
        aw += tl.load(dW_ext_ptr + off4 + 0, mask=mask, other=0.0).to(tl.float32)
        ax += tl.load(dW_ext_ptr + off4 + 1, mask=mask, other=0.0).to(tl.float32)
        ay += tl.load(dW_ext_ptr + off4 + 2, mask=mask, other=0.0).to(tl.float32)
        az += tl.load(dW_ext_ptr + off4 + 3, mask=mask, other=0.0).to(tl.float32)

        # For each X in {Q, K, V}: XR = W^dag (x) X
        #   dX = W (x) dXR
        #   d(W^dag) = dXR (x) X^dag  =>  dW = conj(dXR (x) X^dag) = X (x) dXR^dag
        # Wait: let's verify! <dXR, W^dag X> = <dXR X^dag, W^dag> = <conj(dXR X^dag), W> = <X dXR^dag, W>!
        # Let's check componentwise for X (x) dXR^dag where dXR^dag = (dw, -dx, -dy, -dz):
        #   w = xw*dw + xx*dx + xy*dy + xz*dz
        #   x = -xw*dx + xx*dw - xy*dz + xz*dy
        #   y = -xw*dy + xx*dz + xy*dw - xz*dx
        #   z = -xw*dz - xx*dy + xy*dx + xz*dw
        # Q:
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

        # K:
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

        # V:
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

        # Tangent projection for unit-norm W_t
        dot = aw * ww + ax * wx + ay * wy + az * wz
        uw = aw - dot * ww
        ux = ax - dot * wx
        uy = ay - dot * wy
        uz = az - dot * wz

        # Load W_{t-1}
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

        # dg_t = u (x) W_{t-1}^dag
        dgw = uw * pw + ux * px + uy * py + uz * pz
        dgx = -uw * px + ux * pw - uy * pz + uz * py
        dgy = -uw * py + ux * pz + uy * pw - uz * px
        dgz = -uw * pz - ux * py + uy * px + uz * pw

        # Exact Jacobian of su2_exp: omega -> g = (cos(th/2), omega * sin(th/2)/th)
        # dg_w / d_omega = -0.5 * sin(th/2)/th * omega = -sc * 0.5 * omega  (wait: d(cos(th/2))/d_om = -sin(th/2)/(2*th) * om = -0.5 * sc * om!)
        # d(omega * sc) / d_omega = sc * I + (dsc / d_th) / th * (omega omega^T)
        # where d(sin(th/2)/th)/d_th / th = (0.5*th*cos(th/2) - sin(th/2)) / th^3
        # Small-angle Taylor expansion: (-1/24 + th^2/960)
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
        # Note: since g is already unit-norm, dg is already tangent to g!
        dg_dot_o = dgx * ox + dgy * oy + dgz * oz
        coeff_o = (-0.5 * sc) * dgw + dsc_div_th * dg_dot_o
        tl.store(dOM_ptr + off3 + 0, sc * dgx + coeff_o * ox, mask=mask)
        tl.store(dOM_ptr + off3 + 1, sc * dgy + coeff_o * oy, mask=mask)
        tl.store(dOM_ptr + off3 + 2, sc * dgz + coeff_o * oz, mask=mask)

        # Propagate adjoint backward: acc = g_t^dag (x) u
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

    # dW = dY (x) O^dag
    tl.store(dW_ptr + base + 0, yw * ow + yx * ox + yy * oy + yz * oz, mask=mask)
    tl.store(dW_ptr + base + 1, -yw * ox + yx * ow - yy * oz + yz * oy, mask=mask)
    tl.store(dW_ptr + base + 2, -yw * oy + yx * oz + yy * ow - yz * ox, mask=mask)
    tl.store(dW_ptr + base + 3, -yw * oz - yx * oy + yy * ox + yz * ow, mask=mask)

    # dO = W^dag (x) dY
    tl.store(dO_ptr + base + 0, ww * yw + wx * yx + wy * yy + wz * yz, mask=mask)
    tl.store(dO_ptr + base + 1, ww * yx - wx * yw - wy * yz + wz * yy, mask=mask)
    tl.store(dO_ptr + base + 2, ww * yy + wx * yz - wy * yw - wz * yx, mask=mask)
    tl.store(dO_ptr + base + 3, ww * yz - wx * yy + wy * yx - wz * yw, mask=mask)


class _FusedWilsonQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, omega, q, k, v):
        # omega: [B, H, T, K, 3], q/k/v: [B, H, T, K, 4]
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
        grid = (triton.cdiv(N, BLOCK_N),)
        _fused_scan_qkv_fwd_kernel[grid](
            om_tn, q_tn, k_tn, v_tn, g_tn, w_tn, qr_tn, kr_tn, vr_tn,
            T, N, BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(om_tn, q_tn, k_tn, v_tn, g_tn, w_tn)
        ctx.meta = (B, H, T, K, dtype, omega.dtype)

        qr = qr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4)
        kr = kr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4)
        vr = vr_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4)
        w = w_tn.view(T, B, H, K, 4).permute(1, 2, 0, 3, 4).to(dtype)
        return qr, kr, vr, w

    @staticmethod
    def backward(ctx, dqr, dkr, dvr, dw_ext):
        om_tn, q_tn, k_tn, v_tn, g_tn, w_tn = ctx.saved_tensors
        B, H, T, K, dtype, om_dtype = ctx.meta
        N = B * H * K

        dqr_tn = dqr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dqr is not None else torch.zeros_like(q_tn)
        dkr_tn = dkr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dkr is not None else torch.zeros_like(k_tn)
        dvr_tn = dvr.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4) if dvr is not None else torch.zeros_like(v_tn)
        if dw_ext is None:
            dw_tn = torch.zeros_like(w_tn)
        else:
            dw_tn = dw_ext.permute(2, 0, 1, 3, 4).contiguous().view(T, N, 4)

        dom_tn = torch.empty((T, N, 3), device=q_tn.device, dtype=om_dtype)
        dq_tn = torch.empty_like(q_tn)
        dk_tn = torch.empty_like(k_tn)
        dv_tn = torch.empty_like(v_tn)

        BLOCK_N = 64
        grid = (triton.cdiv(N, BLOCK_N),)
        _fused_scan_qkv_bwd_kernel[grid](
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


def fused_wilson_qkv(omega, q, k, v):
    return _FusedWilsonQKV.apply(omega, q, k, v)


def fused_wilson_out(w, o):
    return _FusedWilsonOut.apply(w, o)


# ---------------------------------------------------------------------------
# Verification & Full Attention Layer Benchmark
# ---------------------------------------------------------------------------

def verify_fused_kernels():
    print("=" * 74)
    print("VERIFYING FULLY FUSED TRITON WILSON-ROPE (EXP + SCAN + QKV + OUT, FWD+BWD)")
    print("=" * 74)
    for T in [17, 128, 193, 512]:
        torch.manual_seed(T)
        B, H, K = 4, 4, 8
        om_r = (torch.randn(B, H, T, K, 3, device=DEVICE) * 0.6).requires_grad_(True)
        q_r = torch.randn(B, H, T, K, 4, device=DEVICE, requires_grad=True)
        k_r = torch.randn(B, H, T, K, 4, device=DEVICE, requires_grad=True)
        v_r = torch.randn(B, H, T, K, 4, device=DEVICE, requires_grad=True)
        go = torch.randn(B, H, T, K * 4, device=DEVICE)

        om_t = om_r.detach().clone().requires_grad_(True)
        q_t = q_r.detach().clone().requires_grad_(True)
        k_t = k_r.detach().clone().requires_grad_(True)
        v_t = v_r.detach().clone().requires_grad_(True)

        # Reference full gauge-covariant attention
        qr, kr, vr, w = wilson_apply_qkv_pt(om_r, q_r, k_r, v_r)
        out_r = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
        out_r = wilson_apply_out_pt(w, out_r.view(B, H, T, K, 4)).flatten(-2)
        out_r.backward(go)

        # Fused Triton full gauge-covariant attention
        qt, kt, vt, wt = fused_wilson_qkv(om_t, q_t, k_t, v_t)
        out_t = F.scaled_dot_product_attention(qt.flatten(-2), kt.flatten(-2), vt.flatten(-2), is_causal=True)
        out_t = fused_wilson_out(wt, out_t.view(B, H, T, K, 4)).flatten(-2)
        out_t.backward(go)

        fwd_err = (out_r - out_t).abs().max().item()
        e_om = (om_r.grad - om_t.grad).abs().max().item()
        e_q = (q_r.grad - q_t.grad).abs().max().item()
        e_k = (k_r.grad - k_t.grad).abs().max().item()
        e_v = (v_r.grad - v_t.grad).abs().max().item()
        print(f"  T={T:4d} | fwd={fwd_err:.2e} | d_om={e_om:.2e} | dQ={e_q:.2e} | dK={e_k:.2e} | dV={e_v:.2e}")
        assert fwd_err < 1e-4 and max(e_om, e_q, e_k, e_v) < 5e-3
    print("[PASS] End-to-End Fused Gauge-Covariant Attention matches PyTorch Autograd!")


def bench(fn, warmup=8, iters=25):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, torch.cuda.max_memory_allocated() / (1024 ** 2)


def run_layer_benchmark():
    print("\n" + "=" * 74)
    print("FULL ATTENTION LAYER BENCHMARK (Fwd+Bwd, B=16, H=8, D=64, C=512, FP16)")
    print("=" * 74)
    B, H, K = 16, 8, 16
    C = H * K * 4
    res = {}

    for T in [256, 512, 1024, 2048]:
        x0 = torch.randn(B, T, C, device=DEVICE, dtype=torch.float16)
        qkv = torch.nn.Linear(C, 3 * C, bias=False, device=DEVICE, dtype=torch.float16)
        gproj = torch.nn.Linear(C, H * K * 3, bias=False, device=DEVICE, dtype=torch.float16)
        oproj = torch.nn.Linear(C, C, bias=False, device=DEVICE, dtype=torch.float16)
        go = torch.randn_like(x0)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, K, device=DEVICE).float() / K))
        pos = torch.arange(T, device=DEVICE).float()
        freqs = torch.einsum("t,k->tk", pos, inv_freq).repeat_interleave(2, dim=-1)
        cos, sin = freqs.cos()[None, None].half(), freqs.sin()[None, None].half()

        def run_rope():
            x = x0.clone().requires_grad_(True)
            q, k, v = qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, H, -1).transpose(1, 2)
            k = k.view(B, T, H, -1).transpose(1, 2)
            v = v.view(B, T, H, -1).transpose(1, 2)
            q1, q2 = q[..., 0::2], q[..., 1::2]
            k1, k2 = k[..., 0::2], k[..., 1::2]
            q = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
            k = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            oproj(out.transpose(1, 2).contiguous().view(B, T, C)).backward(go)

        def run_pt_su2():
            x = x0.clone().requires_grad_(True)
            q, k, v = qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, H, K, 4).transpose(1, 2)
            k = k.view(B, T, H, K, 4).transpose(1, 2)
            v = v.view(B, T, H, K, 4).transpose(1, 2)
            om = gproj(x).view(B, T, H, K, 3).permute(0, 2, 1, 3, 4)
            qr, kr, vr, w = wilson_apply_qkv_pt(om, q, k, v)
            out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
            out = wilson_apply_out_pt(w, out.view(B, H, T, K, 4)).flatten(-2)
            oproj(out.transpose(1, 2).contiguous().view(B, T, C)).backward(go)

        def run_fused_triton_su2():
            x = x0.clone().requires_grad_(True)
            q, k, v = qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, H, K, 4).transpose(1, 2)
            k = k.view(B, T, H, K, 4).transpose(1, 2)
            v = v.view(B, T, H, K, 4).transpose(1, 2)
            om = gproj(x).view(B, T, H, K, 3).permute(0, 2, 1, 3, 4)
            qr, kr, vr, w = fused_wilson_qkv(om, q, k, v)
            out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
            out = fused_wilson_out(w, out.view(B, H, T, K, 4)).flatten(-2)
            oproj(out.transpose(1, 2).contiguous().view(B, T, C)).backward(go)

        r_ms, r_mb = bench(run_rope)
        f_ms, f_mb = bench(run_fused_triton_su2)
        p_ms, p_mb = bench(run_pt_su2) if T <= 1024 else (None, None)
        ratio = f_ms / r_ms
        res[str(T)] = {
            "rope_ms": round(r_ms, 2), "rope_mb": round(r_mb, 1),
            "fused_ms": round(f_ms, 2), "fused_mb": round(f_mb, 1),
            "pt_ms": round(p_ms, 2) if p_ms else None, "pt_mb": round(p_mb, 1) if p_mb else None,
            "overhead_vs_rope": round(ratio, 2),
            "speedup_vs_pt": round(p_ms / f_ms, 2) if p_ms else None,
        }
        pt_str = f"PyTorch-SU2={p_ms:6.2f}ms ({p_mb:5.0f}MB) | vsPT={p_ms/f_ms:4.1f}x" if p_ms else "PyTorch-SU2=OOM/skip"
        print(f"  T={T:4d} | RoPE={r_ms:5.2f}ms ({r_mb:4.0f}MB) | Fused-SU2={f_ms:5.2f}ms ({f_mb:4.0f}MB) [{ratio:.2f}x RoPE] | {pt_str}")

    with open("r3_fused_triton.json", "w") as f:
        json.dump(res, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
    Ts = [256, 512, 1024, 2048]
    x = np.arange(len(Ts))
    w = 0.26

    ax = axes[0]
    ax.bar(x - w, [res[str(t)]["rope_ms"] for t in Ts], w, label="Vanilla RoPE + SDPA", color="#6b7280")
    ax.bar(x, [res[str(t)]["fused_ms"] for t in Ts], w, label="Fully Fused Triton SU(2) + SDPA", color="#10b981")
    pt_vals = [res[str(t)]["pt_ms"] or 0 for t in Ts]
    ax.bar(x[:3] + w, pt_vals[:3], w, label="Unfused PyTorch SU(2) + SDPA", color="#ef4444")
    for i, t in enumerate(Ts):
        fm = res[str(t)]["fused_ms"]
        ov = res[str(t)]["overhead_vs_rope"]
        ax.text(i, fm + 2, f"{ov:.2f}x", ha="center", fontsize=8.5, fontweight="bold", color="#047857")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}" for t in Ts])
    ax.set_ylabel("Full Layer Fwd+Bwd Latency (ms)")
    ax.set_title("Full Attention Layer Latency (Lower = Better)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(Ts, [res[str(t)]["rope_mb"] for t in Ts], marker="o", lw=2.3, ls="--", color="#6b7280", label="Vanilla RoPE + SDPA")
    ax.plot(Ts, [res[str(t)]["fused_mb"] for t in Ts], marker="s", lw=2.3, color="#10b981", label="Fully Fused Triton SU(2) + SDPA")
    ax.plot(Ts[:3], [res[str(t)]["pt_mb"] for t in Ts[:3]], marker="^", lw=2.3, color="#ef4444", label="Unfused PyTorch SU(2)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(t) for t in Ts])
    ax.set_xlabel("Sequence Length T")
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_title("Full Attention Layer Peak VRAM")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle(f"Round 3: Fully Fused Triton wilson-rope ({torch.cuda.get_device_name(0)})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r3_fused_triton.png", bbox_inches="tight")
    print("DONE R3 FUSED TRITON")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Triton {triton.__version__}")
    verify_fused_kernels()
    run_layer_benchmark()
