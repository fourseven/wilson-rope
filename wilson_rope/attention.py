"""Drop-in Gauge-Covariant Wilson-Line Attention module (FlashAttention / SDPA compatible)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kernels import fused_wilson_out, fused_wilson_qkv


VALID_MODES = ("rope", "abelian_qkv", "su2_qk", "su2_qkv", "su2_hybrid")


class WilsonGaugeAttention(nn.Module):
    """Causal multi-head self-attention with Non-Abelian SU(2) Wilson-line parallel transport.

    Drop-in replacement for repeated-frequency RoPE attention:
      - Computes local su(2) generator omega_t = (base_sign * 2 * inv_freq, 0, 0) + alpha * pi * tanh(W_gauge x_t)
      - Scans unit quaternions W_t = g_t (x) ... (x) g_0 via fused Triton kernel (or PyTorch fallback)
      - Applies W_t^dag to Q, K, V, runs standard FlashAttention / SDPA, and rotates output by W_t
      - With base_sign=-1.0 (default), W_t^dag rotates by +t * inv_freq, reducing identically to
        repeated-frequency RoPE when alpha = 0 and V transport is disabled ('su2_qk').
        (Historical R1-R4 experiment scripts used base_sign=+1.0, i.e. opposite coordinate chirality.)

    Args:
        dim: Model hidden dimension (must be divisible by n_heads * 4).
        n_heads: Number of attention heads (must be >= 2 for 'su2_hybrid').
        mode: One of 'rope', 'abelian_qkv', 'su2_qk', 'su2_qkv', 'su2_hybrid'.
        init_alpha: Initial learned gate amplitude (0.02 recommended for LM/code; 0.5 for group tracking).
        rope_base: Base frequency for repeated-frequency RoPE drift.
        base_sign: Sign of base drift (-1.0 matches RoPE sign convention; +1.0 matches historical R1-R4 scripts).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        mode: str = "su2_qkv",
        init_alpha: float = 0.02,
        rope_base: float = 10000.0,
        base_sign: float = -1.0,
    ):
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if mode == "su2_hybrid" and n_heads < 2:
            raise ValueError(f"mode='su2_hybrid' requires n_heads >= 2, got {n_heads}")
        if base_sign not in (-1.0, 1.0):
            raise ValueError(f"base_sign must be -1.0 or +1.0, got {base_sign}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for SU(2) blocks")
        self.n_quats = self.head_dim // 4
        self.mode = mode
        self.base_sign = float(base_sign)

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.n_quats).float() / self.n_quats))
        self.register_buffer("inv_freq", inv_freq)

        if mode != "rope":
            self.n_gauge = n_heads // 2 if mode == "su2_hybrid" else n_heads
            self.gen_dim = 1 if mode == "abelian_qkv" else 3
            self.gauge_proj = nn.Linear(dim, self.n_gauge * self.n_quats * self.gen_dim, bias=True)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
            nn.init.zeros_(self.gauge_proj.bias)
            self.alpha = nn.Parameter(
                torch.full((1, self.n_gauge, 1, self.n_quats, 1), float(init_alpha), dtype=torch.float32)
            )

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        T = q.shape[2]
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        freqs = torch.einsum("t,k->tk", pos, self.inv_freq).repeat_interleave(2, dim=-1)
        cos, sin = freqs.cos()[None, None], freqs.sin()[None, None]

        def rot(z: torch.Tensor) -> torch.Tensor:
            zf = z.float()
            z1, z2 = zf[..., 0::2], zf[..., 1::2]
            return torch.stack([z1 * cos - z2 * sin, z1 * sin + z2 * cos], dim=-1).flatten(-2).to(z.dtype)

        return rot(q), rot(k)

    def _apply_gauge(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, Hg, T, _ = q.shape
        raw = self.gauge_proj(x).view(B, T, Hg, self.n_quats, self.gen_dim).permute(0, 2, 1, 3, 4).float()
        # base_sign=-1.0 gives W_m^dag = R(+m * inv_freq), matching repeated-frequency RoPE identically
        base = (self.base_sign * 2.0 * self.inv_freq).view(1, 1, 1, self.n_quats, 1)

        if self.mode == "abelian_qkv":
            wx = base + self.alpha.float() * math.pi * torch.tanh(raw)
            zeros = torch.zeros_like(wx)
            omega = torch.cat([wx, zeros, zeros], dim=-1)
        else:
            base_vec = torch.cat([base, torch.zeros_like(base), torch.zeros_like(base)], dim=-1)
            omega = base_vec + self.alpha.float() * math.pi * torch.tanh(raw)

        q4 = q.contiguous().view(B, Hg, T, self.n_quats, 4)
        k4 = k.contiguous().view(B, Hg, T, self.n_quats, 4)
        v4 = v.contiguous().view(B, Hg, T, self.n_quats, 4)
        qr, kr, vr, w = fused_wilson_qkv(omega, q4, k4, v4)

        if self.mode == "su2_qk":
            return F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), v, is_causal=True)

        out = F.scaled_dot_product_attention(qr.flatten(-2), kr.flatten(-2), vr.flatten(-2), is_causal=True)
        return fused_wilson_out(w, out.view(B, Hg, T, self.n_quats, 4)).flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.mode == "rope":
            q, k = self._apply_rope(q, k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.mode == "su2_hybrid":
            hr = self.n_heads - self.n_gauge
            qr, kr = self._apply_rope(q[:, :hr], k[:, :hr])
            out_r = F.scaled_dot_product_attention(qr, kr, v[:, :hr], is_causal=True)
            out_g = self._apply_gauge(x, q[:, hr:], k[:, hr:], v[:, hr:])
            out = torch.cat([out_r, out_g], dim=1)
        else:
            out = self._apply_gauge(x, q, k, v)

        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))
