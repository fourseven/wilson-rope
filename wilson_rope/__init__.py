"""wilson-rope: Non-Abelian SU(2) Gauge-Covariant Positional Encoding (Wilson Lines)."""

from .triton_kernels import (
    HAS_TRITON,
    fused_wilson_qkv,
    fused_wilson_out,
    quat_conj,
    quat_mul,
    su2_exp,
    wilson_apply_qkv_pytorch,
    wilson_apply_out_pytorch,
    wilson_scan_pytorch,
)
from .attention import WilsonGaugeAttention

__all__ = [
    "HAS_TRITON",
    "WilsonGaugeAttention",
    "fused_wilson_qkv",
    "fused_wilson_out",
    "quat_conj",
    "quat_mul",
    "su2_exp",
    "wilson_apply_qkv_pytorch",
    "wilson_apply_out_pytorch",
    "wilson_scan_pytorch",
]
