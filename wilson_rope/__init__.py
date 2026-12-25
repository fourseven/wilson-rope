"""wilson-rope: Non-Abelian SU(2) & O(d) Householder-WY Gauge-Covariant Positional Encoding."""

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
from .householder_wy import (
    chunkwise_householder_wy_rnn,
    compute_wy_T,
    fused_householder_out,
    fused_householder_qkv,
    householder_wy_out_pytorch,
    householder_wy_qkv_pytorch,
)
from .attention import (
    HouseholderWYGaugeAttention,
    HouseholderWYRecurrentMixer,
    WilsonGaugeAttention,
)

__all__ = [
    "HAS_TRITON",
    "WilsonGaugeAttention",
    "HouseholderWYGaugeAttention",
    "HouseholderWYRecurrentMixer",
    "fused_wilson_qkv",
    "fused_wilson_out",
    "quat_conj",
    "quat_mul",
    "su2_exp",
    "wilson_apply_qkv_pytorch",
    "wilson_apply_out_pytorch",
    "wilson_scan_pytorch",
    "compute_wy_T",
    "chunkwise_householder_wy_rnn",
    "fused_householder_qkv",
    "fused_householder_out",
    "householder_wy_qkv_pytorch",
    "householder_wy_out_pytorch",
]
