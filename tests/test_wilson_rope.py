"""Unit tests for wilson-rope: non-abelian cancellation, RoPE limit, causality, and edge dtypes."""

import torch

from wilson_rope import (
    WilsonGaugeAttention,
    fused_wilson_out,
    fused_wilson_qkv,
    quat_conj,
    quat_mul,
    su2_exp,
    wilson_scan_pytorch,
)


def test_wilson_line_prefix_cancellation():
    torch.manual_seed(0)
    B, H, T, K = 2, 2, 20, 4
    omega = torch.randn(B, H, T, K, 3) * 0.7
    g = su2_exp(omega)
    W = wilson_scan_pytorch(g)

    assert (W.norm(dim=-1) - 1.0).abs().max().item() < 1e-5

    # Exact non-abelian cancellation: W_m * W_n^dag == g_m * g_{m-1} * ... * g_{n+1}
    m, n = 15, 5
    direct = g[:, :, m]
    for t in range(m - 1, n, -1):
        direct = quat_mul(direct, g[:, :, t])
    from_scan = quat_mul(W[:, :, m], quat_conj(W[:, :, n]))
    assert (direct - from_scan).abs().max().item() < 1e-5

    # Inner product transport identity: <W_m^dag q, W_n^dag k> == <q, (W_m W_n^dag) k>
    q = torch.randn(B, H, K, 4)
    k = torch.randn(B, H, K, 4)
    lhs = (quat_mul(quat_conj(W[:, :, m]), q) * quat_mul(quat_conj(W[:, :, n]), k)).sum(-1)
    rhs = (q * quat_mul(direct, k)).sum(-1)
    assert (lhs - rhs).abs().max().item() < 1e-5


def test_zero_gate_matches_repeated_freq_rope():
    torch.manual_seed(1)
    rope = WilsonGaugeAttention(dim=64, n_heads=2, mode="rope").eval()
    # Test integer init_alpha=0 too (regression test)
    su2_qk = WilsonGaugeAttention(dim=64, n_heads=2, mode="su2_qk", init_alpha=0).eval()
    su2_qk.qkv.weight.data.copy_(rope.qkv.weight.data)
    su2_qk.proj.weight.data.copy_(rope.proj.weight.data)

    x = torch.randn(2, 19, 64)
    with torch.no_grad():
        # With default base_sign=-1.0, W_m^dag = R(+m*theta) matches repeated-frequency RoPE exactly
        diff = (rope(x) - su2_qk(x)).abs().max().item()
    assert diff < 1e-5, f"Expected exact RoPE match at alpha=0, got diff={diff}"


def test_strict_causality_and_t1_all_modes():
    for mode in ["rope", "abelian_qkv", "su2_qk", "su2_qkv", "su2_hybrid"]:
        torch.manual_seed(2)
        attn = WilsonGaugeAttention(dim=64, n_heads=2, mode=mode, init_alpha=0.3).eval()
        # T=1 edge case + non-contiguous input
        x1 = torch.randn(2, 1, 64)
        assert attn(x1).shape == (2, 1, 64)
        x = torch.randn(2, 24, 64).transpose(0, 1).transpose(0, 1)
        with torch.no_grad():
            diff = (attn(x)[:, :12] - attn(x[:, :12])).abs().max().item()
        assert diff < 1e-5, f"Causality leak in {mode}: {diff}"


def test_su2_exp_zero_vector_finite_gradients_all_dtypes():
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        v = torch.zeros(2, 3, dtype=dt, requires_grad=True)
        g = su2_exp(v)
        assert g.dtype == dt
        assert torch.isfinite(g).all()
        g.sum().backward()
        assert torch.isfinite(v.grad).all(), f"Non-finite gradient for {dt}: {v.grad}"
        assert torch.allclose(v.grad.float(), torch.full((2, 3), 0.5), atol=1e-2)

    # FP64 gradcheck across zero, tiny, small, and O(1) norms
    for s in (0.0, 1e-5, 0.01, 1.0):
        torch.manual_seed(10)
        x64 = (torch.randn(4, 3, dtype=torch.float64) * s).requires_grad_(True)
        assert torch.autograd.gradcheck(su2_exp, (x64,))

    # Integer inputs return valid FP32 unit quaternions
    g_int = su2_exp(torch.tensor([1, 2, 3]))
    assert g_int.dtype == torch.float32
    assert (g_int.norm() - 1.0).abs().item() < 1e-6


def test_validation_errors():
    try:
        WilsonGaugeAttention(dim=64, n_heads=2, mode="invalid_mode")
        raise AssertionError("Expected ValueError for invalid mode")
    except ValueError:
        pass

    try:
        WilsonGaugeAttention(dim=64, n_heads=1, mode="su2_hybrid")
        raise AssertionError("Expected ValueError for 1-head hybrid")
    except ValueError:
        pass

    try:
        fused_wilson_out(torch.ones(2, 4), torch.ones(3, 4))
        raise AssertionError("Expected ValueError for mismatched shapes")
    except ValueError:
        pass


if __name__ == "__main__":
    test_wilson_line_prefix_cancellation()
    test_zero_gate_matches_repeated_freq_rope()
    test_strict_causality_and_t1_all_modes()
    test_su2_exp_zero_vector_finite_gradients_all_dtypes()
    test_validation_errors()
    print("ALL TESTS PASSED!")
