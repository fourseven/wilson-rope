"""Unit tests for wilson-rope: non-abelian cancellation, exact RoPE limit, and causality."""

import torch

from wilson_rope import (
    WilsonGaugeAttention,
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

    # Unit norm check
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


def test_zero_curvature_matches_rope():
    torch.manual_seed(1)
    rope = WilsonGaugeAttention(dim=64, n_heads=2, mode="rope").eval()
    su2_qk = WilsonGaugeAttention(dim=64, n_heads=2, mode="su2_qk", init_alpha=0.0).eval()
    su2_qk.qkv.weight.data.copy_(rope.qkv.weight.data)
    su2_qk.proj.weight.data.copy_(rope.proj.weight.data)

    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        # Note: W_0 = g_0 = R(theta), so relative W_m W_n^dag = R((m-n)*theta) = exact RoPE!
        diff = (rope(x) - su2_qk(x)).abs().max().item()
    assert diff < 1e-5, f"Expected exact RoPE match at alpha=0, got diff={diff}"


def test_strict_causality_all_modes():
    for mode in ["rope", "abelian_qkv", "su2_qk", "su2_qkv", "su2_hybrid"]:
        torch.manual_seed(2)
        attn = WilsonGaugeAttention(dim=64, n_heads=2, mode=mode, init_alpha=0.3).eval()
        x = torch.randn(2, 24, 64)
        with torch.no_grad():
            diff = (attn(x)[:, :12] - attn(x[:, :12])).abs().max().item()
        assert diff < 1e-5, f"Causality leak in {mode}: {diff}"


if __name__ == "__main__":
    test_wilson_line_prefix_cancellation()
    test_zero_curvature_matches_rope()
    test_strict_causality_all_modes()
    print("ALL TESTS PASSED!")
