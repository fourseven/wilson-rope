"""Unit tests for wilson-rope: non-abelian cancellation, RoPE limit, causality, and edge dtypes."""

import torch

from wilson_rope import (
    HouseholderWYGaugeAttention,
    HouseholderWYRecurrentMixer,
    WilsonGaugeAttention,
    chunkwise_householder_wy_rnn,
    compute_wy_T,
    fused_householder_out,
    fused_householder_qkv,
    fused_wilson_out,
    fused_wilson_qkv,
    householder_wy_out_pytorch,
    householder_wy_qkv_pytorch,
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


def test_householder_wy_fp64_exactness_and_rnn():
    torch.manual_seed(20)
    # 1. Exact Block UT WY identity in FP64 (<= 2e-14), including beta=0 no-op & beta=2 det=-1
    C, d = 32, 8
    K = torch.nn.functional.normalize(torch.randn(2, C, d, dtype=torch.float64), dim=-1)
    beta = torch.rand(2, C, dtype=torch.float64) * 2.0
    beta[:, 4] = 0.0
    beta[:, 9] = 2.0
    T = compute_wy_T(K, beta)
    eye = torch.eye(d, dtype=torch.float64)
    Q_wy = eye - torch.matmul(K.transpose(-1, -2), torch.matmul(T, K))
    Q_seq = eye.unsqueeze(0).repeat(2, 1, 1)
    for t in range(C):
        kt = K[:, t]
        Ht = eye - beta[:, t].view(-1, 1, 1) * torch.einsum("bi,bj->bij", kt, kt)
        Q_seq = torch.matmul(Ht, Q_seq)
    assert (Q_wy - Q_seq).abs().max().item() < 2e-14

    # 2. Chunkwise WY RNN exactness vs sequential recurrence in FP64 across chunk boundaries
    B, H, T_len, d = 2, 2, 75, 8
    q = torch.randn(B, H, T_len, d, dtype=torch.float64)
    k = torch.nn.functional.normalize(torch.randn(B, H, T_len, d, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T_len, d, dtype=torch.float64)
    b = torch.rand(B, H, T_len, dtype=torch.float64) * 2.0
    y_chunk = chunkwise_householder_wy_rnn(q, k, v, b, chunk_size=32, init_eye=True)

    S = torch.eye(d, dtype=torch.float64).view(1, 1, d, d).expand(B, H, d, d).clone()
    ys = []
    for t in range(T_len):
        kt, vt, qt, bt = k[:, :, t], v[:, :, t], q[:, :, t], b[:, :, t].unsqueeze(-1)
        kS = torch.einsum("bhi,bhij->bhj", kt, S)
        S = S + bt.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", kt, vt - kS)
        ys.append(torch.einsum("bhi,bhij->bhj", qt, S))
    y_ref = torch.stack(ys, dim=2)
    assert (y_chunk - y_ref).abs().max().item() < 1e-13


def test_householder_wy_gauge_transport_cancellation_and_causality():
    torch.manual_seed(21)
    B, H, T_len, Kb, d = 2, 2, 70, 2, 8
    u = torch.randn(B, H, T_len, Kb, d, dtype=torch.float64)
    q = torch.randn(B, H, T_len, Kb, d, dtype=torch.float64)
    k = torch.randn(B, H, T_len, Kb, d, dtype=torch.float64)
    v = torch.randn(B, H, T_len, Kb, d, dtype=torch.float64)

    qr, kr, vr = householder_wy_qkv_pytorch(u, q, k, v, chunk_size=32)
    rt = householder_wy_out_pytorch(u, vr, chunk_size=32)
    assert (rt - v).abs().max().item() < 1e-12

    # Cross-chunk O(8) Wilson-line inner-product transport identity
    m, n = 45, 19
    un = torch.nn.functional.normalize(u, dim=-1)
    eye = torch.eye(d, dtype=torch.float64)
    W_rel = eye.view(1, 1, 1, d, d).expand(B, H, Kb, d, d).clone()
    for t in range(n + 1, m + 1):
        ut = un[:, :, t]
        Ht = eye - 2.0 * torch.einsum("bhki,bhkj->bhkij", ut, ut)
        W_rel = torch.matmul(Ht, W_rel)
    lhs = (qr[:, :, m] * kr[:, :, n]).sum(-1)
    rhs = (q[:, :, m] * torch.einsum("bhkij,bhkj->bhki", W_rel, k[:, :, n])).sum(-1)
    assert (lhs - rhs).abs().max().item() < 1e-12

    # Module causality & T=1 edge cases for both HouseholderWYGaugeAttention & HouseholderWYRecurrentMixer
    for mod in [
        HouseholderWYGaugeAttention(dim=64, n_heads=2, block_d=8, use_base_rope=True, init_alpha=0.2).eval(),
        HouseholderWYGaugeAttention(dim=64, n_heads=2, block_d=8, use_base_rope=False).eval(),
        HouseholderWYRecurrentMixer(dim=64, n_heads=2, use_conv=True).eval(),
    ]:
        x1 = torch.randn(2, 1, 64)
        assert mod(x1).shape == (2, 1, 64)
        x = torch.randn(2, 45, 64)
        with torch.no_grad():
            diff = (mod(x)[:, :21] - mod(x[:, :21])).abs().max().item()
        assert diff < 1e-5, f"Causality leak in {type(mod).__name__}: {diff}"

    # Shape validation error check
    try:
        fused_householder_out(torch.ones(2, 2, 4, 2, 8), torch.ones(2, 2, 5, 2, 8))
        raise AssertionError("Expected ValueError for mismatched shapes")
    except ValueError:
        pass


if __name__ == "__main__":
    test_wilson_line_prefix_cancellation()
    test_zero_gate_matches_repeated_freq_rope()
    test_strict_causality_and_t1_all_modes()
    test_su2_exp_zero_vector_finite_gradients_all_dtypes()
    test_validation_errors()
    test_householder_wy_fp64_exactness_and_rnn()
    test_householder_wy_gauge_transport_cancellation_and_causality()
    print("ALL TESTS PASSED!")
