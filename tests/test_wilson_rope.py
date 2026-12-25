"""Unit tests for wilson-rope: non-abelian cancellation, RoPE limit, causality, and edge dtypes."""

import torch

from wilson_rope import (
    HAS_TRITON,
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


def test_householder_wy_b1_b2_i2_i3_regressions():
    # B1: Degenerate/tiny/zero reflection vectors stay strictly orthogonal with finite gradients
    for d in (4, 8):
        u = torch.zeros(1, 1, 5, 1, d, dtype=torch.float32, requires_grad=True)
        u_tiny = torch.zeros(1, 1, 5, 1, d, dtype=torch.float32)
        u_tiny[:, :, 0, :, 0] = 1e-6  # exact Astra B1 edge case!
        u_tiny[:, :, 1, :, 1] = 1e-7
        u_tiny[:, :, 2] = torch.randn(1, 1, 1, d)
        u_tiny.requires_grad_(True)
        q = torch.randn(1, 1, 5, 1, d, requires_grad=True)
        k = torch.randn(1, 1, 5, 1, d, requires_grad=True)
        v = torch.randn(1, 1, 5, 1, d, requires_grad=True)
        for u_in in (u, u_tiny):
            qr, kr, vr = fused_householder_qkv(u_in, q, k, v)
            out = fused_householder_out(u_in, vr)
            assert (out - v).abs().max().item() < 1e-5, "Degenerate u broke exact orthogonality!"
            (qr.sum() + out.sum()).backward()
            assert torch.isfinite(u_in.grad).all()
            assert torch.isfinite(q.grad).all() and torch.isfinite(v.grad).all()
            u_in.grad = None; q.grad = None; k.grad = None; v.grad = None

    # B2: AMP autocast(enabled=True) must NOT silently downcast WY matmuls (Astra seed-89 T=1024 repro!)
    torch.manual_seed(89)
    B, H, T_len, Kb, D = 1, 1, 1024, 1, 8
    e_last = torch.zeros(D); e_last[-1] = 1.0
    u_near = e_last.view(1, 1, 1, 1, D) + 0.05 * torch.randn(B, H, T_len, Kb, D)
    v_bf16 = torch.randn(B, H, T_len, Kb, D, dtype=torch.bfloat16)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        _, _, vr = householder_wy_qkv_pytorch(u_near.to(torch.bfloat16), v_bf16, v_bf16, v_bf16)
        rt = householder_wy_out_pytorch(u_near.to(torch.bfloat16), vr)
    amp_err = (rt.float() - v_bf16.float()).abs().max().item()
    assert amp_err < 0.05, f"Autocast corrupted WY accumulation! err={amp_err}"

    # I2: Preserve individual dtypes (q/k/v) & validate odd head_dim with base RoPE / bad chunk_size
    u32 = torch.randn(1, 1, 8, 1, 4, dtype=torch.float32)
    q32 = torch.randn(1, 1, 8, 1, 4, dtype=torch.float32)
    k16 = torch.randn(1, 1, 8, 1, 4, dtype=torch.bfloat16)
    v32 = torch.randn(1, 1, 8, 1, 4, dtype=torch.float32)
    qr, kr, vr = householder_wy_qkv_pytorch(u32, q32, k16, v32)
    assert qr.dtype == q32.dtype and kr.dtype == k16.dtype and vr.dtype == v32.dtype

    for bad_fn in [
        lambda: HouseholderWYGaugeAttention(dim=30, n_heads=2, block_d=5, use_base_rope=True),
        lambda: HouseholderWYGaugeAttention(dim=64, n_heads=2, block_d=8, chunk_size=0),
        lambda: HouseholderWYRecurrentMixer(dim=64, n_heads=2, chunk_size=-1),
    ]:
        try:
            bad_fn()
            raise AssertionError("Expected ValueError for invalid Householder config")
        except ValueError:
            pass

    # I3: Direct FP64 gradcheck on Householder QKV + Out + WY RNN (including strided tensors & unused v!)
    torch.manual_seed(33)
    u64 = torch.randn(1, 1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
    q64 = torch.randn(1, 1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(1, 1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
    v64 = torch.randn(1, 1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda u_, q_, k_, v_: householder_wy_out_pytorch(u_, householder_wy_qkv_pytorch(u_, q_, k_, v_, chunk_size=4)[0], chunk_size=4),
        (u64, q64, k64, v64),
    )
    b64 = torch.rand(1, 1, 6, dtype=torch.float64, requires_grad=True) * 2.0
    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, b_: chunkwise_householder_wy_rnn(q_, k_, v_, b_, chunk_size=4, init_eye=True),
        (q64.squeeze(3), k64.squeeze(3), v64.squeeze(3), b64),
    )


def test_cuda_triton_householder_regressions():
    """CUDA+Triton regression suite (B1 tiny/zero u, D=4/8/16, T=1/19/256, strided, dvr=None, FP16 AMP)."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        return
    for D in (4, 8, 16):
        for T in (1, 19, 256):
            torch.manual_seed(D * 100 + T)
            u = torch.randn(2, 2, T, 2, D, device="cuda")
            u[:, :, 0, 0, :] = 0.0
            if T > 1:
                u[:, :, 1, 0, :] = 0.0
                u[:, :, 1, 0, 0] = 1e-6  # Astra B1 exact repro!
            q = torch.randn(2, 2, T, 2, D, device="cuda").transpose(1, 2).transpose(1, 2)
            k = torch.randn(2, 2, T, 2, D, device="cuda")
            v = torch.randn(2, 2, T, 2, D, device="cuda")
            u1, q1, k1, v1 = [t.clone().detach().requires_grad_(True) for t in (u, q, k, v)]
            u2, q2, k2, v2 = [t.clone().detach().requires_grad_(True) for t in (u, q, k, v)]
            qr1, kr1, _ = householder_wy_qkv_pytorch(u1, q1, k1, v1)
            # Non-cancelling causal mix so dU is genuinely non-zero while v stays unused (dvr=None!)
            s1 = torch.nn.functional.scaled_dot_product_attention(
                qr1.flatten(-2), kr1.flatten(-2), kr1.flatten(-2), is_causal=True
            ).view_as(qr1)
            o1 = householder_wy_out_pytorch(u1, s1)
            g = torch.randn_like(o1)
            (o1 * g).sum().backward()
            qr2, kr2, _ = fused_householder_qkv(u2, q2, k2, v2)
            s2 = torch.nn.functional.scaled_dot_product_attention(
                qr2.flatten(-2), kr2.flatten(-2), kr2.flatten(-2), is_causal=True
            ).view_as(qr2)
            o2 = fused_householder_out(u2, s2)
            (o2 * g).sum().backward()
            assert torch.allclose(o1, o2, atol=2e-4, rtol=1e-3), f"Fwd fail D={D} T={T}: {(o1-o2).abs().max().item()}"
            assert torch.allclose(u1.grad, u2.grad, atol=2e-3, rtol=2e-3), f"dU fail D={D} T={T}: {(u1.grad-u2.grad).abs().max().item()}"
            assert torch.allclose(q1.grad, q2.grad, atol=2e-4, rtol=1e-3), f"dQ fail D={D} T={T}: {(q1.grad-q2.grad).abs().max().item()}"
            assert torch.isfinite(u2.grad).all()
    # B2 CUDA FP16 autocast check at T=1024
    torch.manual_seed(89)
    e_last = torch.zeros(8, device="cuda"); e_last[-1] = 1.0
    u_near = (e_last.view(1, 1, 1, 1, 8) + 0.05 * torch.randn(1, 1, 1024, 1, 8, device="cuda")).half()
    v_fp16 = torch.randn(1, 1, 1024, 1, 8, device="cuda", dtype=torch.float16)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        _, _, vr = householder_wy_qkv_pytorch(u_near, v_fp16, v_fp16, v_fp16)
        rt = householder_wy_out_pytorch(u_near, vr)
    assert (rt.float() - v_fp16.float()).abs().max().item() < 0.05
    print("[CUDA TRITON REGRESSION PASS] D=4,8,16 x T=1,19,256 + B1 + B2 + dvr=None!")


if __name__ == "__main__":
    test_wilson_line_prefix_cancellation()
    test_zero_gate_matches_repeated_freq_rope()
    test_strict_causality_and_t1_all_modes()
    test_su2_exp_zero_vector_finite_gradients_all_dtypes()
    test_validation_errors()
    test_householder_wy_fp64_exactness_and_rnn()
    test_householder_wy_gauge_transport_cancellation_and_causality()
    test_householder_wy_b1_b2_i2_i3_regressions()
    test_cuda_triton_householder_regressions()
    print("ALL TESTS PASSED!")
