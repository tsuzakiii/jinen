from __future__ import annotations

from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm.screening_triton import HAS_TRITON, screening_attention, screening_attention_ref, tanh_norm  # noqa: E402


def main() -> None:
    print(f"HAS_TRITON={HAS_TRITON}, CUDA={torch.cuda.is_available()}")
    assert HAS_TRITON and torch.cuda.is_available(), "Triton + CUDA required"

    torch.manual_seed(42)
    device = "cuda"
    bsz, h_q, h_kv, seq_len, head_dim = 4, 18, 3, 2048, 64

    # 1. Numerical parity test (forward + backward) at seq_len=512 in bf16
    t_test = 512
    q_raw = torch.randn(bsz, h_q, t_test, head_dim, device=device, dtype=torch.float32)
    k_raw = torch.randn(bsz, h_kv, t_test, head_dim, device=device, dtype=torch.float32)
    v_raw = torch.randn(bsz, h_kv, t_test, head_dim, device=device, dtype=torch.float32)

    q1 = torch.nn.functional.normalize(q_raw, dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
    k1 = torch.nn.functional.normalize(k_raw, dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
    v1 = v_raw.to(torch.bfloat16).detach().requires_grad_(True)
    r1 = torch.linspace(1.2, 3.0, h_q, device=device, dtype=torch.float32).requires_grad_(True)

    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    v2 = v1.detach().clone().requires_grad_(True)
    r2 = r1.detach().clone().requires_grad_(True)

    grad_out = torch.randn_like(q1)

    out_tri = screening_attention(q1, k1, v1, r1, prefer_triton=True, apply_tanh_norm=False)
    (out_tri * grad_out).sum().backward()

    out_ref = screening_attention_ref(q2, k2, v2, r2)
    (out_ref * grad_out).sum().backward()

    fwd_err = (out_tri.float() - out_ref.float()).abs().max().item()
    dq_err = (q1.grad.float() - q2.grad.float()).abs().max().item()
    dk_err = (k1.grad.float() - k2.grad.float()).abs().max().item()
    dv_err = (v1.grad.float() - v2.grad.float()).abs().max().item()
    dr_err = (r1.grad.float() - r2.grad.float()).abs().max().item() / max(1.0, r2.grad.float().abs().max().item())

    print(
        f"PARITY (bf16, T={t_test}): fwd_max={fwd_err:.5f}, dq_max={dq_err:.5f}, "
        f"dk_max={dk_err:.5f}, dv_max={dv_err:.5f}, dr_rel={dr_err:.5f}"
    )
    assert fwd_err < 5e-2, f"Forward mismatch too high: {fwd_err}"
    assert dq_err < 1e-1 and dk_err < 2e-1 and dv_err < 2e-1, "Grad mismatch too high"

    # 2. Throughput benchmark at full training shape (B=4, H_q=18, H_kv=3, T=2048, D=64) vs PyTorch SDPA
    q_b = torch.nn.functional.normalize(
        torch.randn(bsz, h_q, seq_len, head_dim, device=device), dim=-1
    ).to(torch.bfloat16).requires_grad_(True)
    k_b = torch.nn.functional.normalize(
        torch.randn(bsz, h_kv, seq_len, head_dim, device=device), dim=-1
    ).to(torch.bfloat16).requires_grad_(True)
    v_b = torch.randn(bsz, h_kv, seq_len, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    r_b = torch.full((h_q,), 2.0, device=device, dtype=torch.float32, requires_grad=True)
    do_b = torch.randn_like(q_b)

    for _ in range(5):
        o = tanh_norm(screening_attention(q_b, k_b, v_b, r_b, prefer_triton=True, apply_tanh_norm=False))
        (o * do_b).sum().backward()
        q_b.grad = k_b.grad = v_b.grad = r_b.grad = None
    torch.cuda.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        o = tanh_norm(screening_attention(q_b, k_b, v_b, r_b, prefer_triton=True, apply_tanh_norm=False))
        (o * do_b).sum().backward()
        q_b.grad = k_b.grad = v_b.grad = r_b.grad = None
    torch.cuda.synchronize()
    tri_ms = (time.perf_counter() - t0) * 1000.0 / iters

    # Compare against PyTorch Flash/MemEff SDPA with repeat_interleave
    for _ in range(5):
        ke = k_b.repeat_interleave(h_q // h_kv, dim=1)
        ve = v_b.repeat_interleave(h_q // h_kv, dim=1)
        o_sdpa = torch.nn.functional.scaled_dot_product_attention(q_b, ke, ve, is_causal=True)
        (o_sdpa * do_b).sum().backward()
        q_b.grad = k_b.grad = v_b.grad = None
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        ke = k_b.repeat_interleave(h_q // h_kv, dim=1)
        ve = v_b.repeat_interleave(h_q // h_kv, dim=1)
        o_sdpa = torch.nn.functional.scaled_dot_product_attention(q_b, ke, ve, is_causal=True)
        (o_sdpa * do_b).sum().backward()
        q_b.grad = k_b.grad = v_b.grad = None
    torch.cuda.synchronize()
    sdpa_ms = (time.perf_counter() - t0) * 1000.0 / iters

    print(f"BENCH (B={bsz}, H_q={h_q}, T={seq_len}, D={head_dim} fwd+bwd): Triton Screening = {tri_ms:.2f} ms | PyTorch SDPA = {sdpa_ms:.2f} ms")


if __name__ == "__main__":
    main()
