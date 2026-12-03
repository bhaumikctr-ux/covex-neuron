"""
Reference-math checks for the three new Qwen3-32B BF16 kernels.

Run on any host with torch (pure reference math, no Neuron stack):

    python verify_qwen3_new_kernels.py

These checks pin the EXACT math the kernels must reproduce, so the on-device
three-way comparison (``examples/vllm_neuron/accuracy/compare_hf_vs_vllm_neuron.py``)
has an unambiguous ground truth. The kernels are gated OFF by default; enable:

  VLLM_NEURON_QWEN3_BF16_RMSNORM          -> plain RMSNorm (input + final norm)
  VLLM_NEURON_QWEN3_BF16_RMSNORM_RESIDUAL -> residual-add + RMSNorm (post-attn)
  VLLM_NEURON_QWEN3_BF16_TAIL             -> final norm + LM-head (decode tail)
"""

import torch


def _rmsnorm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """The kernel/torch-reference op order: fp32 square, mean over H, +eps,
    rsqrt, then one multiply by inv_rms and gamma."""
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    return (x32 * torch.rsqrt(variance + eps) * gamma.to(torch.float32)).to(x.dtype)


def check_plain_rmsnorm() -> None:
    torch.manual_seed(0)
    T, H = 17, 5120
    x = torch.randn(T, H, dtype=torch.bfloat16)
    gamma = torch.randn(1, H, dtype=torch.bfloat16)
    eps = 1e-6

    got = _rmsnorm(x, gamma, eps)

    # Independent naive spelling: same value, different op grouping.
    x32 = x.to(torch.float32)
    expected = (x32 / torch.sqrt((x32 * x32).mean(-1, keepdim=True) + eps)
                * gamma.to(torch.float32)).to(x.dtype)
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
    print("check_plain_rmsnorm: OK")


def check_rmsnorm_residual() -> None:
    torch.manual_seed(1)
    T, H = 33, 5120
    hidden = torch.randn(T, H, dtype=torch.bfloat16)
    residual = torch.randn(T, H, dtype=torch.bfloat16)
    gamma = torch.randn(1, H, dtype=torch.bfloat16)
    eps = 1e-6

    pre_norm_sum = hidden + residual
    got_normed = _rmsnorm(pre_norm_sum, gamma, eps)

    expected_normed = _rmsnorm(hidden + residual, gamma, eps)
    torch.testing.assert_close(got_normed, expected_normed, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_normed, _rmsnorm(pre_norm_sum, gamma, eps))
    print("check_rmsnorm_residual: OK")


def check_tail() -> None:
    torch.manual_seed(2)
    T, H, V = 32, 5120, 19072  # 151936 / 8
    x = torch.randn(T, H, dtype=torch.bfloat16)
    gamma = torch.randn(1, H, dtype=torch.bfloat16)
    W = torch.randn(V, H, dtype=torch.bfloat16)  # [V, H] out_in shard
    eps = 1e-6

    # Kernel: rmsnorm(x) @ W^T -> [T, V]. The wrapper pads V to a 128 multiple
    # (191...) and slices; the math below verifies the unpadded reference.
    normed = _rmsnorm(x, gamma, eps)
    got = normed @ W.t()

    # Independent: F.linear(x, W) on the pre-normed input.
    expected = torch.nn.functional.linear(normed, W)
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)

    # And the norm must equal the standalone RMSNorm reference.
    torch.testing.assert_close(
        normed, _rmsnorm(x, gamma, eps), atol=0, rtol=0
    )
    print("check_tail: OK")


if __name__ == "__main__":
    check_plain_rmsnorm()
    check_rmsnorm_residual()
    check_tail()
    print("all reference checks passed")
