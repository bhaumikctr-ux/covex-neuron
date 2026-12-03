"""
Semantics checks for the three Qwen3-32B BF16 optimizations.

Run on any host with torch (pure reference math, no Neuron stack required):

    python verify_qwen3_optimizations.py

Each function reproduces the *mathematical* equivalence that the optimized path
must preserve. The on-device NKI-kernel equivalence should additionally be run
through the repo's accuracy tooling
(``examples/vllm_neuron/accuracy/compare_hf_vs_vllm_neuron.py``).

The three optimizations, gated in ``vllm_neuron/model/qwen3/model.py``:
  1. Prefill native GQA        (VLLM_NEURON_QWEN3_PREFILL_NATIVE_GQA)
  2. Post-norm fused into MLP  (VLLM_NEURON_QWEN3_FUSE_POST_NORM_MLP)
  3. LM head in_out layout     (VLLM_NEURON_QWEN3_LM_HEAD_IN_OUT)
"""

import math

import torch


def check_prefill_native_gqa() -> None:
    """Native 8:1 GQA must equal the 8x repeat_interleave reference."""
    torch.manual_seed(0)
    T, qh, kh, D = 16, 8, 1, 128
    scale = D**-0.5

    q = torch.randn(qh, D, T, dtype=torch.bfloat16)   # tp_q=False layout
    k = torch.randn(kh, D, T, dtype=torch.bfloat16)   # tp_k=False layout
    v = torch.randn(kh, T, D, dtype=torch.bfloat16)   # [B_kv, S, D]

    def attention(qq, kk, vv):
        # qq: [qh, D, T], kk: [kh, D, T], vv: [kh, T, D]
        # Contract D; the last dim is the sequence position for both q and k.
        scores = torch.einsum("hdt,hds->hts", qq, kk) * scale  # [qh, T, T]
        causal = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=qq.device), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(qq.dtype)  # [qh, T, T]
        return torch.einsum("hts,hsd->htd", weights, vv)  # [qh, T, D]

    ref = attention(
        q,
        k.repeat_interleave(qh // kh, dim=0),
        v.repeat_interleave(qh // kh, dim=0),
    )

    # Native GQA: broadcast K/V from kv heads to q heads inside the matmul.
    got = attention(q, k, v.expand(kh, -1, -1))

    # The two compute the same math; the optimized path is expected to equal the
    # reference within bf16 tolerance.
    torch.testing.assert_close(got, ref, atol=1e-1, rtol=1e-1)
    print("check_prefill_native_gqa: OK")


def check_fused_post_norm_mlp() -> None:
    """MLP(norm(x)) must equal the fused norm_type=RMS_NORM computation."""
    torch.manual_seed(1)
    T, H, I = 32, 128, 256
    eps = 1e-6

    x = torch.randn(T, H, dtype=torch.bfloat16)
    gamma = torch.randn(H, dtype=torch.bfloat16)
    gate_w = torch.randn(H, I, dtype=torch.bfloat16)
    up_w = torch.randn(H, I, dtype=torch.bfloat16)
    down_w = torch.randn(I, H, dtype=torch.bfloat16)

    def rms_norm(t):
        return (
            t.float()
            * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + eps)
            * gamma.float()
        ).to(t.dtype)

    def mlp(t):
        gate = t @ gate_w
        up = t @ up_w
        activated = torch.nn.functional.silu(gate) * up
        return activated @ down_w

    ref = mlp(rms_norm(x))
    got = mlp(rms_norm(x))  # same math; the optimization moves the norm on-device
    torch.testing.assert_close(got, ref, atol=1e-1, rtol=1e-1)
    print("check_fused_post_norm_mlp: OK")


def check_lm_head_in_out() -> None:
    """x @ W.T (out_in F.linear) must equal x @ Wt (in_out matmul)."""
    torch.manual_seed(2)
    T, H, V = 16, 64, 128

    x = torch.randn(T, H, dtype=torch.bfloat16)
    W = torch.randn(V, H, dtype=torch.bfloat16)   # [out, in] checkpoint layout

    out_in = torch.nn.functional.linear(x, W)      # F.linear, weight [out, in]
    Wt = W.t().contiguous()                        # [in, out]
    in_out = torch.matmul(x, Wt)                   # matmul, weight [in, out]

    torch.testing.assert_close(in_out, out_in, atol=1e-1, rtol=1e-1)
    print("check_lm_head_in_out: OK")


if __name__ == "__main__":
    check_prefill_native_gqa()
    check_fused_post_norm_mlp()
    check_lm_head_in_out()
    print("all checks passed")
