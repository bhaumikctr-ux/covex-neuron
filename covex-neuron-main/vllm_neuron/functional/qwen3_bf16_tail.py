# SPDX-License-Identifier: Apache-2.0
"""Functional entry point for the Qwen3-32B BF16 fused tail kernel.

Wraps ``vllm_neuron._kernels.tail.qwen3_bf16_tail`` so the dense Qwen3 BF16
path can call it from the traced model graph. The kernel runs at grid 1 (one
program, mirroring the GPT-OSS tail), so this wrapper only admits LNC1; the
caller must also skip the model's final RMSNorm (the kernel applies it).

The kernel consumes the lm_head shard in ``in_out`` layout ``[H, V]`` (the
layout ``nc_matmul`` needs for a partition-axis H contraction) and writes the
per-rank logits directly as ``[T, V]``. This wrapper only pads the vocab shard
to a 128 multiple and slices the padding off -- it performs no output transpose.
"""

import torch
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from vllm_neuron._kernels.tail.qwen3_bf16_tail import qwen3_bf16_tail

_P = 128


def _can_use_kernel(hidden_states: Tensor, v_shard: int) -> bool:
    """Eligibility: on-device, LNC1 (single-program kernel), decode shape."""
    if not can_run_kernel(hidden_states):
        return False
    if get_logical_nc_config() != 1:
        return False
    if hidden_states.dim() != 2:
        return False
    if hidden_states.shape[0] <= 0 or hidden_states.shape[0] > _P:
        return False
    if hidden_states.shape[1] % _P != 0:
        return False
    return v_shard > 0


def _torch_tail_impl(
    hidden_states: Tensor,
    gamma: Tensor,
    lm_head_w_t: Tensor,
    eps: float,
) -> Tensor:
    """Torch reference: final RMSNorm then matmul against the in_out shard."""
    x_fp32 = hidden_states.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    normed = x_fp32 * torch.rsqrt(variance + eps) * gamma.to(torch.float32)
    return normed.to(hidden_states.dtype) @ lm_head_w_t.to(hidden_states.dtype)


def qwen3_bf16_tail(
    hidden_states: Tensor,
    gamma: Tensor,
    lm_head_w: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Fused final RMSNorm + LM-head for one tensor-parallel rank.

    Args:
        hidden_states: ``[T, H]`` bf16 hidden states, BEFORE the final norm.
        gamma: ``[H]`` or ``[1, H]`` final RMSNorm weight.
        lm_head_w: ``[H, V]`` bf16 this rank's lm_head shard in ``in_out``
            layout. The model passes ``self.lm_head.weight`` transposed to this
            layout when it is stored ``out_in``.
        eps: RMSNorm epsilon.

    Returns:
        ``[T, V]`` bf16 per-rank logits (un-gathered).
    """
    if gamma.ndim == 1:
        gamma = gamma.unsqueeze(0)
    hidden_size = hidden_states.shape[-1]
    v_shard = lm_head_w.shape[1]
    assert tuple(gamma.shape) == (1, hidden_size), (
        f"gamma {tuple(gamma.shape)} must be [1, {hidden_size}]"
    )
    assert lm_head_w.shape[0] == hidden_size, (
        f"lm_head_w {tuple(lm_head_w.shape)} must be [H, V] (in_out) with "
        f"H={hidden_size}"
    )

    if not _can_use_kernel(hidden_states, v_shard):
        return _torch_tail_impl(hidden_states, gamma, lm_head_w, eps)

    # Pad the vocab shard to a 128 multiple for the kernel's V tiling.
    v_pad = ((v_shard + _P - 1) // _P) * _P
    if v_pad != v_shard:
        lm_head_w = torch.nn.functional.pad(lm_head_w, (0, v_pad - v_shard))

    outs = wrap_nki(qwen3_bf16_tail)[1](
        hidden=hidden_states.contiguous(),
        gamma=gamma,
        lm_head_w=lm_head_w,
        eps=eps,
    )
    logits = outs[0] if isinstance(outs, (list, tuple)) else outs  # [T, V_pad]
    return logits[:, :v_shard].contiguous()  # [T, V]
