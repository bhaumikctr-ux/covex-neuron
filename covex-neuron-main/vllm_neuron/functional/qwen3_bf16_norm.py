# SPDX-License-Identifier: Apache-2.0
"""Functional entry points for the Qwen3-32B BF16 norm kernels.

Wraps the two in-tree kernels in ``vllm_neuron._kernels.norm`` so the dense
Qwen3 BF16 path can call them from the traced model graph:

- ``qwen3_bf16_rmsnorm``: plain RMSNorm (replaces ``Qwen3RMSNorm.forward``).
- ``qwen3_bf16_rmsnorm_residual``: residual-add + RMSNorm (fuses the
  post-attention ``residual + attn_out`` add with the following norm).

Both dispatch through ``wrap_nki`` at the process LNC degree (the kernels shard
the token axis across cores themselves) and fall back to a torch reference when
``can_run_kernel`` is false. The torch references mirror the kernel math exactly
so the CPU three-way comparison stays bit-consistent.
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from vllm_neuron._kernels.norm.qwen3_bf16_rmsnorm import qwen3_bf16_rmsnorm
from vllm_neuron._kernels.norm.qwen3_bf16_rmsnorm_residual import (
    qwen3_bf16_rmsnorm_residual,
)


def _can_use_kernel(hidden_states: Tensor) -> bool:
    """Kernel eligibility: on-device (or NKI simulator) and a 2-D activation."""
    if not can_run_kernel(hidden_states):
        return False
    return hidden_states.dim() == 2


def _torch_rmsnorm_impl(hidden_states: Tensor, gamma: Tensor, eps: float) -> Tensor:
    """Torch reference matching ``qwen3_bf16_rmsnorm``.

    The variance is summed over every column and divided by H (no padding for
    Qwen3 dense), the eps add folds into the rsqrt, and gamma is applied in one
    multiply with the inverse rms -- the same op order as the kernel.
    """
    x_fp32 = hidden_states.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    out = x_fp32 * torch.rsqrt(variance + eps) * gamma.to(torch.float32)
    return out.to(hidden_states.dtype)


def qwen3_bf16_rmsnorm(
    hidden_states: Tensor,
    gamma: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Plain RMSNorm for natural-order ``[T, H]`` bf16 activations.

    Args:
        hidden_states: ``[T, H]`` bf16.
        gamma: ``[H]`` or ``[1, H]`` RMSNorm weight.
        eps: RMSNorm epsilon.

    Returns:
        ``[T, H]`` normalized output.
    """
    if gamma.ndim == 1:
        gamma = gamma.unsqueeze(0)
    assert tuple(gamma.shape) == (1, hidden_states.shape[-1]), (
        f"gamma {tuple(gamma.shape)} must be [1, {hidden_states.shape[-1]}]"
    )

    if not _can_use_kernel(hidden_states):
        return _torch_rmsnorm_impl(hidden_states, gamma, eps)

    outs = wrap_nki(qwen3_bf16_rmsnorm)[get_logical_nc_config()](
        hidden=hidden_states,
        gamma=gamma,
        eps=eps,
    )
    return outs[0] if isinstance(outs, (list, tuple)) else outs


def qwen3_bf16_rmsnorm_residual(
    hidden_states: Tensor,
    gamma: Tensor,
    residual: Tensor,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """Fused residual-add + RMSNorm: returns ``(norm(hidden + residual), hidden + residual)``.

    Args:
        hidden_states: ``[T, H]`` sublayer output (e.g. attention output).
        gamma: ``[H]`` or ``[1, H]`` RMSNorm weight.
        residual: ``[T, H]`` residual stream to add before the norm.
        eps: RMSNorm epsilon.

    Returns:
        ``(normed, pre_norm_sum)`` both ``[T, H]``.
    """
    if gamma.ndim == 1:
        gamma = gamma.unsqueeze(0)
    assert tuple(gamma.shape) == (1, hidden_states.shape[-1]), (
        f"gamma {tuple(gamma.shape)} must be [1, {hidden_states.shape[-1]}]"
    )
    assert residual.shape == hidden_states.shape, (
        f"residual {tuple(residual.shape)} must match hidden {tuple(hidden_states.shape)}"
    )

    if not _can_use_kernel(hidden_states):
        return _torch_rmsnorm_residual_impl(hidden_states, gamma, residual, eps)

    outs = wrap_nki(qwen3_bf16_rmsnorm_residual)[get_logical_nc_config()](
        hidden=hidden_states,
        gamma=gamma,
        residual=residual,
        eps=eps,
    )
    return outs[0], outs[1]


def _torch_rmsnorm_residual_impl(
    hidden_states: Tensor,
    gamma: Tensor,
    residual: Tensor,
    eps: float,
) -> Tuple[Tensor, Tensor]:
    """Torch reference matching ``qwen3_bf16_rmsnorm_residual``."""
    pre_norm_sum = hidden_states + residual
    normed = _torch_rmsnorm_impl(pre_norm_sum, gamma, eps)
    return normed, pre_norm_sum
