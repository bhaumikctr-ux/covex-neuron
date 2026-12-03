# SPDX-License-Identifier: Apache-2.0
"""Torch entry point for the in-tree Qwen3-32B BF16 decode MLP kernel.

Wraps the ``@nki.jit`` kernel in ``vllm_neuron._kernels.mlp`` so the Qwen3-32B
BF16 decode path can call it from the traced model graph. The kernel is LNC1-only
in this draft, so this wrapper falls back to a torch MLP at LNC2 (or wherever the
kernel cannot run); each tensor-parallel rank runs it on its own weight shard,
and vLLM does the cross-rank all-reduce.

The kernel consumes the model's natural per-rank weight layouts (``[H, I]`` for
gate/up, ``[I, H]`` for down), so this wrapper pads ``I`` to a 512 multiple and
otherwise passes the weights through unchanged.

Disabled by default; enable with ``VLLM_NEURON_QWEN3_INTREE_MLP_BF16=1``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from vllm_neuron._kernels.mlp.qwen3_32b_bf16_mlp_tkg import qwen3_32b_bf16_mlp_tkg

_P = 128
_TILE = 512
_PSUM_BMAX = 8

__all__ = ["qwen3_intree_mlp_bf16"]


def _can_use_kernel(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
) -> bool:
    """Report whether the LNC1 BF16 decode MLP can run on these tensors."""
    if not can_run_kernel(hidden):
        return False
    if get_logical_nc_config() != 1:
        return False
    if hidden.dim() != 2:
        return False
    T, H = hidden.shape
    if T <= 0 or T > _P:
        return False
    if H % _P != 0:
        return False
    if gate_w.dim() != 2 or up_w.dim() != 2 or down_w.dim() != 2:
        return False
    if gate_w.shape[0] != H or up_w.shape[0] != H:
        return False
    if gate_w.shape[1] != up_w.shape[1]:
        return False
    if down_w.shape[0] != gate_w.shape[1] or down_w.shape[1] != H:
        return False
    # The kernel keeps one PSUM bank per 512-wide I tile for gate/up; refuse
    # shapes that would exceed the bank count instead of failing at compile.
    n_i512 = (gate_w.shape[1] + _TILE - 1) // _TILE
    return n_i512 <= _PSUM_BMAX


def _torch_mlp_impl(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
) -> Tensor:
    """Torch fallback matching the kernel's math, computed in fp32 for stability."""
    x = hidden.to(torch.float32)
    gate = x @ gate_w.to(torch.float32)
    up = x @ up_w.to(torch.float32)
    act = F.silu(gate) * up
    return (act @ down_w.to(torch.float32)).to(hidden.dtype)


def qwen3_intree_mlp_bf16(
    hidden: Tensor,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
) -> Tensor:
    """Run the in-tree Qwen3-32B BF16 decode MLP for one tensor-parallel rank.

    Args:
        hidden: bf16 ``[T, H]`` activation, already normalized (the caller applies
            the post-attention RMSNorm, matching the BF16 model).
        gate_w: bf16 ``[H, I]`` gate weight.
        up_w: bf16 ``[H, I]`` up weight.
        down_w: bf16 ``[I, H]`` down weight.

    Returns:
        bf16 ``[T, H]`` per-rank MLP output (the caller does the all-reduce).
    """
    if not _can_use_kernel(hidden, gate_w, up_w, down_w):
        return _torch_mlp_impl(hidden, gate_w, up_w, down_w)

    # Pad the intermediate dim to a whole 512-tile so the kernel's gate/up tiles
    # are uniform. The zero columns/rows contribute nothing to the result.
    i = gate_w.shape[1]
    i_pad = ((i + _TILE - 1) // _TILE) * _TILE
    if i_pad != i:
        gate_w = F.pad(gate_w, (0, i_pad - i))
        up_w = F.pad(up_w, (0, i_pad - i))
        down_w = F.pad(down_w, (0, 0, 0, i_pad - i))

    result = wrap_nki(qwen3_32b_bf16_mlp_tkg)[1](
        hidden=hidden.contiguous(),
        gate_w=gate_w.contiguous(),
        up_w=up_w.contiguous(),
        down_w=down_w.contiguous(),
    )
    return result[0] if isinstance(result, (tuple, list)) else result
