# SPDX-License-Identifier: Apache-2.0
"""Qwen3-32B BF16 fused residual-add + RMSNorm NKI kernel (decode + prefill).

Qwen3's pre-norm structure computes, at the post-attention boundary::

    h = residual + attn_out        # torch add, writes [T, H] to HBM
    z = RMSNorm(h)                 # torch norm, reads h back
    m = MLP(z)
    h = h + m

This kernel fuses the first two lines into one launch: it adds ``attn_out`` and
``residual`` in the DMA engines during the load (``dma_compute``), RMSNorms the
sum, and returns BOTH ``z`` and ``h``. ``h`` is the pre-norm sum the caller
reuses as the MLP residual, so the add is computed once, in SBUF, and the
``[T, H]`` round trip of the standalone add disappears.

The norm stage reuses the shared ``_load_gamma_broadcast`` / ``_rmsnorm_tile``
helpers from :mod:`qwen3_bf16_rmsnorm`, so the plain norm and this fused variant
cannot drift numerically.

The math matches ``functional/qwen3_bf16_norm._torch_rmsnorm_residual_impl``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

from vllm_neuron._kernels.norm.qwen3_bf16_rmsnorm import (
    _load_gamma_broadcast,
    _rmsnorm_tile,
)

_P = 128
_H_TILE_SIZE = 1536

__all__ = ["qwen3_bf16_rmsnorm_residual"]


@nki.jit
def qwen3_bf16_rmsnorm_residual(
    hidden: nl.ndarray,
    gamma: nl.ndarray,
    residual: nl.ndarray,
    eps: float = 1e-6,
) -> list:
    """``(z, h) = (rmsnorm(hidden + residual), hidden + residual)`` in ``[T, H]``.

    Args:
        hidden: bf16 HBM ``[T, H]`` sublayer output (e.g. attention output).
        gamma: bf16 HBM ``[1, H]`` RMSNorm weight, natural H order.
        residual: bf16 HBM ``[T, H]`` residual stream (e.g. the pre-attention
            input), added to ``hidden`` before the norm.
        eps: RMSNorm epsilon.

    Returns:
        ``[out, pre_norm_sum]``:
            - ``out``: bf16 HBM ``[T, H]`` normalized sum.
            - ``pre_norm_sum``: bf16 HBM ``[T, H]`` ``hidden + residual``.
    """
    T, H = hidden.shape
    t0 = nl.tile_size.pmax
    h_tile_size = min(H, _H_TILE_SIZE)
    num_h_tiles = div_ceil(H, h_tile_size)

    _, num_shards, shard_id = get_verified_program_sharding_info("rmsnorm_residual", (0, 1))
    nominal_shard = div_ceil(T, num_shards)
    shard_offset = shard_id * nominal_shard
    shard_size = min(nominal_shard, T - shard_offset) if shard_offset < T else 0

    out = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.shared_hbm)
    pre_norm_sum = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.shared_hbm)
    gamma_sb = _load_gamma_broadcast(gamma, H)
    eps_bias = nl.ndarray((t0, 1), dtype=nl.float32, buffer=nl.sbuf, name="eps_bias")
    nisa.memset(eps_bias, value=eps)

    for t_start in range(shard_offset, shard_offset + shard_size, t0):
        tile_t = min(t0, shard_offset + shard_size - t_start)
        tile_buf = nl.ndarray((t0, H), dtype=hidden.dtype, buffer=nl.sbuf, name="sum_buf")

        # Add residual + hidden in the DMA engines, then square each H tile as
        # soon as it lands.
        for h_idx, h_start in enumerate(range(0, H, h_tile_size)):
            tile_h = min(H - h_start, h_tile_size)
            nisa.dma_compute(
                dst=tile_buf[0:tile_t, h_start : h_start + tile_h],
                srcs=[
                    hidden[t_start : t_start + tile_t, h_start : h_start + tile_h],
                    residual[t_start : t_start + tile_t, h_start : h_start + tile_h],
                ],
                reduce_op=nl.add,
            )

        # Return the pre-norm sum as the next residual (write once, from SBUF).
        nisa.dma_copy(
            dst=pre_norm_sum[t_start : t_start + tile_t, 0:H],
            src=tile_buf[0:tile_t, 0:H],
        )

        norm_out = _rmsnorm_tile(
            tile_buf, gamma_sb, eps_bias, H, tile_t, h_tile_size, num_h_tiles
        )
        nisa.dma_copy(
            dst=out[t_start : t_start + tile_t, 0:H],
            src=norm_out[0:tile_t, 0:H],
        )
    return [out, pre_norm_sum]
