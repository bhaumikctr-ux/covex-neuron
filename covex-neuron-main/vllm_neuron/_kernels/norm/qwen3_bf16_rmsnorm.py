# SPDX-License-Identifier: Apache-2.0
"""Qwen3-32B BF16 standalone RMSNorm NKI kernel.

A plain RMSNorm for the dense Qwen3 BF16 path, natural ``[T, H]`` bfloat16
layout (NOT the pre-shuffled MXFP8 layout). It replaces the torch
``Qwen3RMSNorm.forward`` for both the input norm (which cannot be fused into
the decode attention megakernel -- see #3803) and the final norm when the tail
kernel is not used.

Why a dedicated kernel instead of reusing ``rmsnorm_residual_prefill`` without
a residual? That kernel targets prefill and tiles H with ``SbufManager`` while
sharding T through nkilib's ``get_verified_program_sharding_info``. This one is
the same math with the sharding written inline (via ``nl.program_id``) and
without the residual-add / SbufManager machinery, so it stays correct and
single-purpose for the small decode token counts AND the large prefill counts.

The op order and intermediate dtypes match the torch reference in
``functional/qwen3_bf16_norm._torch_rmsnorm_impl``: square in fp32, sum the
squares, divide by ``H``, add eps, rsqrt, then one multiply by the inverse rms
and gamma. The gamma is broadcast to ``[128, H]`` so the per-token multiply
aligns on the partition dim.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import (
    div_ceil,
    get_verified_program_sharding_info,
)

_P = 128
_H_TILE_SIZE = 1536

__all__ = ["qwen3_bf16_rmsnorm", "_load_gamma_broadcast", "_rmsnorm_tile"]


def _load_gamma_broadcast(gamma: nl.ndarray, H: int) -> nl.ndarray:
    """Broadcast a ``[1, H]`` gamma row to ``[128, H]`` in SBUF.

    The broadcast uses an all-ones outer product on the PE so every partition
    carries the full gamma row, which lets the apply step index gamma by the
    token tile directly (``gamma_sb[0:T, h_slice]``).

    Args:
        gamma: bf16 HBM ``[1, H]`` RMSNorm weight, natural H order.
        H: Hidden size (unpadded).

    Returns:
        SBUF ``[128, H]`` gamma at ``gamma.dtype``.
    """
    H0 = nl.tile_size.pmax
    gamma_tile = nl.tile_size.psum_bank_fmax

    gamma_loaded = nl.ndarray((1, H), dtype=gamma.dtype, buffer=nl.sbuf, name="gamma_loaded")
    nisa.dma_copy(dst=gamma_loaded, src=gamma)

    gamma_bc_ones = nl.ndarray((1, H0), dtype=gamma.dtype, buffer=nl.sbuf, name="gamma_ones")
    nisa.memset(gamma_bc_ones, value=1.0)

    gamma_sb = nl.ndarray((H0, H), dtype=gamma.dtype, buffer=nl.sbuf, name="gamma_sb")
    for h_start in range(0, H, gamma_tile):
        tile_h = min(H - h_start, gamma_tile)
        broadcast_psum = nl.ndarray((H0, tile_h), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=broadcast_psum[0:H0, 0:tile_h],
            stationary=gamma_bc_ones[0:1, 0:H0],
            moving=gamma_loaded[0:1, h_start : h_start + tile_h],
            is_stationary_onezero=True,
        )
        nisa.tensor_copy(
            dst=gamma_sb[0:H0, h_start : h_start + tile_h],
            src=broadcast_psum[0:H0, 0:tile_h],
        )
    return gamma_sb


def _rmsnorm_tile(
    tile_buf: nl.ndarray,
    gamma_sb: nl.ndarray,
    eps_bias: nl.ndarray,
    H: int,
    tile_t: int,
    h_tile_size: int,
    num_h_tiles: int,
) -> nl.ndarray:
    """RMSNorm one ``[T0, H]`` SBUF tile in place of a scratch copy.

    ``tile_buf`` holds the loaded hidden tile. The reduction accumulates the
    per-token sum of squares across H tiles in fp32, the mean divide and eps add
    fold into one ``rsqrt`` activation, and one ``scalar_tensor_tensor`` applies
    both ``rsqrt`` and gamma.

    Args:
        tile_buf: SBUF ``[T0, H]`` bf16 hidden tile (overwritten with ``x * gamma``
            is NOT done here; the caller's tile_buf is kept as the pre-norm value
            so the residual variant can return it).
        gamma_sb: SBUF ``[128, H]`` gamma from :func:`_load_gamma_broadcast`.
        eps_bias: SBUF ``[T0, 1]`` fp32 epsilon bias.
        H: Hidden size.
        tile_t: Valid token rows in this tile (``<= T0``).
        h_tile_size: H tile width (``<= H``).
        num_h_tiles: Number of H tiles.

    Returns:
        SBUF ``[T0, H]`` bf16 normalized tile.
    """
    square_sb = nl.ndarray((_P, h_tile_size), dtype=nl.float32, buffer=nl.sbuf, name="square")
    reduced_sq = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf, name="reduced_sq")
    norm_out = nl.ndarray((_P, H), dtype=tile_buf.dtype, buffer=nl.sbuf, name="norm_out")

    for h_idx, h_start in enumerate(range(0, H, h_tile_size)):
        tile_h = min(H - h_start, h_tile_size)
        nisa.activation(
            dst=square_sb[0:tile_t, 0:tile_h],
            op=nl.square,
            data=tile_buf[0:tile_t, h_start : h_start + tile_h],
            reduce_op=nl.add,
            reduce_cmd=(
                nisa.reduce_cmd.reset_reduce
                if h_idx == 0
                else nisa.reduce_cmd.reduce
            ),
            reduce_res=(
                reduced_sq[0:tile_t, 0:1] if h_idx == num_h_tiles - 1 else None
            ),
        )

    nisa.activation(
        dst=reduced_sq[0:tile_t, 0:1],
        op=nl.rsqrt,
        data=reduced_sq[0:tile_t, 0:1],
        bias=eps_bias[0:tile_t, 0:1],
        scale=(1.0 / H),
    )

    for h_start in range(0, H, h_tile_size):
        tile_h = min(H - h_start, h_tile_size)
        nisa.scalar_tensor_tensor(
            dst=norm_out[0:tile_t, h_start : h_start + tile_h],
            data=tile_buf[0:tile_t, h_start : h_start + tile_h],
            op0=nl.multiply,
            operand0=reduced_sq[0:tile_t, 0:1],
            op1=nl.multiply,
            operand1=gamma_sb[0:tile_t, h_start : h_start + tile_h],
        )
    return norm_out


@nki.jit
def qwen3_bf16_rmsnorm(
    hidden: nl.ndarray,
    gamma: nl.ndarray,
    eps: float = 1e-6,
) -> nl.ndarray:
    """Plain RMSNorm ``y = (x * gamma) * rsqrt(mean(x^2) + eps)`` in ``[T, H]``.

    Args:
        hidden: bf16 HBM ``[T, H]``, natural H order.
        gamma: bf16 HBM ``[1, H]`` RMSNorm weight, natural H order.
        eps: RMSNorm epsilon.

    Returns:
        bf16 HBM ``[T, H]`` normalized output.
    """
    T, H = hidden.shape
    t0 = nl.tile_size.pmax
    h_tile_size = min(H, _H_TILE_SIZE)
    num_h_tiles = div_ceil(H, h_tile_size)

    # Shard T across the LNC grid so every program writes a disjoint slice.
    _, num_shards, shard_id = get_verified_program_sharding_info("rmsnorm", (0, 1))
    nominal_shard = div_ceil(T, num_shards)
    shard_offset = shard_id * nominal_shard
    shard_size = min(nominal_shard, T - shard_offset) if shard_offset < T else 0

    out = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.shared_hbm)
    gamma_sb = _load_gamma_broadcast(gamma, H)
    eps_bias = nl.ndarray((t0, 1), dtype=nl.float32, buffer=nl.sbuf, name="eps_bias")
    nisa.memset(eps_bias, value=eps)

    for t_start in range(shard_offset, shard_offset + shard_size, t0):
        tile_t = min(t0, shard_offset + shard_size - t_start)
        tile_buf = nl.ndarray((t0, H), dtype=hidden.dtype, buffer=nl.sbuf, name="tile_buf")
        nisa.dma_copy(
            dst=tile_buf[0:tile_t, 0:H],
            src=hidden[t_start : t_start + tile_t, 0:H],
        )
        norm_out = _rmsnorm_tile(
            tile_buf, gamma_sb, eps_bias, H, tile_t, h_tile_size, num_h_tiles
        )
        nisa.dma_copy(
            dst=out[t_start : t_start + tile_t, 0:H],
            src=norm_out[0:tile_t, 0:H],
        )
    return out
