# SPDX-License-Identifier: Apache-2.0
"""In-tree Qwen3-32B BF16 decode MLP NKI kernel.

A BF16 (non-quantized) decode MLP for Qwen3-32B dense: ``silu(x @ gate^T) *
(x @ up^T) @ down^T`` with tensor-parallel weight shards.

This is the BF16 counterpart of :mod:`qwen3_32b_mxfp8_mlp_tkg`, without any
quantization: weights are plain bf16, there are no scales, no MX packing and no
activation quantize.

GEMM orientation
----------------
``nisa.nc_matmul`` contracts the PARTITION axis (axis 0, max 128) of both
operands. The activation is therefore transposed on-chip, one 128-wide chunk at
a time, into ``[contraction_chunk, T]`` SBUF and used as the *stationary*
operand. The weights stay in their natural per-rank layouts and stream from HBM
into SBUF as the *moving* operand:

  * ``gate_w`` / ``up_w``: bf16 ``[H, I]``  (moving free axis = I, 512 at a time)
  * ``down_w``:            bf16 ``[I, H]``  (moving free axis = H, 128 at a time)

The result of each matmul lands ``[T, free]``, so the intermediate needs no
transpose before the down projection.

The functional wrapper (:mod:`vllm_neuron.functional.qwen3_intree_mlp_bf16`)
pads ``I`` to a 512 multiple so every gate/up tile is full, launches this kernel
through ``wrap_nki`` at grid 1, and falls back to a torch MLP otherwise.

LNC scope
---------
This first draft is LNC1-only. The previous LNC2 draft contained a no-op
cross-core reduce that silently dropped half of the H contraction; rather than
ship that, the kernel now asserts grid 1 and the wrapper refuses LNC2, routing
those cases to its torch fallback. The BF16 kernel can be extended to LNC2 later
with the same I-sharded sendrecv used by the MXFP8 kernel.

NOTE: FIRST DRAFT. The tiling and DMA schedule must be validated and profiled on
Neuron before this kernel is enabled by default. It is gated behind
``VLLM_NEURON_QWEN3_INTREE_MLP_BF16`` (off by default).
"""

from __future__ import annotations
import nki
import nki.isa as nisa
import nki.language as nl

_P = nl.tile_size.pmax  # partition size (128)
_TILE = 512  # gate/up I tile (moving free axis); I is padded to a _TILE multiple
_PSUM_BMAX = 8  # PSUM bank count


def _bf16_projection(
    x_t,
    weight,
    T: int,
    n_h: int,
    n_i512: int,
    i_pad: int,
    name: str,
    out,
):
    """Run one gate/up projection: ``x @ weight^T``.

    The transposed activation chunks ``x_t[c]`` are ``[128, T]`` stationary
    operands. The weight is natural ``[H, I]``; one full ``[128, I_pad]`` slab
    streams into SBUF per H chunk, then each 512-wide I tile is read as the
    moving operand. One PSUM bank per I tile accumulates over the H chunks.

    Args:
        x_t: List of SBUF ``[128, T]`` transposed activation chunks.
        weight: bf16 HBM ``[H, I_pad]`` gate or up weight.
        T: Token count.
        n_h: Number of 128-wide H chunks.
        n_i512: Number of 512-wide I tiles.
        i_pad: Padded I extent (``n_i512 * 512``).
        name: Tensor name prefix.
        out: bf16 SBUF ``[T, I_pad]`` destination.
    """
    psums = []
    for i_i in range(n_i512):
        psums.append(
            nl.ndarray(
                (T, _TILE), dtype=nl.float32, buffer=nl.psum, name=f"{name}_psum{i_i}"
            )
        )

    weight_sb = nl.ndarray((_P, i_pad), dtype=weight.dtype, buffer=nl.sbuf, name=f"{name}_w")
    for c in range(n_h):
        h0 = c * _P
        nisa.dma_copy(dst=weight_sb, src=weight[h0 : h0 + _P, 0:i_pad])
        for i_i in range(n_i512):
            i0 = i_i * _TILE
            nisa.nc_matmul(
                dst=psums[i_i][0:T, 0:_TILE],
                stationary=x_t[c][0:_P, 0:T],
                moving=weight_sb[0:_P, i0 : i0 + _TILE],
                accumulate=(c != 0),
            )

    for i_i in range(n_i512):
        i0 = i_i * _TILE
        nisa.tensor_copy(dst=out[0:T, i0 : i0 + _TILE], src=psums[i_i][0:T, 0:_TILE])


@nki.jit
def qwen3_32b_bf16_mlp_tkg(
    hidden: nl.ndarray,
    gate_w: nl.ndarray,
    up_w: nl.ndarray,
    down_w: nl.ndarray,
) -> nl.ndarray:
    """Compute the Qwen3-32B BF16 decode MLP for one tensor-parallel rank.

    The caller has already applied the post-attention RMSNorm to ``hidden``
    (matching the current BF16 model, which does NOT fuse the norm).

    Args:
        hidden: bf16 ``[T, H]`` activation, already normalized.
        gate_w: bf16 ``[H, I_pad]`` gate weight (natural layout, I padded).
        up_w: bf16 ``[H, I_pad]`` up weight (natural layout, I padded).
        down_w: bf16 ``[I_pad, H]`` down weight (natural layout, I padded).

    Returns:
        bf16 ``[T, H]`` MLP output in HBM.

    Example:
        >>> # traced through wrap_nki; not called directly
    """
    T, H = hidden.shape
    i_pad = gate_w.shape[1]
    assert T <= _P, (
        f"the intermediate is the stationary operand of the down projection, so "
        f"the token count must not exceed {_P}; got T={T}."
    )
    assert H % _P == 0, f"H ({H}) must be a multiple of {_P}."
    assert i_pad % _TILE == 0, f"I_pad ({i_pad}) must be a multiple of {_TILE}."
    assert up_w.shape == gate_w.shape, (
        f"gate_w {tuple(gate_w.shape)} and up_w {tuple(up_w.shape)} must match."
    )
    assert down_w.shape == (i_pad, H), (
        f"down_w must be [I_pad, H] = [{i_pad}, {H}], got {tuple(down_w.shape)}."
    )

    n_h = H // _P
    n_i512 = i_pad // _TILE
    n_i128 = i_pad // _P
    assert n_i512 <= _PSUM_BMAX, (
        f"gate/up needs {n_i512} PSUM banks (one per I512 tile) but only "
        f"{_PSUM_BMAX} exist."
    )

    # ---- LNC grid -----------------------------------------------------------
    # This draft supports only the single-program grid. A grid-2 build must add a
    # real cross-core reduce (or the I-sharded sendrecv the MXFP8 kernel uses);
    # the wrapper refuses LNC2 before reaching this assert.
    grid_ndim = nl.program_ndim()
    num_shards = 1
    if grid_ndim != 0:
        num_shards = nl.num_programs(axes=0)
    assert num_shards == 1, (
        f"qwen3_32b_bf16_mlp_tkg supports grid 1 only, got {num_shards} program(s). "
        f"Route LNC2 through the wrapper's torch fallback."
    )

    # ---- load the activation (already normalized) ---------------------------
    hidden_sb = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.sbuf, name="mlp_x")
    nisa.dma_copy(dst=hidden_sb, src=hidden)

    # Transpose each H chunk once for the gate/up projections.
    x_t = []
    for c in range(n_h):
        h0 = c * _P
        x_t.append(
            nl.ndarray((_P, T), dtype=hidden.dtype, buffer=nl.sbuf, name=f"mlp_x_t{c}")
        )
        scaled = nl.ndarray((T, _P), dtype=nl.float32, buffer=nl.sbuf, name=f"mlp_scaled{c}")
        x_t_ps = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.psum, name=f"mlp_x_t_ps{c}")
        nisa.tensor_copy(dst=scaled[0:T, 0:_P], src=hidden_sb[0:T, h0 : h0 + _P])
        nisa.nc_transpose(
            dst=x_t_ps[0:_P, 0:T],
            data=scaled[0:T, 0:_P],
            engine=nisa.tensor_engine,
        )
        nisa.tensor_copy(dst=x_t[c][0:_P, 0:T], src=x_t_ps[0:_P, 0:T])

    # ---- gate / up projections ----------------------------------------------
    gate_sb = nl.ndarray((T, i_pad), dtype=hidden.dtype, buffer=nl.sbuf, name="gate")
    up_sb = nl.ndarray((T, i_pad), dtype=hidden.dtype, buffer=nl.sbuf, name="up")
    _bf16_projection(x_t, gate_w, T, n_h, n_i512, i_pad, "gate", gate_sb)
    _bf16_projection(x_t, up_w, T, n_h, n_i512, i_pad, "up", up_sb)

    # SiLU(gate) * up. Both run in bf16, matching the BF16 decode path's width.
    nisa.activation(dst=gate_sb, op=nl.silu, data=gate_sb)
    act = nl.ndarray((T, i_pad), dtype=hidden.dtype, buffer=nl.sbuf, name="act")
    nisa.tensor_tensor(dst=act, data1=gate_sb, data2=up_sb, op=nl.multiply)

    # Transpose the intermediate for the down projection: act[T, I] -> act_t[I, T].
    act_t = []
    for i_i in range(n_i128):
        i0 = i_i * _P
        act_t.append(
            nl.ndarray((_P, T), dtype=hidden.dtype, buffer=nl.sbuf, name=f"mlp_act_t{i_i}")
        )
        scaled_act = nl.ndarray((T, _P), dtype=nl.float32, buffer=nl.sbuf, name=f"mlp_act_scaled{i_i}")
        act_t_ps = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.psum, name=f"mlp_act_t_ps{i_i}")
        nisa.tensor_copy(dst=scaled_act[0:T, 0:_P], src=act[0:T, i0 : i0 + _P])
        nisa.nc_transpose(
            dst=act_t_ps[0:_P, 0:T],
            data=scaled_act[0:T, 0:_P],
            engine=nisa.tensor_engine,
        )
        nisa.tensor_copy(dst=act_t[i_i][0:_P, 0:T], src=act_t_ps[0:_P, 0:T])

    # ---- down projection ----------------------------------------------------
    # out[T, H] = act[T, I] @ down_w[I, H]. Contract I on the partition axis in
    # 128-wide chunks; each chunk writes a disjoint H slice.
    out = nl.ndarray((T, H), dtype=hidden.dtype, buffer=nl.shared_hbm, name="mlp_out")
    down_w_sb = nl.ndarray((_P, _P), dtype=hidden.dtype, buffer=nl.sbuf, name="down_w_tile")
    down_psum = nl.ndarray((T, _P), dtype=nl.float32, buffer=nl.psum, name="down_psum")
    down_sb = nl.ndarray((T, _P), dtype=hidden.dtype, buffer=nl.sbuf, name="down_sb")
    for h_i in range(n_h):
        h0 = h_i * _P
        for i_i in range(n_i128):
            i0 = i_i * _P
            nisa.dma_copy(dst=down_w_sb, src=down_w[i0 : i0 + _P, h0 : h0 + _P])
            nisa.nc_matmul(
                dst=down_psum[0:T, 0:_P],
                stationary=act_t[i_i][0:_P, 0:T],
                moving=down_w_sb[0:_P, 0:_P],
                accumulate=(i_i != 0),
            )
        nisa.tensor_copy(dst=down_sb[0:T, 0:_P], src=down_psum[0:T, 0:_P])
        nisa.dma_copy(dst=out[0:T, h0 : h0 + _P], src=down_sb[0:T, 0:_P])

    return out
