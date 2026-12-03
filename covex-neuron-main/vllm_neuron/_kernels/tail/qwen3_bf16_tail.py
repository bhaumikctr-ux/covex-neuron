# SPDX-License-Identifier: Apache-2.0
"""Qwen3-32B BF16 fused final-RMSNorm + LM-head (decode tail) NKI kernel.

Fuses the two end-of-step operations the dense Qwen3 BF16 path runs as separate
torch dispatches::

    z = final RMSNorm(hidden)     # torch Qwen3RMSNorm
    logits = lm_head(z)           # ColumnParallelLinear (F.linear / matmul)

into ONE launch that RMSNorms ``hidden`` in SBUF and immediately multiplies it
against this rank's lm_head shard, deleting the ``[T, H]`` round trip between the
norm and the GEMM.

GEMM orientation
----------------
``nisa.nc_matmul`` contracts the PARTITION axis (axis 0, max 128) of both
operands. The activation is therefore transposed on-chip, one 128-wide hidden
chunk at a time, into ``[H_chunk, T]`` SBUF and used as the *stationary*
operand; the lm_head weight arrives pre-transposed as ``[H, V_pad]`` and is
streamed from HBM into ``[H_chunk, V_chunk]`` SBUF as the *moving* operand.
The result lands ``[T, V_chunk]`` (stationary free x moving free), which is
exactly the ``[T, V]`` logits layout the processor/sampler expects -- no
trailing HBM transpose.

``V_pad`` is the vocab shard padded to a 128 multiple; the wrapper pads the
weight on the V axis and slices the padding off the returned logits.

NOTE: The BF16 ``nc_matmul`` tiling and PSUM bank reuse must still be validated
on Neuron before this kernel is enabled by default. It is gated behind
``VLLM_NEURON_QWEN3_BF16_TAIL`` (off by default) and, like the GPT-OSS tail,
targets a single program (grid 1), so the wrapper only admits LNC1 decode.
"""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import div_ceil

from vllm_neuron._kernels.norm.qwen3_bf16_rmsnorm import (
    _load_gamma_broadcast,
    _rmsnorm_tile,
)

_P = 128
_H_TILE_SIZE = 1536

__all__ = ["qwen3_bf16_tail"]


@nki.jit
def qwen3_bf16_tail(
    hidden: nl.ndarray,
    gamma: nl.ndarray,
    lm_head_w: nl.ndarray,
    eps: float = 1e-6,
) -> nl.ndarray:
    """``logits = rmsnorm(hidden) @ lm_head_w`` for one tensor-parallel rank.

    Args:
        hidden: bf16 HBM ``[T, H]`` hidden states, BEFORE the final RMSNorm.
            ``T <= 128`` (decode).
        gamma: bf16 HBM ``[1, H]`` final RMSNorm weight, natural H order.
        lm_head_w: bf16 HBM ``[H, V_pad]`` this rank's lm_head shard in ``in_out``
            layout (``[hidden, vocab/tp]``), padded on the vocab dim to a 128
            multiple. The functional wrapper transposes the model's ``out_in``
            ``[V, H]`` shard into this layout once at capture time.
        eps: RMSNorm epsilon.

    Returns:
        bf16 HBM ``[T, V_pad]`` per-rank logits (the wrapper slices the V padding).
    """
    T, H = hidden.shape
    v_pad = lm_head_w.shape[1]
    assert T > 0, "decode tail takes T > 0."
    assert T <= _P, f"decode tail takes T <= {_P}, got T={T}."
    assert H % _P == 0, f"hidden {H} must be a multiple of {_P}."
    assert lm_head_w.shape[0] == H, (
        f"lm_head_w must be [H, V_pad] (in_out), got {tuple(lm_head_w.shape)} "
        f"for H={H}."
    )
    assert v_pad % _P == 0, f"lm_head_w vocab dim {v_pad} must be a multiple of {_P}."

    # This kernel writes one [T, V_pad] output from a single program; a multi-grid
    # launch would race on the shared output buffer. The wrapper already gates
    # LNC1, but pin the contract here too so a direct multi-grid invocation fails
    # loudly instead of producing garbage.
    grid_ndim = nl.program_ndim()
    num_shards = 1
    if grid_ndim != 0:
        num_shards = nl.num_programs(axes=0)
    assert num_shards == 1, (
        f"qwen3_bf16_tail supports grid 1 only, got {num_shards} program(s)."
    )

    h_tile_size = min(H, _H_TILE_SIZE)
    num_h_tiles = div_ceil(H, h_tile_size)
    num_h_chunks = H // _P
    num_v_chunks = v_pad // _P

    # Load the full decode activation (T <= 128) into SBUF and RMSNorm it.
    hidden_sb = nl.ndarray((_P, H), dtype=hidden.dtype, buffer=nl.sbuf, name="tail_x")
    nisa.dma_copy(dst=hidden_sb[0:T, 0:H], src=hidden[0:T, 0:H])

    gamma_sb = _load_gamma_broadcast(gamma, H)
    eps_bias = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf, name="eps_bias")
    nisa.memset(eps_bias, value=eps)
    normed = _rmsnorm_tile(hidden_sb, gamma_sb, eps_bias, H, T, h_tile_size, num_h_tiles)

    # Transpose every hidden chunk once: normed[T, H] -> act_t[c][128, T].
    # nc_matmul contracts the partition axis, so H must sit on the partition dim
    # of both operands; the activation transpose puts it there on-chip.
    act_t = []
    for c in range(num_h_chunks):
        h0 = c * _P
        act_t.append(
            nl.ndarray((_P, T), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"tail_act_t{c}")
        )
        scaled = nl.ndarray((T, _P), dtype=nl.float32, buffer=nl.sbuf, name=f"tail_scaled{c}")
        act_t_ps = nl.ndarray((_P, T), dtype=nl.float32, buffer=nl.psum, name=f"tail_act_t_ps{c}")
        # Widen bf16 -> fp32 before the transpose, mirroring the GPT-OSS tail.
        nisa.tensor_copy(dst=scaled[0:T, 0:_P], src=normed[0:T, h0 : h0 + _P])
        nisa.nc_transpose(
            dst=act_t_ps[0:_P, 0:T],
            data=scaled[0:T, 0:_P],
            engine=nisa.tensor_engine,
        )
        nisa.tensor_copy(dst=act_t[c][0:_P, 0:T], src=act_t_ps[0:_P, 0:T])

    # logits[t, v] = sum_h lm_head_w[h, v] * normed[t, h].
    logits = nl.ndarray((T, v_pad), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="logits")
    weight_sb = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf, name="lm_head_tile")
    for v_i in range(num_v_chunks):
        v0 = v_i * _P
        acc_ps = nl.ndarray((T, _P), dtype=nl.float32, buffer=nl.psum, name=f"logits_ps{v_i}")
        for c in range(num_h_chunks):
            h0 = c * _P
            # nc_matmul operands must live in SBUF; stream this weight tile in.
            nisa.dma_copy(dst=weight_sb, src=lm_head_w[h0 : h0 + _P, v0 : v0 + _P])
            nisa.nc_matmul(
                dst=acc_ps[0:T, 0:_P],
                stationary=act_t[c][0:_P, 0:T],
                moving=weight_sb[0:_P, 0:_P],
                accumulate=(c != 0),
            )
        acc_sb = nl.ndarray((T, _P), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"logits_sb{v_i}")
        nisa.tensor_copy(dst=acc_sb, src=acc_ps)
        nisa.dma_copy(dst=logits[0:T, v0 : v0 + _P], src=acc_sb)
    return logits
