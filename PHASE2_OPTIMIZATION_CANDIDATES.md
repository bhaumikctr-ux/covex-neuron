# Phase II/III — Qwen3-32B Ranked Optimization Candidates

Ranking philosophy: confirmed source-level inefficiencies first, then low-risk
fusions of existing kernel features, then items that only a benchmark can
validate. GEMMs and attention cores already run through nkilib NKI kernels and
are **not** proposed for rewrite; the candidates are fusion and memory-traffic
reductions, which is where the BF16 path in particular leaves value on the table.

Classification: **Confirmed** = visible in source, cost is structural;
**Potential** = inferred, needs benchmark to size; **Benchmark-first** = only a
measurement decides value.

---

## Ranked list

| # | Operation | Source (file → function) | Current | Proposed | Benefit | Difficulty | Risk | Class |
|---|---|---|---|---|---|---|---|---|
| 1 | Prefill GQA K/V expansion | `model/qwen3/model.py` → `Qwen3Attention.forward_prefill` | `k/v.repeat_interleave(num_key_value_groups)` (8× for 32B) before `NF.flash_attention` | Pass Q and K/V at their native head counts; let `attention_cte` native GQA handle the 8:1 ratio | ~8× less K/V traffic on the full-prefill flash path | Low | Low (numerics unchanged; kernel already supports GQA) | Confirmed |
| 2 | Fuse post-attention RMSNorm + residual add into MLP | `model/qwen3/model.py` → `Qwen3DecoderLayer.forward` / `Qwen3MLP.forward` | Norm + residual + `NF.mlp` as 3 graph ops, 2–3 `[T,H]` HBM round trips | `NF.mlp(..., norm_type=RMS_NORM, ln_w=..., fused_add_tensor=..., store_fused_add_result=True)` | 1–2 fewer `[T,H]` round trips/layer ×64; helps decode and prefill | Low | Low-medium (not gated by #3803; needs numerical gate) | Confirmed (kernel feature exists, unused) |
| 3 | Transpose BF16 LM head to `in_out` | `model/qwen3/model.py` → `Qwen3ForCausalLM.__init__` | `ColumnParallelLinear(...)` default layout → decode ends with a transpose | Add `weight_layout="in_out"` + shard dim 1 (as `model_mxfp8.py` already does) | ~1 ms decode tail reduction (measured on MXFP8: 1.5→0.33 ms) | Low | Low | Confirmed (already validated on the MXFP8 sibling) |
| 4 | In-kernel KV write for BF16 segmented prefill | `model/qwen3/model.py` → `Qwen3Attention.forward_prefill` | QKV kernel returns K/V → reshape → `index_put_` scatter | `NF.qkv_proj(..., use_block_kv=True, k_cache=..., v_cache=..., slot_mapping=...)` as MXFP8 does | Eliminates K/V materialization + scatter HBM round trip | Low-medium | Medium (BF16 4D cache reshape bridge already exists in `qkv.py`) | Confirmed (MXFP8 already uses it) |
| 5 | Validate and enable in-tree BF16 decode MLP | `model/qwen3/model.py` → `Qwen3MLP.forward` (`_QWEN3_INTREE_MLP_BF16`) | `NF.mlp` (nkilib TKG) | `NF.qwen3_intree_mlp_bf16` (kernel already written, off by default) | Decode MLP speedup (to be measured) | Low (enablement + gate) | Medium (numerical gate required) | Potential |
| 6 | Fuse BF16 **prefill** input RMSNorm into QKV kernel | `model/qwen3/model.py` → `Qwen3DecoderLayer.forward` / `Qwen3Attention.forward_prefill` | standalone `input_layernorm` then `NF.qkv_proj(norm_type=NO_NORM)` | `NF.qkv_proj(..., norm_type=RMS_NORM, norm_weights=input_layernorm.weight)` | 1 fewer `[T,H]` round trip on prefill | Low | Low-medium (#3803 was decode-only; gate prefill accuracy) | Potential |
| 7 | Re-attempt BF16 decode input-norm fusion (accuracy-gated) | `model/qwen3/model.py` → `Qwen3DecoderLayer.forward` | standalone norm before `NF.attention_decode(rmsnorm_X_enabled=False)` | `rmsnorm_X_enabled=True` + gamma/eps | 1 fewer decode round trip | Low (flag already exists) | **High** (previously regressed LongBench, #3803) | Potential (blocked on accuracy) |
| 8 | Decode attention PV-swap for d_head 128 | `functional/attention/attention_decode.py` → `_maybe_enable_pv_swap_mm2` | gate limits PV-swap to d_head 64 | `VLLM_NEURON_ATTN_PV_SWAP=1` admits d_head 128 (override already written) | decode attention matmul throughput | Low (env flag) | Medium (needs hardware validation) | Benchmark-first |
| 9 | Prefill O-proj layout transpose | `model/qwen3/model.py` → `Qwen3Attention.forward_prefill` | `attn_output.unsqueeze(0)` + layout bridge in `NF.o_proj` | keep kernel output layout, avoid bridge when possible | minor | Low | Low | Benchmark-first |

---

## Candidate details

### 1. Prefill GQA K/V expansion (highest-confidence fix)

`Qwen3Attention.forward_prefill`, non-segmented branch:

```python
k = k.repeat_interleave(self.num_key_value_groups, dim=0)   # 8x for 32B
v = v.repeat_interleave(self.num_key_value_groups, dim=0)
attn_output = NF.flash_attention(q.transpose(1,2), k.transpose(1,2), v, ...)
```

`NF.flash_attention` → nkilib `attention_cte` already documents native GQA:
"when batch_size_kv < batch_size (and batch_size % batch_size_kv == 0), the
kernel handles grouped-query attention natively without K/V replication." The
model materializes `[num_q_heads, T, 128]` K/V from `[num_kv_heads, T, 128]`
(8× for Qwen3-32B) before the call, throwing away the kernel's native support
and moving 8× the bytes through HBM.

Proposed: pass `q` at `num_attention_heads_per_rank` heads and `k`/`v` at
`num_key_value_heads_per_rank` heads, letting the kernel's `bs_kv < bs` path do
the grouping in SBUF. This removes the `repeat_interleave` plus the accompanying
`transpose` on K. Numerically identical; the kernel already implements the GQA
indexing.

Validation: three-way (HF vs torch fallback vs kernel) attention equivalence;
prefill latency / tokens-per-second on full (non-segmented) prefill.

### 2. Fuse post-attention RMSNorm + residual into MLP

The nkilib MLP kernel behind `NF.mlp` supports `norm_type=RMS_NORM`, `ln_w`,
`fused_add_tensor` and `store_fused_add_result`, but the BF16 layer applies
`post_attention_layernorm` in torch and does not pass a residual. Fusing removes
two `[T,H]` HBM round trips per layer per step (the norm's write/read and the
residual add) and moves the norm onto the tensor/vector units in the MLP launch.

This is **not** gated by #3803 (that regression was specifically the *decode
input* norm → attention megakernel fusion). It is the single highest-value,
lowest-risk fusion still available on the BF16 path.

Validation: LongBench BF16 gate + kernel-vs-torch RMSNorm/MLP equivalence.

### 3. Transpose BF16 LM head

`model_mxfp8.py` stores the LM head `weight_layout="in_out"` to drop the
~1.5 ms decode tail transpose (PR #3716, measured 1.5 → 0.33 ms on TRN3 FP8-KV
bs16). The BF16 `model.py` still uses the default layout. Applying the same
`in_out` layout + shard dim 1 is a small, already-validated change for BF16
decode latency.

### 4. In-kernel KV write for BF16 segmented prefill

The MXFP8 prefill already calls `NF.qkv_proj(..., use_block_kv=True)` to write
K/V into the paged cache inside the QKV kernel, avoiding materializing K/V and
scattering on the host. The BF16 path still returns K/V, reshapes, and does
`index_put_`. The `qkv.py` wrapper already contains the 4D↔3D cache reshape
bridge and in-kernel write support for BF16, so enabling it in the BF16 model's
segmented branch is mostly wiring. Decode's external write is a separate,
deliberate safety decision (§7 of the execution report) and is **not** changed.

### 5–7. RMSNorm fusion variants (three separate decisions)

- **(5) In-tree BF16 decode MLP**: already implemented in
  `_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py`; off by default pending hardware
  validation. This is enablement + benchmark, not new kernel work.
- **(6) Prefill input-norm → QKV**: `NF.qkv_proj` supports `norm_type=RMS_NORM`;
  `#3803` was decode-only, so prefill fusion is a distinct, lower-risk candidate.
- **(7) Decode input-norm → megakernel**: explicitly tried (#3803) and reverted
  on BF16 LongBench accuracy. Keep it ranked only because it is the largest
  remaining decode fusion; any re-attempt must be gated on the BF16 LongBench
  test first. Treat as **blocked** until an accuracy-preserving spelling is found.

---

## What should NOT be done (per constraints)

- Do **not** rewrite the QKV/attention/MLP GEMMs: they already run nkilib NKI
  kernels and are compiler/hardware-library optimized.
- Do **not** duplicate the in-tree MXFP8 decode MLP or the SP a2a kernels — they
  already exist and are on.
- Do **not** re-enable BF16 decode input-norm fusion without the LongBench gate.
- Do **not** change BF16 decode KV write to in-kernel (cross-core overlap safety).

## Suggested execution order

1. **#1** (prefill GQA) — smallest, self-contained, clear win.
2. **#3** (LM head transpose) — already validated on sibling path.
3. **#2** (post-norm + residual → MLP) — largest fusion win, low risk.
4. **#6** (prefill input-norm → QKV) — after #2 proves the norm-fusion gate.
5. **#4** (in-kernel KV write) — after #1/#6, mirroring MXFP8.
6. **#5** (enable BF16 decode MLP) — enablement, benchmark.
7. **#8**, **#9** — only if profiling shows the specific op matters.
8. **#7** — only if an accuracy-preserving fused spelling is found.

Each candidate must be validated independently (three-way numerical equivalence,
then kernel-level and end-to-end latency/throughput benchmarks) before moving on.
