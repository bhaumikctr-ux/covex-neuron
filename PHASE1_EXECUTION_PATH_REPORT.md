# Phase I — Qwen3-32B on Trainium2: Execution-Path Report

Authoritative source: `covex-neuron-main/` (the company fork). The root-level
`qwen3.py` is the upstream vLLM reference and the root-level `config(2).json` is
the provided checkpoint config; neither is imported at runtime.

---

## 1. Model configuration (from `config(2).json`)

| Field | Value |
|---|---|
| architecture | `Qwen3ForCausalLM` |
| hidden_size | 5120 |
| num_hidden_layers | 64 |
| num_attention_heads | 64 |
| num_key_value_heads | 8 (GQA 8:1) |
| head_dim | 128 |
| intermediate_size | 25600 |
| vocab_size | 151936 |
| hidden_act | silu |
| rms_norm_eps | 1e-6 |
| rope_theta | 1_000_000 |
| attention_bias | false |
| tie_word_embeddings | false |
| torch_dtype | bfloat16 |
| quantization_config | absent (BF16 checkpoint) |
| sliding_window / use_sliding_window | null / false |

Qwen3 applies a **per-head RMSNorm to Q and K before RoPE** (`qk_norm`); this is
the architectural difference from Llama and is threaded through every attention
kernel as `qk_norm_pre_rope_*`.

---

## 2. Which Qwen3 model is actually imported

1. Plugin discovery runs `vllm_neuron/__init__.py::register()`, which returns the
   Neuron platform class (`vllm_neuron/backend.py`).
2. The model registry `vllm_neuron/model/registry.py::get_models()` maps the HF
   architecture name `"Qwen3ForCausalLM"` to
   `vllm_neuron.model.qwen3.factory.Qwen3ForCausalLM` — the **factory**, not the
   upstream-style root `qwen3.py`.
3. `factory.Qwen3ForCausalLM._select_implementation()` chooses the concrete class:

| Condition | Class |
|---|---|
| `neuron_config.quantization == "mxfp8"` or checkpoint scheme is MXFP8 per-token/channel | `model_mxfp8.Qwen3ForCausalLMMxfp8` |
| checkpoint scheme is FP8 static per-tensor | `model_static_fp8.Qwen3ForCausalLMStaticFp8` |
| otherwise (this checkpoint) | `model.Qwen3ForCausalLM` (BF16) |

For the provided checkpoint (no `quantization_config`, bf16), **the runtime model
is `vllm_neuron/model/qwen3/model.py::Qwen3ForCausalLM`** and its attention is
`Qwen3Attention`, MLP is `Qwen3MLP`, layers are `Qwen3DecoderLayer`.

The root `qwen3.py` imports `vllm.model_executor.layers.*` (upstream vLLM stack)
and is the reference only — it is not on the Neuron execution path.

---

## 3. End-to-end path

```
HF safetensors weights
  → SafetensorsCheckpoint.load_sharded_pipelined (TP-sharded, per-parameter
    weight loaders: fused_qkv_weight_loader, sharding_weight_loader, MX packers)
  → model instantiation (VocabDimShardedEmbedding → 64×Qwen3DecoderLayer → norm
    → ColumnParallelLinear lm_head)
  → vLLM Neuron model runner (native route, Model Runner V2 by default for dense
    generate models)
  → torch.compile traces the model forward; NKI kernels enter the FX graph as
    HOPs via libtorch_neuronx_lite.nki.nki_hop.wrap_nki
  → libtorch_neuronx_lite backend (neuron_libtorch_graph_capture / native
    backend) lowers FX → HLO → NEFF (cached under ~/.cache/vllm/neuron/compile_cache)
  → Neuron Runtime executes the NEFF on Trainium2
```

Decode is compiled per **batch bucket** (powers of two) and prefill per
**sequence-length bucket**; each bucket is a separate NEFF. The runner-selection
policy is `vllm_neuron/vllm/model_runner_v2_policy.py` (dense generate models
select V2 unless a listed feature is unsupported).

---

## 4. BF16 decoder layer — the default execution path

`Qwen3DecoderLayer.forward` (model.py):

```
residual = hidden_states
hidden_states = input_layernorm(hidden_states)          # STANDALONE torch RMSNorm
hidden_states = self_attn(hidden_states, ...)            # dispatch prefill/decode
hidden_states = residual + hidden_states
residual = hidden_states
hidden_states = post_attention_layernorm(hidden_states)  # STANDALONE torch RMSNorm
hidden_states = mlp(hidden_states, is_prefill=...)       # NF.mlp (NKI)
hidden_states = residual + hidden_states
```

Pre/decode split: `attn_metadata["layers.N.self_attn"]["max_query_len"] <=
decode_token_threshold` → decode, else prefill.

### 4.1 Attention prefill (`Qwen3Attention.forward_prefill`)

1. **`NF.qkv_proj`** (`functional/attention/qkv.py`) — nkilib `qkv` kernel with
   fused **QK-norm before RoPE** and **RoPE**, all inside one kernel. Returns the
   fused QKV tensor.
2. Split into q/k/v; `view(...).transpose(0,1)` → `[Nh, T, Dh]` per-head layout.
3. **KV-cache write**: `paged_slot_indices` + `torch.index_put_` scatter into the
   4D paged cache `[num_blocks, num_kv_heads, block_size, d_head]`. This is a
   host-side scatter, **not** the kernel's in-kernel write.
4. Attention:
   - segmented prefill (`kv_segment_size` set): `NF.segmented_attention`
     (`functional/attention/attention_segmented_cte.py` → nkilib
     `attention_segmented_cte` / `attention_kv_parallel_segmented_cte`), native
     GQA via block tables.
   - full prefill (no segment): **K/V are expanded 8× with
     `repeat_interleave(num_key_value_groups)`** before `NF.flash_attention`
     (`functional/attention/attention_cte.py` → nkilib `attention_cte`).
5. **`NF.o_proj`** (`functional/attention/o_proj.py` → nkilib
   `output_projection_cte`).
6. SP reduce-scatter when `world_size > 1`.

### 4.2 Attention decode (`Qwen3Attention.forward_decode`)

- One fused megakernel **`NF.attention_decode`**
  (`functional/attention/attention_decode.py` → nkilib
  `attention_block_tkg`) performing: QKV projection → QK-norm before RoPE →
  RoPE → attention against the paged KV cache → output projection, in a single
  launch.
- `rmsnorm_X_enabled=False` for BF16 — the input RMSNorm is **intentionally not
  fused** (see §6.1).
- KV-cache write is **external** (`scatter_new_kv` for `nkh>1`, manual
  `index_put_` for `nkh==1`); BF16 in-kernel decode write is deliberately avoided
  because the cache read range overlaps the write slot without cross-core sync.
- TP all-reduce at the end.

### 4.3 MLP (`Qwen3MLP.forward`)

- Prefill: `all_gather` (SP) → **`NF.mlp`** (`functional/mlp.py` → nkilib `mlp`
  CTE) → `reduce_scatter`.
- Decode: **`NF.mlp`** (nkilib `mlp` TKG), or the in-tree
  **`NF.qwen3_intree_mlp_bf16`** when `VLLM_NEURON_QWEN3_INTREE_MLP_BF16=1`
  (default **off**). Then `all_reduce`.
- The nkilib MLP fuses gate/up/down + SiLU; it **also supports** fused
  RMSNorm (`norm_type=RMS_NORM` + `ln_w`) and fused residual add
  (`fused_add_tensor`), but the BF16 model layer currently applies the norm
  outside and does not use these.

### 4.4 Normalization (`Qwen3RMSNorm.forward`)

Torch eager: cast to fp32 → `pow(2).mean(-1)` → `rsqrt` → multiply gamma →
cast back to bf16. Two such norms run per layer, unfused, on the BF16 path.

---

## 5. MXFP8 path (the kernel-enabled POC)

`model_mxfp8.py` is selected only for MXFP8 compressed-tensors checkpoints (or
`neuron_config.quantization="mxfp8"`). It is the most-fused implementation and
shows the company's current kernel strategy:

- **Decode attention**: `NF.attention_decode` with `QuantizationType.MX`,
  `is_h_transposed_by_4=True`, **fused input RMSNorm** (`rmsnorm_X_enabled`),
  in-kernel mask generation (`pos_ids`), and packed-FP8 KV support.
- **Decode MLP**: in-tree kernel
  `_kernels/mlp/qwen3_32b_mxfp8_mlp_tkg.py` (default **on**, eligible TP 8/16/32),
  with optional fused post-attention RMSNorm (declined at token counts 2,4 due to
  a compiler `NCC_ILSA901` defect).
- **Sequence-parallel decode (LNC1)**: fused a2a kernels
  `_kernels/qwen3_32b_sp/qwen3_32b_sp_norm_attn.py` and
  `_kernels/qwen3_32b_sp/qwen3_32b_sp_norm_mlp.py` fuse norm + quant +
  token all-gather + MLP/attention, removing the HBM all-gather boundary.
- **Prefill**: ROW-packed MX activations, segmented attention with **in-kernel KV
  cache write** (`use_block_kv=True`).
- **LM head**: stored transposed (`weight_layout="in_out"`) so decode uses
  `matmul` without the trailing transpose (measured 1.5 ms → 0.33 ms on TRN3).

---

## 6. Dispatch and kernel inventory

### 6.1 Functional dispatch pattern

Every `NF.*` op follows the same shape:

```
can_run_kernel(inputs)  and  _can_use_kernel(...)
  → wrap_nki(<nki/nkilib kernel>)[...]  (NKI on NeuronCore)
  → _torch_*_impl(...)                   (PyTorch fallback)
```

`can_run_kernel` returns False in CPU mode, when
`VLLM_NEURON_DISABLE_NKI_KERNELS=1`, or for CPU tensors.

### 6.2 Operations used by Qwen3-32B

| Operation | Prefill impl | Decode impl | Kernel source |
|---|---|---|---|
| QKV proj + QK-norm + RoPE | `NF.qkv_proj` | (inside megakernel) | `nkilib.core.qkv.qkv` |
| Attention | `NF.flash_attention` / `NF.segmented_attention` | (inside megakernel) | `nkilib.core.attention.attention_cte` / `attention_segmented_cte` / `attention_kv_parallel_segmented_cte` |
| Decode megakernel | — | `NF.attention_decode` | `nkilib.experimental.transformer.attention_block_tkg` |
| O projection | `NF.o_proj` | (inside megakernel) | `nkilib.core.output_projection.output_projection_cte` |
| MLP | `NF.mlp` (CTE) | `NF.mlp` (TKG) / `NF.qwen3_intree_mlp_bf16` | `nkilib.core.mlp.mlp` / `_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py` |
| RMSNorm | `Qwen3RMSNorm` (torch) | `Qwen3RMSNorm` (torch) | — |
| KV-cache write | `index_put_` scatter | `scatter_new_kv` / `index_put_` | — (MXFP8 uses in-kernel write) |
| Decode attention mask | — | `NF.gen_attention_decode_mask` | `functional/attention/attention_decode_mask.py` |

### 6.3 Existing in-tree kernels (`vllm_neuron/_kernels/`)

| File | Kernel | State |
|---|---|---|
| `mlp/qwen3_32b_mxfp8_mlp_tkg.py` | Qwen3-32B MXFP8 decode MLP | **on** (TP 8/16/32) |
| `mlp/qwen3_32b_bf16_mlp_tkg.py` | Qwen3-32B BF16 decode MLP | **off** (`VLLM_NEURON_QWEN3_INTREE_MLP_BF16`) |
| `mlp/qwen3_32b_mxfp8_mlp_tkg_torch.py` | torch reference for the MXFP8 MLP | reference |
| `norm/qwen3_32b_mxfp8_rmsnorm_quant_tkg.py` | RMSNorm + MX quantize (TKG) | used by MXFP8 |
| `qwen3_32b_sp/qwen3_32b_sp_norm_attn.py` | SP fused norm+attention (a2a) | on (LNC1 SP decode) |
| `qwen3_32b_sp/qwen3_32b_sp_norm_mlp.py` | SP fused norm+quant+gather+MLP (a2a) | on (LNC1 SP decode) |
| `qwen3_32b_sp/qwen3_32b_sp_prologue.py` | SP prologue helpers | on |
| `qwen3_32b_sp/qwen3_32b_qkv_tkg_projection_mxfp_preloaded.py` | SP QKV MX preloaded | on |
| `glm_5_3/rmsnorm_residual_prefill.py` | GLM-5.3 RMSNorm residual prefill | not Qwen3 |

---

## 7. Key correctness constraints recorded in the source

- **#3803** — fusing the BF16 **input** RMSNorm into the decode megakernel
  regressed Qwen3-32B BF16 LongBench (0.363 vs 0.378 gate), so the BF16 input
  norm stays standalone. The MXFP8 path keeps the fusion. Any re-attempt must be
  gated on BF16 LongBench.
- **BF16 decode KV write stays external** — in-kernel write has an unsynchronized
  cross-core read/write overlap on the cache slots being read.
- `_ILSA901_TOKEN_COUNTS = (2, 4)` — neuronx-cc cannot compile the *fused* MXFP8
  decode MLP at T=2,4; the model falls back to un-fused at those counts.
- Qwen3-32B dense runs the MXFP8 in-tree MLP only at TP 8/16/32 (PSUM bank and
  MX group constraints); TP4 is deliberately excluded.

---

## 8. Summary of the hot path

- **BF16 prefill**: QKV kernel → torch K/V scatter → flash/segmented attention →
  O-proj kernel → torch RMSNorm → nkilib MLP. Two torch RMSNorms, one torch
  K/V scatter, and (full prefill) an 8× K/V `repeat_interleave` are the main
  non-fused/memory-movement points.
- **BF16 decode**: standalone input RMSNorm → fused attention megakernel
  (QKV+QK-norm+RoPE+attn+O-proj) → external KV scatter → standalone
  post-attention RMSNorm → nkilib MLP. The two standalone RMSNorms and the
  external KV scatter are the remaining per-step non-fused points.
- **MXFP8 decode**: the most fused — input norm in the megakernel, in-tree MLP
  with fused post-norm (except T=2,4), packed FP8 KV, transposed LM head, and
  SP a2a kernels at LNC1.
