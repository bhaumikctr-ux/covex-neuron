# Qwen3-32B on Trainium2 — Optimization Report

This report covers the analysis and code changes made to the `covex-neuron`
fork for Qwen3-32B inference optimization. It is organized as:

1. File-by-file change log (what changed, why)
2. Motivation behind the actions
3. Two kernel walkthroughs (one easy, one difficult) with memory transfers and
   where the speedup occurs
4. Expected speedup estimates
5. Known limitations, validation plan, and next steps

---

## 1. File-by-file change log

### 1.1 Analysis deliverables (new, non-code)

| File | Purpose |
|---|---|
| `PHASE1_EXECUTION_PATH_REPORT.md` | Map of Qwen3-32B inference from checkpoint loading through Trainium execution; identifies the actual runtime model, dispatch pattern, and kernel inventory. |
| `PHASE2_OPTIMIZATION_CANDIDATES.md` | Ranked list of optimization candidates with source locations, classification (confirmed / potential / benchmark-first), and risk. |

These are the "understand first" artifacts the project brief required before any
kernel work.

### 1.2 Environment-flag plumbing

| File | Change | Purpose |
|---|---|---|
| `covex-neuron-main/vllm_neuron/envs.py` | Added 6 `VLLM_NEURON_QWEN3_*` flags (type block + `environment_variables` table) | Every optimization is A/B-toggled independently and defaults **off**, matching the repo's existing convention. |

Flags added:

| Flag | Controls |
|---|---|
| `VLLM_NEURON_QWEN3_PREFILL_NATIVE_GQA` | Use nkilib `attention_cte` native GQA instead of eager 8× `repeat_interleave` |
| `VLLM_NEURON_QWEN3_FUSE_POST_NORM_MLP` | Fuse post-attention RMSNorm into the nkilib MLP kernel |
| `VLLM_NEURON_QWEN3_LM_HEAD_IN_OUT` | Store the BF16 LM head transposed (`[in, out]`) |
| `VLLM_NEURON_QWEN3_BF16_RMSNORM` | Plain RMSNorm NKI kernel (K1) |
| `VLLM_NEURON_QWEN3_BF16_RMSNORM_RESIDUAL` | Fused residual-add + RMSNorm NKI kernel (K3) |
| `VLLM_NEURON_QWEN3_BF16_TAIL` | Fused final-RMSNorm + LM-head NKI kernel (K2) |

### 1.3 Model integration

| File | Change | Purpose |
|---|---|---|
| `covex-neuron-main/vllm_neuron/model/qwen3/model.py` | Flag constants; `Qwen3RMSNorm.forward` dispatch to K1; decoder-layer post-attention dispatch to K3; final-norm skip + tail call to K2; plus the earlier native-GQA / post-norm-MLP / LM-head `in_out` wiring | Route the BF16 execution path through the new kernels only when their flags are set; keep the original path unchanged when flags are off. |

### 1.4 New NKI kernels

| File | Kernel | Purpose |
|---|---|---|
| `covex-neuron-main/vllm_neuron/_kernels/norm/qwen3_bf16_rmsnorm.py` | `qwen3_bf16_rmsnorm` | **K1** — plain RMSNorm in natural `[T, H]` bf16 layout |
| `covex-neuron-main/vllm_neuron/_kernels/norm/qwen3_bf16_rmsnorm_residual.py` | `qwen3_bf16_rmsnorm_residual` | **K3** — residual-add + RMSNorm (post-attention boundary) |
| `covex-neuron-main/vllm_neuron/_kernels/tail/__init__.py` | (package) | Marks the new `_kernels/tail` package |
| `covex-neuron-main/vllm_neuron/_kernels/tail/qwen3_bf16_tail.py` | `qwen3_bf16_tail` | **K2** — final RMSNorm + LM-head GEMM (decode tail) |

### 1.5 Functional wrappers and exports

| File | Change | Purpose |
|---|---|---|
| `covex-neuron-main/vllm_neuron/functional/qwen3_bf16_norm.py` | New — wraps K1/K3 with `wrap_nki` + torch fallbacks | Model code calls `NF.qwen3_bf16_rmsnorm` / `NF.qwen3_bf16_rmsnorm_residual`, mirroring every other `NF.*` dispatcher. |
| `covex-neuron-main/vllm_neuron/functional/qwen3_bf16_tail.py` | New — wraps K2 with `wrap_nki` + torch fallback + vocab padding | Model code calls `NF.qwen3_bf16_tail`. |
| `covex-neuron-main/vllm_neuron/functional/__init__.py` | Exported the three new functions | Makes them reachable as `NF.*`. |

### 1.6 Verification scripts (new, non-production)

| File | Purpose |
|---|---|
| `verify_qwen3_optimizations.py` | Pure-torch semantics checks for the three earlier (re-gated) optimizations. |
| `verify_qwen3_new_kernels.py` | Pure-torch reference-math checks for K1, K3, K2 — pins the exact math the kernels must reproduce. |

> Note: these scripts could not be executed in this environment (`torch`/`nki`/
> `nkilib` are not installed). They are syntax-checked (`py_compile`) and serve
> as the ground-truth reference for the on-device three-way comparison.

---

## 2. Motivation behind the actions

### 2.1 Why the analysis came first

The project brief is explicit: *"Do not immediately start writing NKI kernels…
establish the actual execution path first."* The first deliverable (`PHASE1_*`)
answered the load-bearing question: **which Qwen3 model actually runs, and where
does each operation dispatch?**

The answer shaped everything after it:

- The root `qwen3.py` is the **upstream vLLM reference**, not the runtime model.
- The registry maps `Qwen3ForCausalLM` to the factory, which for this checkpoint
  (no `quantization_config`, bf16) selects `model/qwen3/model.py::Qwen3ForCausalLM`.
- Every heavy op (`qkv_proj`, `flash_attention`, `segmented_attention`,
  `attention_decode`, `mlp`, `o_proj`) dispatches through
  `vllm_neuron.functional` to an **nkilib NKI kernel** when `can_run_kernel` is
  true, otherwise to a torch fallback.
- The MXFP8 path (`model_mxfp8.py`) is the most-fused implementation and already
  has in-tree kernels for the decode MLP and sequence-parallel boundaries.

This meant the GEMM/attention cores were **not** the right place to write new
kernels — they already run optimized nkilib kernels, and the brief's constraint
#6 forbids rewriting them without evidence. The real gaps were in **fusion and
memory traffic**, concentrated on the BF16 path's RMSNorm-adjacent sites.

### 2.2 Why the three earlier changes were "re-gating", not new kernels

The first round of work surfaced three wins that turned out to be *existing*
kernel features the BF16 path simply wasn't using:

1. **Prefill native GQA** — nkilib `attention_cte` already supports GQA; the
   model was materializing K/V at 8× the KV-head count before the call.
2. **Post-norm → MLP fusion** — nkilib `mlp` already accepts `norm_type=RMS_NORM`.
3. **LM-head `in_out`** — the `ColumnParallelLinear` layer already supports the
   transposed layout (the MXFP8 sibling uses it).

These were wired behind flags, but they are **not** new NKI kernels. That is the
correct engineering call: writing new kernels for these would duplicate existing
functionality, violating the brief's constraint #5.

### 2.3 Why the three new kernels target the BF16 RMSNorm/tail sites

After the re-gating work, the remaining genuinely-new opportunities were the
three places where the BF16 path still runs **plain torch ops** with no existing
kernel:

1. The per-layer **input RMSNorm** (torch `Qwen3RMSNorm`) — blocked from the
   attention megakernel by the #3803 accuracy regression, so it stays standalone
   but can still become a standalone *kernel*.
2. The per-layer **post-attention residual-add + RMSNorm** — a separable
   `[T, H]` round trip.
3. The **final RMSNorm + LM-head** decode tail — GPT-OSS has a fused tail
   kernel, Qwen3-dense does not.

These are new: no in-tree kernel implements any of them. They are also the
lowest-risk kind of kernel (elementwise + reduce + one GEMM), which matters
because every one of them defaults off and needs hardware validation.

---

## 3. Two kernel walkthroughs

### 3.1 The EASY kernel — K1: standalone BF16 RMSNorm

**File:** `_kernels/norm/qwen3_bf16_rmsnorm.py`

#### What was being optimized and why

The original operation is `Qwen3RMSNorm.forward` in `model/qwen3/model.py`:

```python
input_dtype = hidden_states.dtype
hidden_states = hidden_states.to(torch.float32)          # (a) cast
variance = hidden_states.pow(2).mean(-1, keepdim=True)   # (b) square + reduce
hidden_states = hidden_states * torch.rsqrt(variance + eps)  # (c) normalize
return (self.weight * hidden_states).to(input_dtype)     # (d) gamma + cast back
```

RMSNorm is **memory-bound, not compute-bound**. For `[T, H]` with `H = 5120`,
the elementwise math is trivial; what costs is moving `[T, H]` tensors between
HBM and the compute units once per line (a)–(d).

#### Step-by-step process and memory transfers

The torch path performs these HBM round trips of the activation:

| Step | Read from HBM | Write to HBM |
|---|---|---|
| (a) cast to fp32 | `[T,H]` bf16 (2 bytes/elem) | `[T,H]` fp32 (4 bytes/elem) |
| (b) square + reduce | `[T,H]` fp32 | `[T,1]` variance |
| (c) normalize | `[T,H]` fp32 | `[T,H]` fp32 |
| (d) gamma + cast back | `[T,H]` fp32 + `[1,H]` gamma | `[T,H]` bf16 |

Between each torch op, the intermediate `[T,H]` tensor is written to HBM and
read back. That is roughly **4 writes + 4 reads** of the full activation, with
the fp32 intermediates carrying **2× the bytes** of the bf16 input/output.

The kernel restructures this to:

```
load  [T,H] bf16      → SBUF        (1 read, HBM → SBUF)
square in fp32         → SBUF        (on-chip, no HBM)
reduce over H          → PSUM/SBUF   (on-chip)
rsqrt(mean + eps)      → SBUF        (on-chip)
x * rsqrt * gamma      → SBUF        (on-chip)
store [T,H] bf16       → HBM         (1 write, SBUF → HBM)
```

The fp32 intermediates live entirely in **SBUF/PSUM**. The gamma is broadcast
once to `[128, H]` in SBUF (a PE outer-product with an all-ones vector), so it
is also not re-read per token tile.

**Where the speedup occurs:** the elimination of the fp32 `[T,H]` HBM round
trips in steps (a), (c), and (d), and the elimination of the separate gamma
read. The only HBM traffic left is one bf16 read and one bf16 write of the
activation. On decode, the win is partly bytes and partly **launch overhead**
(one kernel launch instead of ~4 torch ops).

#### Rough expected speedup

- **On the norm op itself:** 2–3× is plausible (memory-bound op, ~4× fewer
  activation bytes, fewer launches). This is the *easy* win to validate.
- **End-to-end decode:** small — the norm is a few percent of layer time, and
  the layer stack is dominated by attention + MLP. Expect **low single-digit
  percent** at best, and it may be within noise. This is why K1 alone is not the
  headline optimization; it is the *enabler* for K3 and K2.

---

### 3.2 The DIFFICULT kernel — K2: fused final-RMSNorm + LM-head tail

**File:** `_kernels/tail/qwen3_bf16_tail.py`

#### What was being optimized and why

The original decode tail in `Qwen3ForCausalLM.forward` is two dispatches:

```python
hidden_states = self.model.norm(hidden_states)   # RMSNorm  [T,H] -> [T,H]
logits = self.lm_head(hidden_states)             # GEMM     [T,H] @ [V,H]^T -> [T,V]
```

The LM-head GEMM is the largest single matrix multiply in the model: with
`vocab = 151936` and TP8, each rank multiplies `[T, 5120]` by `[18992, 5120]`
to produce `[T, 18992]`. It is compute-*and*-bandwidth-heavy.

The inefficiency being attacked is **the `[T, H]` round trip between the norm
and the GEMM**: the norm writes its result to HBM, then the GEMM reads it right
back. The normed activation never needs to leave the compute unit.

#### Step-by-step process and memory transfers

**Original path:**

| Step | Read HBM | Write HBM |
|---|---|---|
| RMSNorm | `[T,H]` bf16 | `[T,H]` bf16 (plus fp32 intermediates) |
| LM-head GEMM | `[T,H]` bf16 **again** + `[V_s,H]` weight | `[T,V_s]` logits |

The `[T,H]` activation crosses HBM **twice** (once as the norm output, once as
the GEMM input), and the norm itself adds the fp32 round trips described in §3.1.

**Fused path:**

```
load  [T,H] bf16      → SBUF             (1 read)
load  lm_head shard    → (streamed as the GEMM moving/stationary operand)
RMSNorm in SBUF        → SBUF             (no HBM; reuses K1's stage)
GEMM  normed @ W^T     → [V_pad, T]       (PSUM accumulate, write to HBM)
wrapper: transpose     → [T, V]           (1 write)
```

The normed activation stays in SBUF and feeds the GEMM directly. The weight is
read once (it is the stationary operand, tiled over the vocab dim).

**Where the speedup occurs:**

1. The `[T,H]` norm→GEMM round trip is deleted (one write + one read of the
   activation removed).
2. The standalone norm's fp32 round trips are deleted (same as K1).
3. One kernel launch replaces two dispatches.

#### Why this one is "difficult" (and honestly flagged)

The GEMM is the hard part, and it is why this kernel is marked **FIRST DRAFT**
and gated **LNC1-only**, default off:

- The repo has no *proven* bf16 `nc_matmul` reference to mirror. The only
  in-tree BF16 GEMM (`qwen3_32b_bf16_mlp_tkg.py`) is itself labeled "FIRST
  DRAFT, must be validated" and has indexing I could not reconcile against the
  validated MXFP8 GEMM (which uses the *quantized* `nc_matmul_mx`, not plain
  bf16).
- The kernel writes logits in `[V_pad, T]` and the wrapper transposes to
  `[T, V]`. That transpose is a **cost this draft introduces**, so the net win
  depends on the transpose being cheaper than the removed norm round trip. The
  clean fix — emit `[T, V]` directly by making the activation the stationary
  operand (the same orientation as the MLP down-projection) — needs the same
  validation the existing BF16 MLP draft still lacks. This is recorded as a
  known limitation below.

#### Rough expected speedup

- **Tail op itself:** the removed `[T,H]` round trip and the removed norm
  launches are real but small; the LM-head GEMM dominates and is unchanged in
  arithmetic. Net tail improvement is therefore **modest** (estimate 5–20% of
  the tail, heavily dependent on whether the `[V,T]→[T,V]` transpose is
  cheaper than the removed norm round trip).
- **End-to-end decode:** the tail is a single step's worth of work amortized
  over the whole generated sequence; expect **low single-digit percent**.
- For comparison, the *already-measured* win from the sibling MXFP8 LM-head
  `in_out` transpose was **1.5 ms → 0.33 ms** on that path — a much larger and
  already-validated win than K2's norm fusion, which is why the LM-head
  `in_out` flag (from the earlier round) should be validated *before* K2.

---

## 4. Expected speedup summary

All numbers are **estimates requiring hardware measurement**; nothing here is
claimed as measured.

| Optimization | Type | Expected magnitude | Confidence |
|---|---|---|---|
| Prefill native GQA | re-gate existing | 8× less K/V traffic on full prefill | High (math identical) |
| Post-norm → MLP | re-gate existing | 1 fewer `[T,H]` round trip/layer | Medium-high |
| LM-head `in_out` | re-gate existing | ~1 ms decode tail (measured on MXFP8 sibling) | High (already validated elsewhere) |
| K1 plain RMSNorm | new kernel | 2–3× on the norm op; low single-digit % e2e | High |
| K3 residual+norm | new kernel | ~2 `[T,H]` round trips/layer removed | Medium-high |
| K2 norm+LM-head tail | new kernel (draft) | modest; 5–20% of tail op; low single-digit % e2e | Low (draft, transpose caveat) |

The honest ordering for validation: **prefill native GQA → LM-head `in_out` →
K1 → K3 → post-norm MLP → K2**, gated on the BF16 LongBench accuracy test before
any default-on decision.

---

## 5. Known limitations, risks, and next steps

### Limitations

1. **No execution in this environment.** `torch`/`nki`/`nkilib` are not
   installed; `py_compile` passes but nothing ran on hardware or the NKI
   simulator. The `verify_*` scripts are the pinned ground truth for later.
2. **K2's boundary transpose.** The tail kernel currently emits `[V_pad, T]`
   and the wrapper transposes; the alternative that avoids this needs the same
   BF16-`nc_matmul` validation the repo's existing draft MLP still lacks.
3. **K2 is LNC1-only.** Single-program, matching the GPT-OSS tail; a
   multi-LNC deployment falls back to torch (correct, just not faster).
4. **Numerical equivalence is unproven until the three-way comparison runs.**
   The kernels follow the exact op order of the torch references, but the
   accuracy gate is the only proof.

### Risks

- **#3803 regression class:** RMSNorm fusion on the *input* path already
  regressed BF16 LongBench once. K1/K3 must be gated on that test.
- **Bf16 GEMM correctness:** K2's `nc_matmul` tiling is the least-certain part
  of all this work; validate it before trusting any output.

### Next steps

1. Run `compare_hf_vs_vllm_neuron.py` for each enabled flag, one at a time.
2. Run the BF16 LongBench gate before touching any default.
3. If K2's transpose cost is too high, rework it to emit `[T, V]` directly
   (activation-stationary orientation) once the BF16 `nc_matmul` idiom is
   proven.
