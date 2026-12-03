"""Runtime checks for the Qwen3-32B BF16 functional wrappers (CPU-only).

Imports the REAL ``vllm_neuron.functional.*`` modules with Neuron deps stubbed
(see ``stubs.py``), then verifies:

  * the fallback dispatch is taken (``can_run_kernel=False`` -> torch reference,
    ``wrap_nki`` never reached — it is stubbed to raise);
  * the torch-reference math in each wrapper matches an independent spelling;
  * the norm fallback is *bit-identical* to ``Qwen3RMSNorm.forward`` in model.py
    (so K1/K3 replacing the torch norm cannot change numerics);
  * the tail's ``[H, V] in_out`` path equals the model's ``[V, H] out_in``
    ``F.linear`` path, and its V-padding contract is an identity;
  * the ``_can_use_kernel`` gating predicates accept/reject the right shapes.
"""

import importlib
import sys

import torch
import torch.nn.functional as F

import stubs

stubs.install_stubs()

norm = importlib.import_module("vllm_neuron.functional.qwen3_bf16_norm")
tail = importlib.import_module("vllm_neuron.functional.qwen3_bf16_tail")
mlp = importlib.import_module("vllm_neuron.functional.qwen3_intree_mlp_bf16")

EPS = 1e-6


# ---------------------------------------------------------------------------
# Independent reference math (deliberately different spelling from the wrappers)
# ---------------------------------------------------------------------------

def independent_rmsnorm(x, gamma, eps):
    """sqrt + divide spelling, vs. the wrappers' rsqrt + multiply."""
    x32 = x.float()
    g = gamma.float()
    if g.ndim == 1:
        g = g.unsqueeze(0)
    rms = torch.sqrt((x32 * x32).mean(-1, keepdim=True) + eps)
    return (x32 / rms * g).to(x.dtype)


def model_norm_forward(x, weight, eps):
    """Verbatim ``Qwen3RMSNorm.forward`` math from model/qwen3/model.py."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return (weight * h).to(input_dtype)


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_rmsnorm():
    for T, H in [(1, 5120), (17, 5120), (128, 5120), (129, 5120)]:
        x = torch.randn(T, H, dtype=torch.bfloat16)
        gamma_1d = torch.randn(H, dtype=torch.bfloat16)
        gamma_2d = gamma_1d.unsqueeze(0)

        got = norm.qwen3_bf16_rmsnorm(x, gamma_1d, eps=EPS)
        _check(got.shape == x.shape and got.dtype == x.dtype, "rmsnorm shape/dtype")

        # Bit-identical to the model's own torch RMSNorm (integration).
        _check(
            torch.equal(got, model_norm_forward(x, gamma_1d, EPS)),
            "rmsnorm differs from Qwen3RMSNorm.forward",
        )

        # 1-D and 2-D gamma agree.
        _check(
            torch.equal(got, norm.qwen3_bf16_rmsnorm(x, gamma_2d, eps=EPS)),
            "1-D vs 2-D gamma disagree",
        )

        # Independent math.
        torch.testing.assert_close(
            got, independent_rmsnorm(x, gamma_1d, EPS), atol=1e-2, rtol=1e-2
        )


def check_rmsnorm_residual():
    for T, H in [(1, 5120), (33, 5120), (128, 5120)]:
        x = torch.randn(T, H, dtype=torch.bfloat16)
        residual = torch.randn(T, H, dtype=torch.bfloat16)
        gamma = torch.randn(H, dtype=torch.bfloat16)

        normed, pre = norm.qwen3_bf16_rmsnorm_residual(x, gamma, residual, eps=EPS)
        _check(normed.shape == pre.shape == x.shape, "residual shape")

        # The pre-norm sum is the plain bf16 add, returned verbatim.
        _check(torch.equal(pre, x + residual), "pre_norm_sum != x + residual")

        # The normed output equals the standalone norm applied to the sum.
        _check(
            torch.equal(normed, norm.qwen3_bf16_rmsnorm(pre, gamma, eps=EPS)),
            "residual norm != standalone norm of the sum",
        )

        # Independent math.
        torch.testing.assert_close(
            normed, independent_rmsnorm(pre, gamma, EPS), atol=1e-2, rtol=1e-2
        )


def check_tail():
    T, H, V = 32, 5120, 18992  # 151936 / 8, NOT a multiple of 128 (padding path)
    x = torch.randn(T, H, dtype=torch.bfloat16)
    gamma = torch.randn(H, dtype=torch.bfloat16)
    W_inout = torch.randn(H, V, dtype=torch.bfloat16)  # [H, V] in_out shard

    logits = tail.qwen3_bf16_tail(x, gamma, W_inout, eps=EPS)
    _check(logits.shape == (T, V) and logits.dtype == x.dtype, "tail shape/dtype")

    normed = independent_rmsnorm(x, gamma, EPS)

    # In_out matmul spelling.
    torch.testing.assert_close(
        logits, normed @ W_inout, atol=1e-2, rtol=1e-2
    )

    # Out_in F.linear spelling (the model's default lm_head path).
    torch.testing.assert_close(
        logits, F.linear(normed, W_inout.t().contiguous()), atol=1e-2, rtol=1e-2
    )

    # V-padding contract: zero-padding to a 128 multiple then slicing is identity.
    v_pad = ((V + 127) // 128) * 128
    W_padded = F.pad(W_inout, (0, v_pad - V))
    torch.testing.assert_close(
        logits, (normed @ W_padded)[:, :V], atol=1e-2, rtol=1e-2
    )


def check_mlp():
    T, H, I = 32, 5120, 3200  # realistic TP8 intermediate shard
    x = torch.randn(T, H, dtype=torch.bfloat16)
    gate = torch.randn(H, I, dtype=torch.bfloat16)
    up = torch.randn(H, I, dtype=torch.bfloat16)
    down = torch.randn(I, H, dtype=torch.bfloat16)

    got = mlp.qwen3_intree_mlp_bf16(x, gate, up, down)
    _check(got.shape == x.shape and got.dtype == x.dtype, "mlp shape/dtype")

    # Independent silu spelling (g / (1 + exp(-g))) in fp32.
    xf = x.float()
    g = xf @ gate.float()
    u = xf @ up.float()
    act = (g / (1.0 + torch.exp(-g))) * u
    ref = (act @ down.float()).to(x.dtype)
    torch.testing.assert_close(got, ref, atol=1e-1, rtol=1e-1)

    # Sanity: the fallback is exactly the fp32 F.silu reference (wiring check).
    act_silu = F.silu(g) * u
    ref_silu = (act_silu @ down.float()).to(x.dtype)
    _check(torch.equal(got, ref_silu), "mlp fallback != F.silu reference")


def check_gating():
    # Flip dispatch state so _can_use_kernel reaches its shape predicates.
    stubs.set_can_run(True)
    stubs.set_logical_nc(1)
    try:
        H, I = 5120, 3200
        x_ok = torch.randn(32, H, dtype=torch.bfloat16)
        gate_ok = torch.randn(H, I, dtype=torch.bfloat16)
        up_ok = torch.randn(H, I, dtype=torch.bfloat16)
        down_ok = torch.randn(I, H, dtype=torch.bfloat16)

        # --- norm -----------------------------------------------------------
        _check(norm._can_use_kernel(x_ok), "norm: 2-D should be eligible")
        _check(
            not norm._can_use_kernel(torch.randn(2, 3, 4, dtype=torch.bfloat16)),
            "norm: 3-D should be refused",
        )

        # --- tail -----------------------------------------------------------
        _check(
            tail._can_use_kernel(x_ok, 18992), "tail: valid shape should be eligible"
        )
        _check(
            not tail._can_use_kernel(torch.randn(129, H, dtype=torch.bfloat16), 18992),
            "tail: T > 128 should be refused",
        )
        _check(
            not tail._can_use_kernel(torch.randn(32, 5121, dtype=torch.bfloat16), 18992),
            "tail: H not a multiple of 128 should be refused",
        )
        _check(not tail._can_use_kernel(x_ok, 0), "tail: v_shard 0 should be refused")
        stubs.set_logical_nc(2)
        _check(
            not tail._can_use_kernel(x_ok, 18992), "tail: LNC2 should be refused"
        )
        stubs.set_logical_nc(1)

        # --- mlp ------------------------------------------------------------
        _check(
            mlp._can_use_kernel(x_ok, gate_ok, up_ok, down_ok),
            "mlp: valid shape should be eligible",
        )
        _check(
            not mlp._can_use_kernel(
                torch.randn(129, H, dtype=torch.bfloat16), gate_ok, up_ok, down_ok
            ),
            "mlp: T > 128 should be refused",
        )
        big_I = 25600  # ceil(25600 / 512) = 50 > 8 PSUM banks
        _check(
            not mlp._can_use_kernel(
                x_ok,
                torch.randn(H, big_I, dtype=torch.bfloat16),
                torch.randn(H, big_I, dtype=torch.bfloat16),
                torch.randn(big_I, H, dtype=torch.bfloat16),
            ),
            "mlp: too many I tiles should be refused",
        )
        _check(
            not mlp._can_use_kernel(
                x_ok, gate_ok, torch.randn(H, I + 1, dtype=torch.bfloat16), down_ok
            ),
            "mlp: mismatched gate/up I should be refused",
        )
        stubs.set_logical_nc(2)
        _check(
            not mlp._can_use_kernel(x_ok, gate_ok, up_ok, down_ok),
            "mlp: LNC2 should be refused",
        )
        stubs.set_logical_nc(1)
    finally:
        stubs.set_can_run(False)
        stubs.set_logical_nc(1)


CHECKS = [
    ("qwen3_bf16_rmsnorm", check_rmsnorm),
    ("qwen3_bf16_rmsnorm_residual", check_rmsnorm_residual),
    ("qwen3_bf16_tail", check_tail),
    ("qwen3_intree_mlp_bf16", check_mlp),
    ("_can_use_kernel gating", check_gating),
]


def main():
    failed = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"[OK] {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    print("=" * 60)
    if failed:
        print(f"RESULT: FAIL ({failed} check(s))")
        return 1
    print("RESULT: PASS - all functional fallback checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
