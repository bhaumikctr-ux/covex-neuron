"""Neuron-dependency stubs so the REAL functional wrappers can be imported
on a CPU-only machine (no ``nki``/``nkilib``/``libtorch_neuronx_lite``/``vllm``).

Importing the real wrappers is the whole point of the integration test: it proves
the wrapper files' own import statements are correct and exercises their actual
dispatch logic and torch-reference fallbacks, rather than a copy of them.

Only the *leaf* modules under ``vllm_neuron._kernels.*`` and
``vllm_neuron.functional.*`` are loaded from disk; their parent packages are
registered here as empty stubs (with a real ``__path__``) so none of the heavy
package ``__init__.py`` files (which pull in the whole Neuron stack) ever run.

The two util functions the wrappers import are made *mutable* so tests can flip
``can_run_kernel`` / ``get_logical_nc_config`` and exercise the
``_can_use_kernel`` gating predicates without ever reaching ``wrap_nki``
(which is stubbed to raise, so an accidental kernel-path reach fails loudly).
"""

import os
import sys
import types

VERIFICATION_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(VERIFICATION_DIR, "..", "covex-neuron-main"))
VLLM_NEURON_DIR = os.path.join(REPO, "vllm_neuron")

# Mutable dispatch state (flipped by tests).
_can_run = False
_logical_nc = 1


def _can_run_kernel(*args, **kwargs):
    return _can_run


def _get_logical_nc_config():
    return _logical_nc


def set_can_run(value: bool) -> None:
    global _can_run
    _can_run = value


def set_logical_nc(value: int) -> None:
    global _logical_nc
    _logical_nc = value


def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def install_stubs():
    """Register Neuron-dependency stubs in ``sys.modules``."""
    # --- NKI runtime/language ------------------------------------------------
    nki = _stub("nki", jit=lambda f: f)  # @nki.jit is identity: bodies never run
    _stub("nki.isa")
    class _NDArray:
        pass

    nki_lang = _stub("nki.language")
    # Module-level constant read by the BF16 MLP kernel: nl.tile_size.pmax.
    nki_lang.tile_size = types.SimpleNamespace(pmax=128)
    # Kernel signatures annotate with nl.ndarray and (no ``from __future__``
    # in the norm/tail kernels) those annotations are evaluated at import.
    nki_lang.ndarray = _NDArray

    # --- nkilib --------------------------------------------------------------
    _stub("nkilib")
    _stub("nkilib.core")
    _stub("nkilib.core.utils")
    _stub(
        "nkilib.core.utils.kernel_helpers",
        div_ceil=lambda a, b: -(-a // b),
        get_verified_program_sharding_info=lambda *a, **k: (0, 1, 0),
    )

    # --- libtorch_neuronx_lite ----------------------------------------------
    _stub("libtorch_neuronx_lite")
    _stub("libtorch_neuronx_lite.nki")

    def _kernel_path_unreachable(*a, **k):
        raise AssertionError(
            "wrap_nki was reached: can_run_kernel should have returned False. "
            "The dispatch logic took the kernel path during a fallback test."
        )

    _stub("libtorch_neuronx_lite.nki.nki_hop", wrap_nki=_kernel_path_unreachable)

    # --- vllm_neuron package stubs (parents only; leaves load from disk) ----
    root = _stub("vllm_neuron")
    root.__path__ = [VLLM_NEURON_DIR]
    for sub in ("_kernels", "utils", "functional"):
        m = _stub(f"vllm_neuron.{sub}")
        m.__path__ = [os.path.join(VLLM_NEURON_DIR, sub)]
    for sub in ("norm", "tail", "mlp"):
        m = _stub(f"vllm_neuron._kernels.{sub}")
        m.__path__ = [os.path.join(VLLM_NEURON_DIR, "_kernels", sub)]

    # --- util functions (mutable, see setters above) -------------------------
    _stub("vllm_neuron.utils.hardware_config", get_logical_nc_config=_get_logical_nc_config)
    _stub("vllm_neuron.utils.neuron_utils", can_run_kernel=_can_run_kernel)
