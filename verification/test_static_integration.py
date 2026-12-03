"""Static (AST-level) integration checks for the Qwen3-32B BF16 work.

Does NOT import ``vllm_neuron`` (which needs the Neuron stack). It parses the
real sources and asserts the wiring is self-consistent:

  1. every ``NF.*`` call in ``model/qwen3/model.py`` is exported by
     ``functional/__init__.py``;
  2. every ``_QWEN3_*`` flag in ``model.py`` maps to an ``envs.py`` entry
     (dataclass field + ``environment_variables`` table) and is actually used;
  3. wrapper/kernel imports resolve: every symbol a file imports from
     ``vllm_neuron._kernels.*`` is defined by the target module;
  4. the model's call sites pass only keyword arguments the wrappers accept;
  5. the final-norm skip and the tail call are paired on the same flag+prefill
     condition (no double- or zero-apply of the final norm);
  6. all changed files parse.
"""

import ast
import os
import sys

import stubs

VLLM_NEURON_DIR = stubs.VLLM_NEURON_DIR

CHANGED_FILES = [
    "vllm_neuron/model/qwen3/model.py",
    "vllm_neuron/envs.py",
    "vllm_neuron/functional/__init__.py",
    "vllm_neuron/functional/qwen3_bf16_norm.py",
    "vllm_neuron/functional/qwen3_bf16_tail.py",
    "vllm_neuron/functional/qwen3_intree_mlp_bf16.py",
    "vllm_neuron/_kernels/norm/qwen3_bf16_rmsnorm.py",
    "vllm_neuron/_kernels/norm/qwen3_bf16_rmsnorm_residual.py",
    "vllm_neuron/_kernels/tail/qwen3_bf16_tail.py",
    "vllm_neuron/_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py",
]

WRAPPER_FUNCS = {
    "qwen3_bf16_rmsnorm": "vllm_neuron/functional/qwen3_bf16_norm.py",
    "qwen3_bf16_rmsnorm_residual": "vllm_neuron/functional/qwen3_bf16_norm.py",
    "qwen3_bf16_tail": "vllm_neuron/functional/qwen3_bf16_tail.py",
    "qwen3_intree_mlp_bf16": "vllm_neuron/functional/qwen3_intree_mlp_bf16.py",
}


def _full(rel):
    return os.path.join(stubs.REPO, rel.replace("/", os.sep))


def _read(rel):
    with open(_full(rel), encoding="utf-8") as fh:
        return fh.read()


def _parse(rel):
    return ast.parse(_read(rel), rel)


def _module_to_path(module):
    parts = module.split(".")
    assert parts[0] == "vllm_neuron", module
    return os.path.join(VLLM_NEURON_DIR, *parts[1:]) + ".py"


def module_defines(path):
    """Top-level names a module defines (defs, assignments, ``__all__``)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), path)
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for e in node.value.elts:
                            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                                names.add(e.value)
    return names


def check_syntax():
    failures = []
    for rel in CHANGED_FILES:
        try:
            _parse(rel)
        except SyntaxError as e:
            failures.append(f"{rel}: {e}")
    return failures


def collect_nf_refs():
    tree = _parse("vllm_neuron/model/qwen3/model.py")
    refs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "NF":
                refs.add(node.attr)
    return refs


def collect_functional_exports():
    tree = _parse("vllm_neuron/functional/__init__.py")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            for a in node.names:
                names.add(a.asname or a.name)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for e in node.value.elts:
                            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                                names.add(e.value)
    return names


def check_nf_exports():
    failures = []
    refs = collect_nf_refs()
    exports = collect_functional_exports()
    for r in sorted(refs):
        if r not in exports:
            failures.append(f"NF.{r} is not exported by functional/__init__.py")
    return failures


def collect_flags():
    tree = _parse("vllm_neuron/model/qwen3/model.py")
    flags = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id.startswith("_QWEN3")
                    and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "envs"
                ):
                    flags[t.id] = node.value.attr
    return flags


def check_flags():
    failures = []
    envs_src = _read("vllm_neuron/envs.py")
    model_src = _read("vllm_neuron/model/qwen3/model.py")
    for local, env_var in sorted(collect_flags().items()):
        if envs_src.count(env_var) < 2:
            failures.append(
                f"{env_var}: expected a dataclass field AND an environment_variables "
                f"entry in envs.py (found {envs_src.count(env_var)} occurrence(s))"
            )
        if model_src.count(local) < 2:
            failures.append(f"{local}: defined but never used in model.py")
    return failures


def check_kernel_imports():
    """Every ``from vllm_neuron._kernels.* import X`` resolves to a real symbol."""
    failures = []
    for rel in CHANGED_FILES:
        if rel.startswith("vllm_neuron/_kernels/") or rel.startswith(
            "vllm_neuron/functional/"
        ):
            tree = _parse(rel)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith("vllm_neuron._kernels")
                ):
                    target = _module_to_path(node.module)
                    if not os.path.exists(target):
                        failures.append(f"{rel}: import {node.module} -> missing {target}")
                        continue
                    defined = module_defines(target)
                    for a in node.names:
                        if a.name == "*":
                            continue
                        if a.name not in defined:
                            failures.append(
                                f"{rel}: {node.module} does not define {a.name!r}"
                            )
    return failures


def func_params(rel, func_name):
    tree = _parse(rel)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            names = set()
            for a in node.args.posonlyargs + node.args.args:
                names.add(a.arg)
            if node.args.vararg:
                names.add(node.args.vararg.arg)
            for a in node.args.kwonlyargs:
                names.add(a.arg)
            if node.args.kwarg:
                names.add(node.args.kwarg.arg)
            return names
    return None


def nf_call_kwargs(tree, name):
    kws = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "NF"
            and node.func.attr == name
        ):
            for k in node.keywords:
                kws.add(k.arg)
    return kws


def check_call_signatures():
    failures = []
    model_tree = _parse("vllm_neuron/model/qwen3/model.py")
    for func, rel in WRAPPER_FUNCS.items():
        params = func_params(rel, func)
        if params is None:
            failures.append(f"{func}: wrapper function not found in {rel}")
            continue
        kws = nf_call_kwargs(model_tree, func)
        extra = kws - params
        if extra:
            failures.append(
                f"NF.{func} called with unknown kwargs {sorted(extra)} "
                f"(wrapper accepts {sorted(params)})"
            )
    return failures


def check_norm_tail_pairing():
    failures = []
    src = _read("vllm_neuron/model/qwen3/model.py")
    skip_guard = "if not (_QWEN3_BF16_TAIL and not is_prefill):"
    call_guard = "if _QWEN3_BF16_TAIL and not is_prefill:"
    if skip_guard not in src:
        failures.append("final-norm skip guard not found in model.py")
    if call_guard not in src:
        failures.append("tail-call guard not found in model.py")
    return failures


CHECKS = [
    ("syntax", check_syntax),
    ("NF.* exports", check_nf_exports),
    ("env flag wiring", check_flags),
    ("kernel imports resolve", check_kernel_imports),
    ("call signatures", check_call_signatures),
    ("final-norm/tail pairing", check_norm_tail_pairing),
]


def main():
    total_failures = 0
    for name, fn in CHECKS:
        failures = fn()
        total_failures += len(failures)
        status = "OK" if not failures else f"FAIL ({len(failures)})"
        print(f"[{status}] {name}")
        for f in failures:
            print(f"      - {f}")
    print("=" * 60)
    if total_failures:
        print(f"RESULT: FAIL ({total_failures} problem(s))")
        return 1
    print("RESULT: PASS - all static integration checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
