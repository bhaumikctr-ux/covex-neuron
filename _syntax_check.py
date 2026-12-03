import ast
import sys

files = [
    "covex-neuron-main/vllm_neuron/model/qwen3/model.py",
    "covex-neuron-main/vllm_neuron/functional/qwen3_bf16_tail.py",
    "covex-neuron-main/vllm_neuron/functional/qwen3_intree_mlp_bf16.py",
    "covex-neuron-main/vllm_neuron/_kernels/tail/qwen3_bf16_tail.py",
    "covex-neuron-main/vllm_neuron/_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py",
    "covex-neuron-main/vllm_neuron/functional/rmsnorm_residual_prefill.py",
]

failed = False
for f in files:
    try:
        with open(f, encoding="utf-8") as fh:
            ast.parse(fh.read(), f)
        print("OK   ", f)
    except Exception as e:
        failed = True
        print("FAIL ", f, "->", repr(e))

print("RESULT:", "FAIL" if failed else "PASS", f"({len(files)} files)")
sys.exit(1 if failed else 0)
