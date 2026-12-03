"""Run every local verification script for the Qwen3-32B BF16 work.

Each script is run in its own interpreter process (clean ``sys.modules``), and
this wrapper aggregates the exit codes.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    "test_static_integration.py",
    "test_functional_fallbacks.py",
]


def main():
    failures = []
    for s in SCRIPTS:
        path = os.path.join(HERE, s)
        print(f"\n===== {s} =====\n")
        result = subprocess.run([sys.executable, path])
        if result.returncode != 0:
            failures.append(s)

    print("\n" + "=" * 60)
    if failures:
        print("FAILED scripts: " + ", ".join(failures))
        return 1
    print("ALL verification scripts passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
