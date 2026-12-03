#!/usr/bin/env python3
"""Run all exact SP-08 symbolic and rational verification certificates."""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "certificates"
SCRIPTS = [
    "verify_sp08_perron_moment_all_n.py",
    "verify_sp08_explicit_n0_bridge.py",
    "verify_sp08_three_contact_collapse_all_a.py",
    "verify_sp08_face210_all_a.py",
    "verify_sp08_face210_discrete_all_a.py",
    "verify_sp08_all_a_n8_n9.py",
    "verify_sp08_n10_n11.py",
]


def main():
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    for name in SCRIPTS:
        path = ROOT / name
        print(f"=== Running {name} ===", flush=True)
        res = subprocess.run([sys.executable, str(path)], cwd=str(ROOT), env=env)
        if res.returncode != 0:
            raise SystemExit(f"FAILED: {name} exited with {res.returncode}")
    print(f"ALL {len(SCRIPTS)} CERTIFICATES PASSED IN {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
