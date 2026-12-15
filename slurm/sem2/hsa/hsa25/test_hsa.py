#!/usr/bin/env python3
"""Run the shared cache/numerical/lifecycle tests on HSA-25's 20-step schedule.

Usage: python slurm/sem2/hsa/hsa25/test_hsa.py
Opt in to the real 20-step Wan forward parity check with HSA_RUN_GPU_TESTS=1.
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50 import test_hsa as shared_tests


class TestHSA25(shared_tests.TestHSA):
    num_steps = 20
    entrypoint = Path(__file__).resolve()


if __name__ == "__mp_main__" and os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
    shared_tests.install_wan_verification(num_steps=20)

if __name__ == "__main__":
    if os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
        shared_tests.install_wan_verification(num_steps=20)
        from sglang.cli.main import main

        main()
    else:
        unittest.main()
