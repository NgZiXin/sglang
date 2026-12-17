#!/usr/bin/env python3
"""Run the shared cache/numerical/lifecycle tests on frame-level HSA-25's 20-step schedule.

Usage: python slurm/sem2/hsaFrames/hsa25/test_hsa.py
Opt in to the real 20-step Wan forward parity check with HSA_RUN_GPU_TESTS=1.
"""

import os
import sys
import unittest
import runpy
import io
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hsaFrames.hsa50 import test_hsa as shared_tests


class TestHSA25(shared_tests.TestHSA):
    num_steps = 20
    entrypoint = Path(__file__).resolve()


class TestFramePreset25(unittest.TestCase):
    def test_whole_frame_budget_and_rng(self):
        before = torch.random.get_rng_state().clone()
        state = shared_tests.HSAState("random", 42, 21, 1560, num_steps=20)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        self.assertEqual(state.baseline_frames.numel(), 4)
        self.assertEqual(state.baseline.numel(), 6240)
        for frame, tokens in zip(state.baseline_frames, state.baseline.reshape(4, 1560)):
            torch.testing.assert_close(tokens, frame * 1560 + torch.arange(1560))
        counts = []
        for step in range(20):
            state.step = step
            active = state.select_active("cpu")
            counts.append(state.token_count if active is None else active.numel())
        self.assertEqual(counts.count(state.token_count), 8)
        self.assertAlmostEqual(sum(counts) / (40 * state.token_count), 9 / 35)

    def test_modes_and_single_frame(self):
        for mode in ("dynamic", "motion"):
            with self.assertRaisesRegex(ValueError, "HSA-25 supports off/random"):
                shared_tests.HSAState(mode, 42, 21, 6, num_steps=20)
        for mode in ("off", "random"):
            state = shared_tests.HSAState(mode, 42, 1, 6, num_steps=20)
            for step in range(20):
                state.step = step
                active = state.select_active("cpu")
                self.assertEqual(6 if active is None else active.numel(), 6)

    def test_cli_defaults_and_rejects_unsupported_modes(self):
        from hsaFrames.hsa50 import hsa as shared_hsa
        for cli, expected in (([], "random"), (["--hsa-mode", "off"], "off")):
            with (
                patch.object(sys, "argv", ["hsa.py", "generate", *cli]),
                patch.dict(os.environ, {}, clear=False),
                patch.object(shared_hsa, "install_hsa") as install,
                patch.dict(sys.modules, {"sglang.cli.main": SimpleNamespace(main=lambda: None)}),
            ):
                shared_hsa.main(num_steps=20)
                install.assert_called_once_with(expected, num_steps=20)
                self.assertEqual(os.environ["HSA_FRAMES_MODE"], expected)
                self.assertEqual(sys.argv, ["hsa.py", "generate"])
        for mode in ("dynamic", "motion"):
            with (
                patch.object(sys, "argv", ["hsa.py", "--hsa-mode", mode]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                shared_hsa.main(num_steps=20)
            self.assertEqual(error.exception.code, 2)

    def test_spawned_worker_installs_20_steps(self):
        from hsaFrames.hsa50 import hsa as shared_hsa
        for mode in ("random", "off"):
            with (
                patch.dict(os.environ, {"HSA_FRAMES_MODE": mode}),
                patch.object(shared_hsa, "install_hsa") as install,
            ):
                runpy.run_path(str(Path(__file__).with_name("hsa.py")), run_name="__mp_main__")
            install.assert_called_once_with(mode, num_steps=20)


if __name__ == "__mp_main__" and os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
    shared_tests.install_wan_verification(num_steps=20)

if __name__ == "__main__":
    if os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
        shared_tests.install_wan_verification(num_steps=20)
        from sglang.cli.main import main

        main()
    else:
        unittest.main()
