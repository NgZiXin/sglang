"""CPU-only checks for schedule, branch isolation and actual block/KV execution."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import wan_chai_kv_vbench as runner
from reuse_runtime import FULL_STEPS, REUSE_STEPS, ResidualReuse, installed


class Tensor:
    shape = (1, 2, 3)
    dtype = "float32"
    device = "cpu"

    def __init__(self, value):
        self.value = value

    def clone(self):
        return Tensor(self.value)

    def detach(self):
        return self

    def __add__(self, other):
        return Tensor(self.value + other.value)

    def __sub__(self, other):
        return Tensor(self.value - other.value)

    def numel(self):
        return 6

    def element_size(self):
        return 4


class ReuseTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(runner.B_TIMESTEPS), 22)
        self.assertEqual([runner.B_TIMESTEPS[i] for i in runner.TARGET_STEPS],
                         [997, 986, 969, 949])
        self.assertEqual(runner.SOURCE_STEPS, (1, 5, 10, 15))
        self.assertEqual(len(FULL_STEPS), 11)
        self.assertEqual(len(REUSE_STEPS), 11)

    def test_last_full_residual_and_branch_isolation(self):
        cache = ResidualReuse()
        request = object()
        for step in range(5):
            for negative in (False, True):
                incoming = Tensor(100 + step)
                value = cache.begin(request, step, negative, incoming)
                delta = 20 if negative else 10
                if step in FULL_STEPS:
                    value = value + Tensor(delta + step)
                else:
                    self.assertEqual(value.value, incoming.value + delta + 1)
                cache.finish(step, negative, value)

    def test_worker_patch_and_kv_audit(self):
        root = Path(os.environ.get("CHAI_TEST_REPO", Path(__file__).resolve().parents[3]))
        source = root / "python/sglang/multimodal_gen/runtime/utils/wan_chai_kv.py"
        spec = importlib.util.spec_from_file_location("test_base_kv", source)
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        context = types.SimpleNamespace()
        actual = []

        class Block:
            def __init__(self, index):
                self.chai_kv_block_index = index
                self.chai_kv_cache = None

            def forward(self, hidden, *args, **kwargs):
                request = context.forward_batch
                actual.append((request.wan_chai_kv["mode"], context.current_timestep,
                               request.is_cfg_negative, self.chai_kv_block_index))
                if self.chai_kv_block_index == 0:
                    if self.chai_kv_cache is None:
                        self.chai_kv_cache = wan.WanChaiKVCache()
                    self.chai_kv_cache.apply(request, context.current_timestep,
                                            Tensor(1), Tensor(2))
                return hidden + Tensor(1)

        class Model:
            def __init__(self):
                self.blocks = [Block(i) for i in range(3)]

            def forward(self, hidden):
                for block in self.blocks:
                    hidden = block.forward(hidden)
                return hidden

        names = ["sglang", "sglang.multimodal_gen", "sglang.multimodal_gen.runtime",
                 "sglang.multimodal_gen.runtime.models",
                 "sglang.multimodal_gen.runtime.models.dits",
                 "sglang.multimodal_gen.runtime.models.dits.wanvideo",
                 "sglang.multimodal_gen.runtime.managers",
                 "sglang.multimodal_gen.runtime.managers.forward_context"]
        modules = {name: types.ModuleType(name) for name in names}
        for name, module in modules.items():
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(modules[parent], child, module)
        wan = modules[names[5]]
        wan.WanTransformerBlock = Block
        wan.WanTransformer3DModel = Model
        wan.WanChaiKVCache = base.WanChaiKVCache
        modules[names[-1]].get_forward_context = lambda: context
        original = Block.forward
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, modules):
            model = Model()
            for mode, steps in (("record", 50), ("reuse", 22)):
                request = types.SimpleNamespace(
                    wan_chai_kv=dict(mode=mode, cache_id="test",
                        source_steps=list(runner.SOURCE_STEPS),
                        target_steps=list(runner.TARGET_STEPS),
                        report_path=str(Path(temp) / f"{mode}.json")),
                    num_inference_steps=steps, do_classifier_free_guidance=True,
                    cfg_gate_step=1.0, progressive_mode="fullres",
                    height=480, width=832, num_frames=81)
                context.forward_batch = request
                with installed():
                    for step in range(steps):
                        context.current_timestep = step
                        for negative in (False, True):
                            request.is_cfg_negative = negative
                            output = model.forward(Tensor(step))
                            self.assertEqual(output.value, step + 3)
                self.assertIs(Block.forward, original)
            report = json.loads((Path(temp) / "reuse.json").read_text())
            self.assertEqual(report["block0_calls"], 22)
            self.assertEqual(report["replacements"], 8)
            self.assertEqual({event["step"] for event in report["events"]}, {2, 6, 11, 16})
            self.assertEqual(len([call for call in actual if call[0] == "reuse"]), 66)
            features = json.loads((Path(temp) / "b_feature_reuse.json").read_text())
            self.assertEqual(features["reused_branch_calls"], 22)


if __name__ == "__main__":
    unittest.main()
