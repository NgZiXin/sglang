"""Process-local fixed-schedule residual reuse; no shared runtime files are changed."""

import json
from contextlib import contextmanager
from pathlib import Path


# Zero-based B indices. The solver still executes all 22 steps.
FULL_STEPS = (0, 1, 5, 10, 15, 16, 17, 18, 19, 20, 21)
REUSE_STEPS = tuple(i for i in range(22) if i not in FULL_STEPS)


class ResidualReuse:
    def __init__(self):
        self.request = None
        self.residuals = {}
        self.inputs = {}
        self.calls = set()
        self.events = []

    def begin(self, request, step, negative, hidden):
        if request is not self.request:
            self.__init__()
            self.request = request
        call = (step, negative)
        if call in self.calls or not 0 <= step < 22:
            raise ValueError(f"Unexpected residual reuse invocation: {call}")
        self.calls.add(call)
        if step in FULL_STEPS:
            self.inputs[negative] = hidden.clone()
            self.events.append(dict(step=step + 1, branch=negative, action="compute"))
            return hidden
        residual, source = self.residuals[negative]
        if (residual.shape != hidden.shape or residual.dtype != hidden.dtype
                or residual.device != hidden.device):
            raise ValueError("Incompatible residual cache")
        self.events.append(dict(step=step + 1, branch=negative,
                                action="reuse", source_step=source + 1))
        return hidden + residual

    def finish(self, step, negative, hidden):
        if step in FULL_STEPS:
            self.residuals[negative] = (
                (hidden - self.inputs.pop(negative)).detach(), step,
            )
        if step == 21 and negative:
            expected = {(i, n) for i in range(22) for n in (False, True)}
            if self.calls != expected:
                raise ValueError("Incomplete residual reuse execution")
            path = Path(self.request.wan_chai_kv["report_path"])
            path = path.with_name("b_feature_reuse.json")
            path.write_text(json.dumps(dict(
                full_steps=[i + 1 for i in FULL_STEPS],
                reuse_steps=[i + 1 for i in REUSE_STEPS],
                full_branch_calls=2 * len(FULL_STEPS),
                reused_branch_calls=2 * len(REUSE_STEPS), events=self.events,
            ), indent=2), encoding="utf-8")
            self.residuals.clear()
        return hidden


@contextmanager
def installed():
    """Patch only this experiment's worker; restore methods even after failure."""
    from sglang.multimodal_gen.runtime.models.dits import wanvideo
    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context

    original_forward = wanvideo.WanTransformerBlock.forward
    original_model_forward = wanvideo.WanTransformer3DModel.forward
    original_cache = wanvideo.WanChaiKVCache
    reuse = ResidualReuse()
    last_block = None

    def model_forward(model, *args, **kwargs):
        nonlocal last_block
        last_block = len(model.blocks) - 1
        return original_model_forward(model, *args, **kwargs)

    class ScheduledKVCache(original_cache):
        def apply(self, request, step_index, key, value):
            config = request.wan_chai_kv
            if config["mode"] != "reuse":
                return super().apply(request, step_index, key, value)
            # Base validation expects every block call. Here block 0 deliberately
            # runs only on full steps, so audit actual calls separately.
            if request is not self.request:
                self._begin(request, config)
            call = (step_index, bool(request.is_cfg_negative))
            if step_index not in FULL_STEPS or call in self.calls:
                raise ValueError(f"Unexpected computed K/V call: {call}")
            key, value = self.reuse(request, step_index, key, value)
            self.request = request
            self.calls.add(call)
            if step_index in self.step_map:
                self.events.append(dict(step=step_index + 1,
                    source_step=self.step_map[step_index] + 1,
                    branch="negative" if call[1] else "positive", action="reuse"))
            if step_index == 21 and call[1]:
                expected = {(i, n) for i in FULL_STEPS for n in (False, True)}
                if self.calls != expected or len(self.events) != 2 * len(self.target_steps):
                    raise ValueError("Incomplete scheduled K/V execution")
                Path(config["report_path"]).write_text(json.dumps(dict(
                    mode="reuse", cache_id=config["cache_id"], num_steps=22,
                    block0_calls=len(self.calls), block_calls=len(self.calls), block_index=0,
                    source_steps=[i + 1 for i in self.source_steps],
                    target_steps=[i + 1 for i in self.target_steps],
                    captures=0, replacements=len(self.events), events=self.events,
                    cache_bytes=sum(t.numel() * t.element_size()
                                    for pair in self.entries.values() for t in pair),
                ), indent=2), encoding="utf-8")
            return key, value

    def forward(block, hidden_states, *args, **kwargs):
        context = get_forward_context()
        request = context.forward_batch
        config = getattr(request, "wan_chai_kv", None)
        if not config or config["mode"] != "reuse":
            return original_forward(block, hidden_states, *args, **kwargs)
        step, negative = context.current_timestep, bool(request.is_cfg_negative)
        index = block.chai_kv_block_index
        if index == 0:
            hidden_states = reuse.begin(request, step, negative, hidden_states)
        if step in FULL_STEPS:
            hidden_states = original_forward(block, hidden_states, *args, **kwargs)
        if index == last_block:
            hidden_states = reuse.finish(step, negative, hidden_states)
        return hidden_states

    wanvideo.WanChaiKVCache = ScheduledKVCache
    wanvideo.WanTransformerBlock.forward = forward
    wanvideo.WanTransformer3DModel.forward = model_forward
    try:
        yield
    finally:
        wanvideo.WanTransformerBlock.forward = original_forward
        wanvideo.WanTransformer3DModel.forward = original_model_forward
        wanvideo.WanChaiKVCache = original_cache
