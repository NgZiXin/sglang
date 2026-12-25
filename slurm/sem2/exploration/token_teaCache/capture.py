"""Instrument a dense Wan2.1 run. The returned denoiser prediction is never modified."""
import functools
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

LAGS = (1, 4)


def mae(x, y):
    return (x.float() - y.float()).abs().mean(-1).flatten()


def relative(x, y):
    return mae(x, y) / y.float().abs().mean(-1).flatten().clamp_min(1e-8)


def guide(pair):
    c, u = pair["cond"].float(), pair["uncond"].float()
    return u + float(os.environ["TOKEN_CFG"]) * (c - u)


class Recorder:
    def __init__(self):
        self.folder = Path(os.environ["TOKEN_DIR"])
        self.history = {b: deque(maxlen=max(LAGS)) for b in ("cond", "uncond")}
        self.pending = {}
        self.steps = 0

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        branch = "uncond" if batch.is_cfg_negative else "cond"
        step = int(ctx.current_timestep) + 1
        if batch.enable_teacache or batch.enable_spectrum:
            raise ValueError("Disable acceleration for dense reference capture")
        if step != self.steps + 1 or branch in self.pending:
            raise RuntimeError(f"Expected separate CFG calls, got {step=} {branch=}")

        saved = {}

        def first_norm(module, args, out):
            saved["raw"] = args[0].detach().clone()
            saved["mod"] = out.detach().clone()

        def last_block(module, args, out):
            saved["last"] = out.detach().clone()

        def norm_out(module, args):
            saved["params"] = args[1:]

        def projected(module, args, out):
            saved["exact"] = out[0].detach().clone()

        handles = []
        try:
            handles.append(model.blocks[0].norm1.register_forward_hook(first_norm))
            handles.append(model.blocks[-1].register_forward_hook(last_block))
            handles.append(model.norm_out.register_forward_pre_hook(norm_out))
            handles.append(model.proj_out.register_forward_hook(projected))
            result = run()
        finally:
            for handle in handles:
                handle.remove()

        def head(x):
            return model.proj_out(model.norm_out(x, *saved["params"]))[0]

        raw, mod = saved["raw"], saved["mod"]
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape != mod.shape:
            raise ValueError(f"Expected one unsharded video: {raw.shape}, {mod.shape}")
        if step == 1:
            torch.testing.assert_close(head(saved["last"]), saved["exact"])
        residual = saved["last"] - raw
        history = self.history[branch]
        signals, trials = {}, {}
        if history:
            for name, value in (("raw", raw), ("mod", mod)):
                signals[name] = relative(value, history[-1][name])
        for lag in LAGS:
            if len(history) < lag:
                continue
            old = history[-lag]["residual"]
            metrics = {"residual_rel": relative(residual, old)}
            for name, value in signals.items():
                total = value.clone()
                for i in range(1, lag):
                    total += history[-i]["signals"][name]
                metrics[name] = total
            approx = head(raw + old)
            trials[lag] = metrics, approx
        history.append(dict(raw=raw, mod=mod, residual=residual, signals=signals))
        self.pending[branch] = saved["exact"], trials
        if len(self.pending) == 2:
            self.flush(step)
        return result

    def flush(self, step):
        exact = {b: v[0] for b, v in self.pending.items()}
        for lag in self.pending["cond"][1]:
            rows, approx = {}, {}
            for b, (_, trials) in self.pending.items():
                metrics, approx[b] = trials[lag]
                rows.update({f"{b}_{k}": v for k, v in metrics.items()})
                rows[b + "_mae"] = mae(approx[b], exact[b])
            rows["cfg_mae"] = mae(guide(approx), guide(exact))
            with (self.folder / f"step_{step:03}_lag_{lag}.npz").open("xb") as f:
                np.savez(f, **{k: v.cpu().numpy() for k, v in rows.items()})
        self.steps = step
        self.pending.clear()


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel, get_forward_context,
    )

    original = WanTransformer3DModel.forward
    recorder = Recorder()

    @functools.wraps(original)
    def wrapped(model, *args, **kwargs):
        return recorder.record(model, get_forward_context(),
                               lambda: original(model, *args, **kwargs))

    WanTransformer3DModel.forward = wrapped


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()
