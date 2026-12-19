"""CPU integration test using a nine-block additive model."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from analyze_fn import analyze, plot, ranks
from capture_fn import Recorder


class Block(nn.Module):
    def forward(self, x, delta):
        return x + delta


class Norm(nn.Module):
    def forward(self, x, shift, scale):
        return x * scale + shift


class Projection(nn.Module):
    def forward(self, x):
        return x * 2, None


def test_fn():
    model = SimpleNamespace(blocks=[Block() for _ in range(9)],
                            norm_out=Norm(), proj_out=Projection())
    batch = SimpleNamespace(is_warmup=False, enable_teacache=False, enable_spectrum=False)
    ctx = SimpleNamespace(forward_batch=batch)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recorder = Recorder(folder)
        for t in range(1, 51):
            ctx.current_timestep = t - 1
            for negative in (False, True):
                batch.is_cfg_negative = negative
                delta = t if not negative else 1

                def run():
                    x = torch.ones(1, 2, 3, 4).flatten(1, 2) * t
                    for block in model.blocks:
                        x = block(x, delta)
                    return model.proj_out(model.norm_out(x, t, 2))[0]

                torch.testing.assert_close(recorder.record(model, ctx, run), run())
        data = analyze(folder)
        assert len(data) == 392
        np.testing.assert_allclose(data["cond_probe"], 1 / (data["step"] - 1))
        np.testing.assert_allclose(data["uncond_probe"], 0)
        # At step two, guided pre-projection value = 2*(2+9*7)+2 = 132.
        np.testing.assert_allclose(data["cfg_error"][:8], 12 * np.arange(8, 0, -1) / 132)
        np.testing.assert_allclose(ranks(np.array([2, 2, 1])), [2.5, 2.5, 1])
        plot(folder, data)
        assert (folder / "fn_proxy.png").stat().st_size > 0


if __name__ == "__main__":
    test_fn()
