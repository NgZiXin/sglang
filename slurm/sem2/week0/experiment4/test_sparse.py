import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from token_cache import ADAPTIVE, TokenCache
from compare import compare, frame_errors

torch.set_num_threads(1)


class Attention(nn.Module):
    def forward(self, q, k, v):
        self.seen = (q.clone(), k.clone(), v.clone())
        return ((q @ k.transpose(1, 2)) * .1).softmax(-1) @ v


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()
        self.sizes = []

    def forward(self, x, context, temb, freqs, rope_cos_sin_cache=None):
        self.sizes.append(x.shape[1])
        assert torch.equal(rope_cos_sin_cache[:, :1], freqs[0])
        return x + self.attn1(x, x + freqs[0], x + context) * .1


class Norm(nn.Module):
    def forward(self, x, shift, scale):
        return x*scale + shift


class Project(nn.Module):
    def forward(self, x):
        return x*2, None


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm_out, self.proj_out = Norm(), Project()

    def forward(self, x, negative):
        idx = torch.arange(x.shape[1], dtype=x.dtype).view(-1, 1)
        for block in self.blocks:
            x = block(x, -1 if negative else 1, x, (idx, -idx),
                      rope_cos_sin_cache=torch.cat((idx, -idx), 1))
        return self.proj_out(self.norm_out(x, 1, 3))[0]


class TestSparse(unittest.TestCase):
    def setUp(self):
        self.model = Tiny()
        self.x = torch.arange(12.).reshape(1, 6, 2)/10
        self.branch = "cond"

    def invoke(self, x, branch):
        self.branch = branch
        return self.model(x, branch == "uncond")

    def run_pair(self, x):
        return {b: self.invoke(x, b) for b in ("uncond", "cond")}

    def state(self, mode, steps=5, **kw):
        return TokenCache(mode, torch.linspace(1., 0., steps+1), steps, .5,
                          warmup=2, tail=0, **kw)

    def test_fixed_empty_and_dense(self):
        state = self.state("fixed")
        expected = [self.run_pair(self.x+t) for t in range(5)]
        with state.install(self.model, lambda: self.branch):
            for t in range(5):
                got = self.run_pair(self.x+t)
                for b in got:
                    ref = expected[t][b] if t in (0,1,3) else expected[t-1][b]+6
                    torch.testing.assert_close(got[b], ref)
        self.assertEqual([r["active"] for r in state.rows], [6,6,0,6,0])
        self.assertEqual(self.model.blocks[0].sizes[-6:], [6]*6)
        self.assertFalse(state.kv)

    def test_sparse_kv_rope_and_residual(self):
        state = self.state("middle_step", steps=3)
        with state.install(self.model, lambda: self.branch):
            self.run_pair(self.x)
            self.run_pair(self.x+.1)
            state.rate[:] = torch.tensor([0., 1., 0., 0., 1., 0.])
            old = {k: tuple(z.clone() for z in v) for k,v in state.kv.items()}
            past = {b: v.clone() for b,v in state.residual.items()}
            now = self.x+.4
            ids, skip = [1,4], [0,2,3,5]
            got = self.run_pair(now)
            for b, ctx in (("cond", 1), ("uncond", -1)):
                active = now[:, ids]
                for block in self.model.blocks:
                    k, v = old[block.attn1, b]
                    k[:, ids] = active + torch.tensor(ids).view(-1, 1)
                    v[:, ids] = active + ctx
                    weights = ((active @ k.transpose(1,2))*.1).softmax(-1)
                    active = active + .1*(weights @ v)
                    actual = state.kv[block.attn1, b]
                    torch.testing.assert_close(actual[0], k)
                    torch.testing.assert_close(actual[1], v)
                    self.assertEqual(block.sizes[-2:], [2,2])
                full = now + past[b]
                full[:, ids] = active
                torch.testing.assert_close(got[b], (full*3+1)*2)
                torch.testing.assert_close(state.residual[b][:, skip], past[b][:, skip])
            self.assertEqual(state.last.tolist(), [1,2,1,1,2,1])
            delta = (state.residual["cond"] - past["cond"]).abs().mean(-1)[0]
            torch.testing.assert_close(state.rate, delta)

    def test_cfg_updates(self):
        state = self.state("cfg_sigma", steps=4)
        with state.install(self.model, lambda: self.branch):
            self.run_pair(self.x)
            old = {b: v.clone() for b,v in state.residual.items()}
            x = self.x+.3
            current = self.run_pair(x)
            dc, du = [current[b] - ((x+old[b])*3+1)*2 for b in ("cond","uncond")]
            expected = (du+6*(dc-du)).abs().mean(-1)[0]/.25
            torch.testing.assert_close(state.rate, expected)
            state.rate.zero_()
            self.run_pair(x+.1)
            state.rate[3] = 2.
            self.run_pair(x+.2)
            self.assertEqual(state.rows[-1]["promoted"], 1)
            self.assertEqual(state.rows[-1]["active"], 2)
            self.assertEqual(state.last[3].item(), 3)

    def test_max_age_and_cleanup(self):
        state = self.state("middle_step", steps=4, max_age=2)
        with state.install(self.model, lambda: self.branch):
            for _ in range(4):
                self.run_pair(self.x)
        self.assertEqual([r["active"] for r in state.rows], [6,6,0,6])
        with self.assertRaisesRegex(ValueError, "deliberate"):
            with self.state("fixed").install(self.model, lambda: self.branch):
                raise ValueError("deliberate")
        for layer in self.model.blocks:
            self.assertNotIn("forward", layer.__dict__)
            self.assertFalse(layer.attn1._forward_pre_hooks)

    def test_video_error(self):
        x = torch.zeros(2, 2, 3).numpy()
        y = x + 255
        results = frame_errors([x, x], [x, y])
        self.assertEqual(results["rgb_mae"], .5)
        self.assertAlmostEqual(results["psnr_db"], 3.0103, places=4)
        with self.assertRaises(ValueError):
            frame_errors([x], [x, x])

    def test_live_decisions(self):
        for mode in ADAPTIVE:
            state = TokenCache(mode, torch.linspace(1., 0., 51), 50, .12,
                               max_age=5, warmup=2, tail=2)
            with state.install(self.model, lambda: self.branch):
                for t in range(50):
                    self.run_pair(self.x * (1 + .13*t))
                    self.assertLess((t-state.last).max().item(), 5)
                self.assertEqual(state.refreshes.sum().item(),
                                 sum(r["active"] for r in state.rows))
                self.assertTrue(any(0 < r["active"] < 6 for r in state.rows))
                self.assertEqual([r["active"] for r in state.rows[-2:]], [6,6])

    def test_signal_and_distance_are_independent(self):
        # First interval is 0.1, then 0.3. Age alone would give a ratio of one.
        sigmas = torch.tensor([1., .9, .6, .5])
        for mode in ADAPTIVE:
            with self.subTest(mode=mode):
                state = TokenCache(mode, sigmas, 4, .5, warmup=2, tail=0)
                with state.install(self.model, lambda: self.branch):
                    self.run_pair(self.x)
                    old = {b: v.clone() for b, v in state.residual.items()}
                    x = self.x+.3
                    current = self.run_pair(x)
                    if mode.startswith("cfg"):
                        dc, du = [current[b] - ((x+old[b])*3+1)*2
                                  for b in ("cond", "uncond")]
                        change = (du+6*(dc-du)).abs().mean(-1)[0]
                    else:
                        change = (state.residual["cond"]-old["cond"]).abs().mean(-1)[0]
                    use_sigma = mode.endswith("sigma")
                    torch.testing.assert_close(state.rate, change / (.1 if use_sigma else 1.))
                    state.threshold = float(change.max()) * 1.5
                    self.run_pair(x+.1)
                    self.assertEqual(state.active > 0, use_sigma)
                    self.run_pair(x+.2)

    def test_timing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for mode, ms in [("dense",20), ("fixed",10)] + list(zip(ADAPTIVE, [11,9,12,14])):
                folder = root/mode
                folder.mkdir()
                (folder/"metrics.json").write_text(json.dumps(dict(
                    mode=mode, steps=2, active_fraction=1., latent_rel_l1=0.)))
                (folder/"perf.json").write_text(json.dumps(dict(
                    denoise_steps_ms=[dict(step=i,duration_ms=ms) for i in (0,1)])))
                (folder/"activity.csv").write_text("step,active\n1,6\n2,6\n")
            results = compare(root, videos=False)
            self.assertEqual(len(results), 6)
            self.assertEqual(results[1]["speedup"], 2.0)
            self.assertAlmostEqual(results[-1]["speedup_after_first"], 20/14)
            import csv
            with (root/"sigma_minus_step.csv").open() as f:
                differences = list(csv.DictReader(f))
            self.assertEqual(len(differences), 2)
            self.assertAlmostEqual(float(differences[0]["delta_denoise_s"]), -.004)
            self.assertAlmostEqual(float(differences[1]["delta_denoise_s"]), .004)


if __name__ == "__main__":
    unittest.main()
