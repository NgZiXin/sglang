import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from compare import compare
from f4_cache import F4Cache, MODES, distance

torch.set_num_threads(1)


class Front(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, x, context, temb, freqs, rope_cos_sin_cache=None):
        self.sizes.append(x.shape[1])
        return x + temb / 4


class Attention(nn.Module):
    def forward(self, q, k, v):
        self.seen = (q.shape[1], k.shape[1])
        return (q @ k.transpose(1, 2) * .1).softmax(-1) @ v


class Middle(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()
        self.sizes = []

    def forward(self, x, context, temb, freqs, rope_cos_sin_cache=None):
        self.sizes.append(x.shape[1])
        assert torch.equal(freqs[0], rope_cos_sin_cache[:, :1])
        return x + .01*self.attn1(x, x + freqs[0], x + context)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Front() for _ in range(4)] +
                                    [Middle() for _ in range(26)])

    def forward(self, x, delta, branch):
        p = torch.arange(x.shape[1], dtype=x.dtype)[:, None]
        for block in self.blocks:
            x = block(x, 1 if branch == "cond" else -1, delta, (p, -p),
                      rope_cos_sin_cache=torch.cat((p, -p), 1))
        return x


class TestF4(unittest.TestCase):
    def setUp(self):
        self.model = Tiny()
        self.x = torch.arange(12., dtype=torch.float64).view(1, 6, 2)/10
        self.branch = "cond"

    def pair(self, shift, t=0):
        out = {}
        for b in ("cond", "uncond"):
            self.branch = b
            # Deliberately different unconditional residual. Mask must be shared.
            delta = shift if b == "cond" else shift*2
            out[b] = self.model(self.x + t, delta, b)
        return out

    def hooks(self, state):
        return state.install(self.model, lambda: self.branch)

    def test_global_ratio_of_means(self):
        ref = torch.tensor([[[1., 1.], [9., 9.]]])
        now = ref + 1
        torch.testing.assert_close(distance("global_relative", now, ref), torch.tensor(.2))
        torch.testing.assert_close(distance("f4_relative", now, ref), torch.tensor([1., 1/9]))
        self.assertTrue(torch.isfinite(distance("f4_relative", now, ref*0)).all())

    def test_per_token_reference_and_full_context(self):
        for mode in ("f4_absolute", "f4_relative"):
            self.model = Tiny()
            state = F4Cache(mode, 3, .25, warmup=1, tail=0)
            with self.hooks(state):
                delta = torch.ones_like(self.x)
                self.pair(delta)
                past = {b: x.clone() for b, x in state.middle.items()}
                old = {k: (a.clone(), b.clone()) for k,(a,b) in state.kv.items()}
                self.assertEqual(len(old), 52)
                delta += .15
                ids = [1, 4]
                delta[:, ids] += .3
                got = self.pair(delta, t=.2)
                self.assertEqual(state.last.tolist(), [0,1,0,0,1,0])
                torch.testing.assert_close(state.ref[:, 0], torch.ones_like(delta[:, 0]))
                for b, ctx in (("cond", 1), ("uncond", -1)):
                    h4 = self.x + .2 + delta * (1 if ctx == 1 else 2)
                    active = h4[:, ids]
                    for block in self.model.blocks[4:]:
                        k, v = old[block.attn1, b]
                        k[:, ids] = active + torch.tensor(ids).view(-1, 1)
                        v[:, ids] = active + ctx
                        active = active + .01*((active @ k.transpose(1,2)*.1).softmax(-1) @ v)
                        self.assertEqual(block.attn1.seen, (2,6))
                        torch.testing.assert_close(state.kv[block.attn1,b][0], k)
                    expected = h4 + past[b]
                    expected[:, ids] = active
                    torch.testing.assert_close(got[b], expected)
                # A second small change crosses only against the original reference.
                self.pair(delta+.15)
                self.assertEqual(state.last.tolist(), [2,1,2,2,1,2])
                for block in self.model.blocks[:4]:
                    self.assertEqual(block.sizes, [6]*6)
                for block in self.model.blocks[4:]:
                    self.assertEqual(block.sizes, [6,6,2,2,4,4])

    def test_singleton(self):
        state = F4Cache("f4_absolute", 2, .25, warmup=1, tail=0)
        with self.hooks(state):
            delta = torch.ones_like(self.x)
            self.pair(delta)
            delta[:, 3] += 1
            self.pair(delta)
            self.assertEqual(state.refreshes.tolist(), [1,1,1,2,1,1])
            self.assertEqual(state.rows[-1]["padding"], 1)
            self.assertEqual(self.model.blocks[-1].attn1.seen, (2,6))

    def test_global_and_empty(self):
        for mode in MODES:
            self.model = Tiny()
            state = F4Cache(mode, 4, .5, warmup=1, tail=0, max_age=2)
            with self.hooks(state):
                x = torch.ones_like(self.x)
                self.pair(x)
                past = state.middle["cond"].clone()
                result = self.pair(x+.125, t=1)
                torch.testing.assert_close(result["cond"], self.x+1+x+.125+past)
                self.pair(x+.125)
                x[:, 0] += 1
                self.pair(x)
                if mode == "global_relative":
                    self.assertFalse(state.kv)
                    self.assertEqual(state.active, 0)
                else:
                    self.assertEqual(state.active, 1)
                self.assertEqual([r["active"] for r in state.rows[:3]], [6,0,6])

    def test_50_steps(self):
        for mode in MODES:
            self.model = Tiny()
            state = F4Cache(mode, 50, .12, max_age=6)
            with self.hooks(state):
                for t in range(50):
                    self.pair(1+self.x*.08*t)
                    self.assertLess((t-state.last).max().item(), 6)
                self.assertEqual(state.refreshes.sum().item(), sum(r["active"] for r in state.rows))
                self.assertEqual([r["active"] for r in state.rows[-2:]], [6,6])
                counts = {r["active"] for r in state.rows}
                if mode == "global_relative":
                    self.assertEqual(counts, {0,6})
                else:
                    self.assertTrue(counts - {0,6})
            self.assertFalse(state.kv)

    def test_forced_dense_equivalence_and_cleanup(self):
        x = torch.ones_like(self.x)
        dense = self.pair(x)
        for mode in MODES:
            with self.hooks(F4Cache(mode, 2, .15, warmup=2, tail=0)):
                for _ in range(2):
                    out = self.pair(x)
                    for b in out:
                        torch.testing.assert_close(out[b], dense[b], atol=0, rtol=0)
        with self.assertRaisesRegex(RuntimeError, "conditional"):
            with self.hooks(F4Cache("f4_relative", 5, .1)):
                self.branch = "uncond"
                self.model(self.x, x, self.branch)
        self.assertFalse(self.model.blocks[0]._forward_pre_hooks)
        for block in self.model.blocks[4:]:
            self.assertNotIn("forward", block.__dict__)
            self.assertFalse(block.attn1._forward_pre_hooks)

    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for mode in ("dense", *MODES):
                path = root/mode
                path.mkdir()
                (path/"metrics.json").write_text(json.dumps(dict(
                    mode=mode, steps=2, tokens=6, front=4, blocks=30,
                    block_fraction=1., active_fraction=1., latent_rel_l1=0.)))
                (path/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=[
                    dict(step=0, duration_ms=50),
                    dict(step=1, duration_ms=20 if mode=="dense" else 10)])))
                (path/"activity.csv").write_text("step,active,padding\n1,6,0\n2,6,0\n")
            results = compare(root, videos=False, require_all=True)
            self.assertEqual(len(results), 4)
            (root/"global_relative"/"activity.csv").write_text(
                "step,active,padding\n1,6,0\n2,3,0\n")
            with self.assertRaisesRegex(ValueError, "Partial refresh"):
                compare(root, videos=False, require_all=True)
            self.assertEqual(results[-1]["speedup_after_first"], 2.0)


if __name__ == "__main__":
    unittest.main()
