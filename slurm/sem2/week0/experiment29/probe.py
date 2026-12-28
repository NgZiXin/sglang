"""Paired KV intervention on the live Experiment 26 trajectory."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import TimeCache, STEPS


class KVProbe(TimeCache):
    def __init__(self, sigmas, timesteps):
        super().__init__(sigmas, timesteps, alpha=0.5)
        self.path = "live"
        self.pairs = {}
        self.records = []

    def select(self, x):
        super().select(x)
        if self.t == 0:
            self.alt_rate = torch.zeros_like(self.rate)
        self.alt_score = self.alt_rate * self.elapsed

    def attention(self, module, args):
        if self.path == "live":
            return super().attention(module, args)
        q, k, v = args
        if self.path == "dense":
            # Capture after RoPE. Neither shadow pass writes the live KV cache.
            self.layer_kv = (module, k.clone(), v.clone())
            return
        source, keys, values = self.layer_kv
        if source is not module or q.shape[1] != self.active:
            raise RuntimeError("Mismatched shadow attention")
        # Same sparse QKV operations as live. Substitute only the inactive KV.
        keys.index_copy_(1, self.ids, k)
        values.index_copy_(1, self.ids, v)
        self.layer_kv = None
        return q, keys, values

    def wrap(self, original, first, final, branch):
        live = super().wrap(original, first, final, branch)

        def forward(hidden_states, encoder_hidden_states, temb, freqs_cis,
                    rope_cos_sin_cache=None):
            result = live(hidden_states, encoder_hidden_states, temb, freqs_cis,
                          rope_cos_sin_cache)
            if self.ids is None:
                return result
            if first:
                self.dense = self.raw.clone()
                self.alt = self.take(self.raw)
            try:
                self.path = "dense"
                self.dense = original(self.dense, encoder_hidden_states, temb, freqs_cis,
                                      rope_cos_sin_cache=rope_cos_sin_cache)
                if self.active:
                    self.path = "fresh"
                    self.alt = original(self.alt, encoder_hidden_states, temb, self.freqs,
                                        rope_cos_sin_cache=self.rope)
            finally:
                self.path = "live"
                self.layer_kv = None
            if final and self.active:
                # Match the shape used by the live output projection.
                self.alt = result.clone().index_copy_(1, self.ids, self.alt)
            return result

        return forward

    def projected(self, module, args, result):
        if self.probing:
            return
        if self.ids is None:
            dense_diff = torch.zeros_like(result[0], dtype=torch.float32)
            correction = dense_diff
        else:
            self.probing = True
            try:
                def head(x):
                    return module(self.model.norm_out(x, *self.params))[0].float()
                dense_diff = head(self.dense) - result[0].float()
                correction = (self.take(head(self.alt) - result[0].float())
                              if self.active else self.take(dense_diff))
            finally:
                self.probing = False
                self.dense = self.alt = None
        self.pairs[self.branch] = (correction, dense_diff)
        super().projected(module, args, result)

    def commit(self):
        def guide(c, u):
            return u + self.guidance * (c - u)

        def mae(x):
            return x.abs().mean(-1)[0]

        dc, fc = self.pairs["cond"]
        du, fu = self.pairs["uncond"]
        correction = guide(dc, du)
        error = guide(fc, fu)
        # Both deltas compare to the exact same previous live residual.
        change = torch.zeros_like(self.rate)
        corrected = torch.zeros_like(change)
        if self.t and self.active:
            delta = guide(self.pending["cond"], self.pending["uncond"])
            if self.ids is None:
                change = corrected = mae(delta)
                self.alt_rate.copy_(corrected / self.elapsed)
            else:
                change.index_copy_(0, self.ids, mae(delta))
                corrected.index_copy_(0, self.ids, mae(delta + correction))
                self.alt_rate.index_copy_(0, self.ids, corrected[self.ids] / self.elapsed[self.ids])
        remaining = error.clone()
        if self.ids is not None:
            remaining.index_add_(1, self.ids, -correction)
        self.records.append(torch.stack((change, corrected, self.alt_score,
                                         mae(error), mae(remaining))))
        self.pairs.clear()
        super().commit()

    def save(self, folder, masks, scores):
        arrays = torch.stack(self.records).cpu().numpy()
        if not np.isfinite(arrays).all():
            raise RuntimeError("Nonfinite diagnostic")
        live, fresh, alt, error, remaining = arrays.transpose(1, 0, 2)
        np.savez_compressed(folder / "paired.npz", live_change=live, fresh_change=fresh,
                            fresh_priority=alt, dense_gap=error, fresh_dense_gap=remaining)
        for t, row in enumerate(self.rows):
            active = masks[t]
            threshold = row["threshold"]
            missed = (error[t] > .10) & ~active
            would = alt[t] > threshold if threshold is not None else active
            row.update(
                fresh_fraction=float(would.mean()),
                live_change=float(live[t].sum() / max(1, active.sum())),
                fresh_change=float(fresh[t].sum() / max(1, active.sum())),
                active_dense_gap=float(error[t, active].mean()) if active.any() else 0.,
                fresh_dense_gap=float(remaining[t, active].mean()) if active.any() else 0.,
                missed_fraction=float(missed.mean()),
                recovered_fraction=float((missed & would).mean()),
                live_priority=float(np.median(scores[t])) if threshold is not None else None,
                fresh_priority=float(np.median(alt[t])) if threshold is not None else None)
