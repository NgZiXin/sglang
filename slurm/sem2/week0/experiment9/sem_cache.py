"""SemCache-inspired Wan experiment. Reuse Experiment 4's sparse KV/CFG execution."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache

MODES = ("cfg_sigma", "motion", "cfg_psa", "cfg_motion", "cfg_both")
LAYERS = (*range(5), *range(12, 17), *range(25, 30))


def semantic_score(x, y, sm=1.0):
    # Eqs. 3-7 on layer-averaged cross-attention inputs and outputs.
    a, b = x.float().flatten(), y.float().flatten()
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    mag = torch.tanh((nb-na) / (na+1e-8) / sm)
    cosine = (torch.dot(a,b) / (na*nb).clamp_min(1e-8)).clamp(-1,1)
    direction = (1-cosine)/2
    return torch.stack((mag, direction, .2*mag + .8*direction))


def motion_scores(latent):
    # Wan patch embedding input is [1,C,F,H,W]. Frame zero has no predecessor.
    if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[2] < 2:
        raise ValueError("Expected a single multi-frame Wan latent")
    frames = latent[0].transpose(0,1).float().flatten(1)
    norm = torch.linalg.vector_norm(frames, dim=1)
    diff = torch.linalg.vector_norm(frames[1:]-frames[:-1], dim=1)
    values = diff / (norm[1:] + norm[:-1] + 1e-8)
    return torch.cat((values[:1], values))


def motion_gate(scores, ratio):
    # Percentile over the F-1 actual transitions, with strict comparison (Eq. 10).
    cutoff = torch.quantile(scores[1:], 1-ratio)
    return scores > cutoff, cutoff


class SemCache(TokenCache):
    def __init__(self, mode, *args, ratio=.2, sm=1., **kwargs):
        if mode not in MODES or not 0 < ratio < 1 or not math.isfinite(sm) or sm <= 0:
            raise ValueError("Invalid SemCache configuration")
        super().__init__("fixed" if mode == "motion" else "cfg_sigma", *args, **kwargs)
        self.max_age = None  # No expiration. Only the initial forced step uses base select.
        self.policy, self.ratio, self.sm = mode, ratio, sm
        self.use_psa = mode in ("cfg_psa","cfg_both")
        self.use_motion = mode in ("motion","cfg_motion","cfg_both")
        self.ages, self.samples, self.motion_log, self.threshold_log = [], [], [], []
        self.scores = self.psa = None
        self.seen = 0

    def latent_hook(self, module, args):
        if not self.pending:
            self.scores = motion_scores(args[0])

    def cross_hook(self, module, args, output):
        if self.branch != "cond" or not self.t or self.ids is not None:
            return
        x, y = args[0], output
        if x.shape != y.shape or x.shape[1] != self.n:
            raise ValueError("Unexpected cross-attention shape")
        if self.seen == 0:
            self.xsum = x.to(dtype=torch.float32, copy=True)
            self.ysum = y.to(dtype=torch.float32, copy=True)
        else:
            self.xsum.add_(x)
            self.ysum.add_(y)
        self.seen += 1
        if self.seen == len(LAYERS):
            sample = semantic_score(self.xsum.div_(self.seen), self.ysum.div_(self.seen), self.sm)
            self.samples.append((self.t+1, sample))
            self.psa = sample[2] if self.psa is None else self.psa + (sample[2]-self.psa)/len(self.samples)
            self.xsum = self.ysum = None

    def select(self, x):
        if self.t == 0:
            super().select(x)
        else:
            if x.shape[1] != self.n or self.t >= self.steps:
                raise ValueError("Unexpected token grid or step")
            self.age = self.t-self.last
            self.elapsed = self.sigma[self.last]-self.sigma[self.t]
            forced = self.t < self.warmup or self.t >= self.steps-self.tail
            self.ids = None
            promoted = False
            if not forced:
                gate = None
                if self.use_motion:
                    if self.scores is None or self.n % self.scores.numel():
                        raise RuntimeError("Missing latent or invalid frame grid")
                    keep, cutoff = motion_gate(self.scores, self.ratio)
                    self.motion_log.append((self.t+1, self.scores, keep, cutoff))
                    gate = keep.repeat_interleave(self.n//keep.numel())
                if self.policy == "motion":
                    mask = gate
                else:
                    threshold = self.threshold
                    if self.use_psa:
                        if self.psa is None:
                            raise RuntimeError("Missing warmup PSA measurements")
                        # Map the dimensionless score to historical-CFG error units.
                        threshold = threshold * (self.psa/.4).clamp(.5, 2.)
                        self.threshold_log.append((self.t+1, self.psa, threshold))
                    mask = self.rate*self.elapsed > threshold
                    if gate is not None:
                        mask = mask & gate
                ids = mask.nonzero().flatten()
                if ids.numel() == 1:
                    extra = (ids + 1) % self.n
                    ids = torch.cat((ids, extra)).sort().values
                    promoted = True
                if ids.numel() < self.n:
                    self.ids = ids
            self.active = self.n if self.ids is None else self.ids.numel()
            self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                                  fraction=self.active/self.n, forced=int(forced),
                                  promoted=int(promoted)))
        self.scores = None
        self.seen = 0

    def commit(self):
        if self.use_psa and self.t and self.ids is None and self.seen != len(LAYERS):
            raise RuntimeError("Incomplete cross-attention sampling")
        super().commit()
        self.ages.append((self.t-1-self.last).to(torch.int16))

    @contextmanager
    def install(self, model, branch):
        handles = []
        try:
            if self.use_motion:
                handles.append(model.patch_embedding.register_forward_pre_hook(self.latent_hook))
            if self.use_psa:
                for i in LAYERS:
                    handles.append(model.blocks[i].attn2.register_forward_hook(self.cross_hook))
            with super().install(model, branch):
                yield
        finally:
            for h in handles:
                h.remove()
            self.xsum = self.ysum = None

    def report(self, folder, write):
        if self.samples:
            write(folder/"psa.csv", [dict(step=i, magnitude=m, direction=d, score=p)
                  for i, values in self.samples for m,d,p in [values.tolist()]])
            write(folder/"thresholds.csv", [dict(step=i, running_psa=float(p), threshold=float(t))
                  for i,p,t in self.threshold_log])
        if self.motion_log:
            rows = []
            for step, scores, keep, cutoff in self.motion_log:
                cutoff = float(cutoff)
                for f, (score, selected) in enumerate(zip(scores.tolist(), keep.tolist())):
                    rows.append(dict(step=step, frame=f, motion=score, cutoff=cutoff, selected=int(selected)))
            write(folder/"motion.csv", rows)
