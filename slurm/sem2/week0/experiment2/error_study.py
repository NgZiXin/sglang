"""Compare raw signal thresholds with CFG error tolerances on one dense trajectory."""
import csv
from pathlib import Path

import numpy as np
import torch

FRONTS = tuple(range(9))
GAPS = (1, 2, 4, 6, 8)
HORIZON = 10
TOLERANCES = tuple(i / 100 for i in range(6, 21, 2))



def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signals(front, maps, sigma, anchor):
    # maps[t, d][key] is a per-token comparison of t versus t-d.
    future = [maps[anchor+j, j] for j in range(1, HORIZON+1)]
    y = torch.stack([m["cfg"][front] for m in future])
    age = torch.arange(1, HORIZON+1, device=y.device, dtype=y.dtype)[:, None]
    ds = (sigma[anchor] - sigma[anchor+1:anchor+1+HORIZON]).abs()[:, None]
    rows = [("age", 0, age.expand_as(y)), ("sigma", 0, ds.expand_as(y))]
    for gap in GAPS:
        past = maps[anchor, gap]
        previous_ds = (sigma[anchor-gap] - sigma[anchor]).abs()
        for key in ("middle", "cfg"):
            rate = past[key][front]
            rows.append((key+"_step", gap, rate * (age / gap)))
            rows.append((key+"_sigma", gap, rate * (ds / previous_ds)))
    if front:
        for key in ("front_abs", "front_rel"):
            rows.append((key, 0, torch.stack([m[key][front] for m in future])))
    return y, [(front, name, gap) for name, gap, _ in rows], torch.stack([r[2] for r in rows])


def triggers(name):
    # Fixed grids independent of observed scores or labels. All scores are nonnegative.
    if name == "age":
        return list(range(HORIZON+1))
    if name == "sigma":
        return [0.] + np.geomspace(.001, 1., 31).tolist()
    # Relative front differences and absolute changes have different units.
    low, high = {
        "front_rel": (1e-5, 10.),
        "front_abs": (1e-5, 100.),
        "middle": (1e-4, 1000.),
        "cfg": (1e-4, 100.),
    }[name.split("_")[0] if name.startswith(("middle_", "cfg_")) else name]
    return [-1., 0.] + np.geomspace(low, high, 31).tolist() + [float("inf")]


def ranks(x):
    """Exact midranks along the last dimension, including ties."""
    vals, order = x.sort(dim=-1)
    i = torch.arange(x.shape[-1], device=x.device, dtype=torch.int32).expand_as(order)
    lo = torch.zeros_like(i)
    hi = torch.full_like(i, x.shape[-1]-1)
    unequal = vals[..., 1:] != vals[..., :-1]
    lo[..., 1:] = torch.where(unequal, i[..., 1:], 0)
    hi[..., :-1] = torch.where(unequal, i[..., :-1], x.shape[-1]-1)
    mid = (lo.cummax(-1).values + hi.flip(-1).cummin(-1).values.flip(-1)) * .5
    return torch.empty_like(x).scatter_(-1, order, mid)


def corr(x, y):
    u = x - x.mean(-1, keepdim=True)
    v = y - y.mean(-1, keepdim=True)
    norm = ((u*u).sum(-1) * (v*v).sum(-1)).sqrt()
    valid = (norm > 0) & (x.amax(-1) > x.amin(-1)) & (y.amax(-1) > y.amin(-1))
    return torch.where(valid, (u*v).sum(-1)/norm, torch.nan)


def crossing(x, tau):
    """Return age of first exceedance, or H+1 if right censored."""
    hit = x > tau
    return torch.where(hit.any(-2), hit.int().argmax(-2)+1, x.shape[-2]+1)


def timing(predicted, truth, horizon):
    # Only observed pairs have an exact time difference.
    both = (predicted <= horizon) & (truth <= horizon)
    d = predicted-truth
    return torch.stack([
        (truth <= horizon).expand_as(predicted).sum(-1),
        (predicted <= horizon).sum(-1),
        (d < 0).sum(-1), (d > 0).sum(-1),
        ((d == 0) & ~both).sum(-1),
        both.sum(-1), ((d == 0) & both).sum(-1),
        ((d.abs() <= 1) & both).sum(-1), (d.abs()*both).sum(-1),
        d.abs().sum(-1)
    ], -1)


def ratio(a, b):
    return a/b if b else float("nan")


def describe(key):
    return dict(front=key[0], signal=key[1], gap=key[2])


class Study:
    def __init__(self, folder, steps, sigmas):
        self.path = Path(folder)
        self.steps = steps
        self.maps, self.stats = {}, {}
        self.anchors = 0
        if steps <= HORIZON + max(GAPS):
            raise ValueError("Invalid trajectory length")
        sigmas = torch.as_tensor(sigmas).detach().float().flatten()[:steps]
        if len(sigmas) != steps or not torch.isfinite(sigmas).all() or not (sigmas.diff() < 0).all():
            raise ValueError("Expected one decreasing scheduler sigma per step")
        self.sigma = torch.cat([sigmas[:1], sigmas])
        save(self.path / "sigmas.csv",
             [dict(step=i, sigma=v) for i, v in enumerate(sigmas.tolist(), 1)])

    def add(self, t, maps):
        for d, values in maps.items():
            self.maps[t, d] = values
        a = t - HORIZON
        if a <= max(GAPS):
            return
        self.anchors += 1
        device = maps[HORIZON]["cfg"].device
        self.sigma = self.sigma.to(device)
        for n in FRONTS:
            y, keys, x = signals(n, self.maps, self.sigma, a)
            if not (torch.isfinite(x).all() & torch.isfinite(y).all()):
                raise ValueError(f"Nonfinite values for F{n}, anchor {a}")
            self.evaluate(n, keys, y, x)
        self.maps = {k: v for k, v in self.maps.items() if k[0] > a}
        if t == self.steps:
            self.finish()

    def evaluate(self, n, keys, y, x):
        if n not in self.stats:
            grids = [triggers(key[1]) for key in keys]
            # Ignore padding when writing the shorter age and sigma sweeps.
            length = max(map(len, grids))
            cuts = torch.tensor([g + [g[-1]]*(length-len(g)) for g in grids],
                                device=x.device, dtype=x.dtype).T
            self.stats[n] = (keys, cuts, {})
        _, cuts, accum = self.stats[n]

        def add(name, value):
            if name not in accum:
                accum[name] = value.double()
            else:
                accum[name].add_(value)

        add("count", torch.full((len(keys),), y.numel(), device=y.device, dtype=torch.long))
        for axis, xx, yy in (("temporal", x.transpose(1, 2), y.T),
                             ("spatial", x, y)):
            for metric in ("pearson", "spearman"):
                if metric == "spearman":
                    xx, yy = ranks(xx), ranks(yy)
                r = corr(xx, yy)
                add(axis+"_"+metric, r.nansum(-1, dtype=torch.float64))
                add(axis+"_"+metric+"_valid", torch.isfinite(r).sum(-1))
        # Independent decisions across ages, distinct from first crossing.
        thresholds = torch.tensor(TOLERANCES, device=y.device, dtype=y.dtype)
        violations = (y.flatten()[None, :] > thresholds[:, None]).float()
        truth = crossing(y[None], thresholds[:, None, None])
        for j, cut in enumerate(cuts):
            predicted = crossing(x, cut[:, None, None])
            # Broadcast each raw decision against all eight independent tolerances.
            p, q = torch.broadcast_tensors(predicted[:, None, :], truth[None])
            add(("timing", j), timing(p, q, HORIZON))
            reuse = (x <= cut[:, None, None]).flatten(1).float()
            add(("reuse", j), reuse.sum(1))
            add(("unsafe", j), reuse @ violations.T)
            add(("remaining", j), (reuse * y.flatten()).sum(1, dtype=torch.float64))

    def finish(self):
        if self.anchors != self.steps - HORIZON - max(GAPS):
            raise ValueError("Incomplete matched anchors")
        estimates, times, sweep = [], [], []
        for keys, _, accum in self.stats.values():
            data = {k: v.cpu().numpy() for k, v in accum.items()}
            for i, key in enumerate(keys):
                meta = dict(**describe(key), anchors=self.anchors)
                total = data["count"][i]
                n = total / HORIZON
                out = dict(**meta, samples=int(total))
                for k in ("temporal_pearson", "temporal_spearman", "spatial_pearson", "spatial_spearman"):
                    valid = data[k+"_valid"][i]
                    out[k] = ratio(data[k][i], valid)
                    out[k+"_valid"] = int(valid)
                estimates.append(out)
                for j, trigger in enumerate(triggers(key[1])):
                    reused = data["reuse", j][i]
                    for k, tol in enumerate(TOLERANCES):
                        fields = dict(**meta, tolerance=tol, trigger=trigger)
                        observed, called, early, late, neither, both, exact, within, err, capped = (
                            data["timing", j][i, k]
                        )
                        times.append(dict(**fields, windows=int(n),
                            actual_cross=observed/n, predicted_cross=called/n, early=early/n,
                            late=late/n, both_censored=neither/n, exact=exact/n,
                            both_observed=both/n, within_one_observed=ratio(within, both),
                            mae_observed=ratio(err, both), capped_mae=capped/n,
                            late_given_cross=ratio(late, observed)))
                        sweep.append(dict(**fields, recompute=1-reused/total,
                            unsafe_reuse=ratio(data["unsafe", j][i, k], reused),
                            remaining_mae=data["remaining", j][i]/total))
        save(self.path/"estimates.csv", estimates)
        save(self.path/"sweep.csv", sweep)
        save(self.path/"timing.csv", times)
