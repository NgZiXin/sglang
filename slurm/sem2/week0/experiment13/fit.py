"""Reproduce the horse-held-out coefficients from Experiment 12."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment12"))
from analyze import fit
from findings import collect


def train(suite):
    data = []
    keys = [(p, s) for p in ("harp", "lake", "still_life", "street", "surf")
            for s in (42, 123)]
    for prompt, seed in keys:
        case = suite / prompt / str(seed)
        with np.load(case / "measurements.npz", allow_pickle=False) as z:
            if int(z["seed"]) != seed or "horse" in str(z["prompt"]).lower():
                raise ValueError(case)
            data.append(collect(case / "analysis", prompt, seed, z["sigmas"])[2])
    X, y = map(np.concatenate, zip(*data))
    out = dict(suite=suite.name, training=keys, rows=len(y), tolerance=.1)
    for mode, cols in (("A", [0, 2]), ("B", [0, 2, 3])):
        x = X[:, cols]
        scale = x.std(0).clip(min=1e-8)
        z = (x-x.mean(0))/scale
        weights = np.linalg.solve(z.T@z + .01*len(y)*np.eye(len(cols)),
                                  z.T@(y-y.mean())) / scale
        bias = y.mean() - x.mean(0)@weights
        for row in x[::17]:
            np.testing.assert_allclose(np.clip(bias+row@weights, 0, 1),
                                       fit(np.vstack((x,row)), y), atol=1e-10)
        out[mode] = dict(intercept=bias, hist_fraction=weights[0],
                         delta_sigma=weights[1], mean_age=weights[2] if mode=="B" else 0.)
    return out


if __name__ == "__main__":
    result = train(Path(sys.argv[1]))
    Path(__file__).with_name("coefficients.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n")
