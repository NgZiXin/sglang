"""Offline replay using historical CFG with Experiment 26's threshold schedule."""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ABS_SCALE = 0.023
REL_SCALE = 0.0200618  # Matched to ABS_SCALE on horse, seed 42 only.
FIELDS = ("refresh", "abs_mae", "rel_mae", "missed_abs", "missed_rel")


def schedule(sigma):
    with (HERE.parent / "experiment26/schedule.txt").open() as fp:
        rows = list(csv.DictReader(fp))
    grid = [int(r["timestep"]) for r in rows]
    if not np.array_equal((1000*sigma.astype(float)).astype(int), grid):
        raise ValueError("Expected the Wan 50-step shift-8 grid")
    poly = np.array([float(r["e_poly"]) for r in rows[4:48]])
    if not np.all(np.isfinite(poly) & (poly > 0)):
        raise ValueError("Invalid embedding signal")
    return np.sqrt(poly)


class Replay:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.prompt, self.seed = str(z["prompt"]), int(z["seed"])
            self.s, self.e, self.mag = z["sigmas"], z["cfg_mae"], z["velocity_l1"]
            t, a = np.tril_indices(50, -1)
            if (int(z["version"]) != 27 or float(z["guidance"]) != 6
                    or not np.array_equal(z["step"], t+1)
                    or not np.array_equal(z["anchor"], a+1)):
                raise ValueError("Unexpected capture format")
            n = int(np.prod(z["grid"]))
        if (self.e.shape != (1225, n) or self.mag.shape != (50, n)
                or self.s.shape != (50,) or not np.all(np.diff(self.s) < 0)
                or not all(np.isfinite(x).all() and x.min() >= 0 for x in (self.e, self.mag))):
            raise ValueError("Invalid measurements")
        self.ids = np.arange(n)
        self.factor = schedule(self.s)

    def run(self, relative, lam):
        # Zero-based t. Step four is the last mandatory warmup refresh.
        last = np.full(len(self.ids), 3, np.int32)
        observed = self.e[5]  # step 3 -> 4
        if relative:
            observed = observed / (self.mag[3] + 1e-8)
        rate = observed / (self.s[2] - self.s[3])
        rows = []
        for t in range(4, 48):
            gap = self.s[last] - self.s[t]
            pick = rate * gap > lam / self.factor[t-4]
            # Current dense values are for evaluation and post-refresh updates only.
            y = self.e[t*(t-1)//2 + last, self.ids]
            r = y / (self.mag[t] + 1e-8)
            rows.append((pick.mean(), (y * ~pick).mean(), (r * ~pick).mean(),
                         ((y > .10) & ~pick).mean(), ((r > .10) & ~pick).mean()))
            rate = np.where(pick, (r if relative else y) / gap, rate)
            last[pick] = t
        return np.array(rows)

    def match(self, relative, target):
        lo, hi = 0., .12
        while cost(self.run(relative, hi)) > target and hi < 1e5:
            hi *= 2
        best = None
        for _ in range(20):
            mid = (lo+hi)/2
            rows = self.run(relative, mid)
            diff = cost(rows) - target
            if best is None or abs(diff) < best[0]:
                best = abs(diff), mid, rows
            if abs(diff) < 1e-6:
                break
            if diff > 0:
                lo = mid
            else:
                hi = mid
        return best[1:]


def cost(rows):
    return (6 + rows[:, 0].sum()) / 50


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(replay, case):
    base = replay.run(False, ABS_SCALE)
    runs = [
        ("absolute", ABS_SCALE, base),
        ("relative_same_lambda", ABS_SCALE, replay.run(True, ABS_SCALE)),
        ("relative_horse_scale", REL_SCALE, replay.run(True, REL_SCALE)),
        ("relative_matched", *replay.match(True, cost(base))),
        ("absolute_40", *replay.match(False, .40)),
        ("relative_40", *replay.match(True, .40)),
    ]
    summary, steps = [], []
    for mode, lam, rows in runs:
        meta = dict(case=case, seed=replay.seed, method=mode, lambda_value=lam)
        stats = dict(zip(FIELDS[1:], rows.mean(0)[1:]))
        for phase, part in (("early", rows[:6]), ("middle", rows[6:-6]), ("late", rows[-6:])):
            stats.update({phase+"_"+k: v for k,v in zip(FIELDS[:3], part.mean(0))})
        summary.append(dict(**meta, refresh=cost(rows), **stats))
        for step, row in enumerate(rows, 5):
            steps.append(dict(**meta, step=step, threshold=lam/replay.factor[step-5],
                              **dict(zip(FIELDS, row))))
        print(f"{case} {mode}  {cost(rows):.3%}  abs={stats['abs_mae']:.6f}  rel={stats['rel_mae']:.6f}")
    return summary, steps


def main(root):
    summary, steps = [], []
    with (HERE.parent / "experiment12/prompts.tsv").open() as f:
        prompts = dict(csv.reader(f, delimiter="\t"))
    for case in ("harp", "street"):
        replay = Replay(root / case / "measurements.npz")
        if replay.seed != 42 or replay.prompt != prompts[case]:
            raise ValueError(f"Unexpected seed or prompt for {case}")
        a, b = compare(replay, case)
        summary.extend(a)
        steps.extend(b)
    write(root / "summary.csv", summary)
    write(root / "steps.csv", steps)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
