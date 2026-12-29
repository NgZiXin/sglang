"""Match Experiment 30 Street's refresh rate using constant lambda per video."""
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = 0.6390494505494505
TOLERANCE = .005  # half a percentage point
# Observed Street seed 42 baselines from experiments 26 and 28.
BASELINES = {
    "absolute": {.5: (.023, .5331312576312577), 1: (.0047958, .5282313797313797)},
    "relative": {.5: (.02225, .5613583638583639), 1: (.0046661, .5526782661782662)},
}
START = {.5: (.020, .016), 1: (.0040, .0032)}


def next_lambda(points, signal, alpha):
    if len(points) < 2:
        return START[alpha][len(points)]
    if len(points) >= 4 or min(abs(rate-TARGET) for _, rate in points) <= TOLERANCE:
        return None
    # Use the tightest measured bracket. No adaptation inside a generation.
    pairs = sorted(points + [BASELINES[signal][alpha]])
    brackets = [(b-a, a, b, u, v) for (a,u),(b,v) in zip(pairs,pairs[1:])
                if u > TARGET > v]
    if not brackets:
        return round(min(x for x, _ in points)*.8, 6)
    width, a, b, u, v = min(brackets)
    result = round(a + width*(u-TARGET)/(u-v), 6)
    if not a < result < b:
        result = round((a+b)/2, 6)
    return result if a < result < b else None


def read_result(folder, lam, signal, alpha):
    mode = "historical_cfg_sqrt_poly" if alpha == .5 else "historical_cfg_poly"
    if signal == "relative":
        mode = "relative_" + mode
    stats = json.loads((folder/"metrics.json").read_text())
    with (folder/"steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    if (stats["lambda_value"] != lam or stats["alpha"] != alpha or stats["max_age"] is not None
            or stats["mode"] != mode
            or int((folder/"seed.txt").read_text()) != 42
            or [int(r["step"]) for r in steps] != list(range(1,51))):
        raise ValueError(f"Unexpected settings in {folder}")
    rate = sum(int(r["active"]) for r in steps)/(50*32760)
    if abs(rate-stats["active_fraction"]) > 1e-8:
        raise ValueError("Inconsistent refresh rate")
    return dict(case="street", seed=42, signal=signal, **stats, target=TARGET,
                gap_pp=100*(rate-TARGET),
                steps_9_15=sum(float(r["fraction"]) for r in steps[8:15])/7,
                denoise_s=sum(float(r["duration_ms"]) for r in steps)/1000,
                after_first_s=sum(float(r["duration_ms"]) for r in steps[1:])/1000,
                video=f"{folder.parent.name}/{folder.name}/video.mp4")


def search(root, signal, alpha, results):
    group = root/f"alpha_{alpha}"
    group.mkdir()
    points, runs = [], []
    while (lam := next_lambda(points, signal, alpha)) is not None:
        folder = group/f"lambda_{lam:.6f}"
        print(f"Street seed 42, {signal} CFG, alpha={alpha}, lambda={lam:.6f}")
        subprocess.run(["bash", str(HERE/"generate.sh"), str(folder), str(lam), str(alpha), signal], check=True)
        result = read_result(folder, lam, signal, alpha)
        runs.append(result)
        results.append(result)
        points.append((lam, result["active_fraction"]))
        best = min(runs, key=lambda r: abs(r["gap_pp"]))
        for row in runs:
            row["closest"] = int(row is best)
        with (root/"summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"Closest so far {best['video']}  {best['active_fraction']:.2%}  "
              f"gap {best['gap_pp']:+.2f} percentage points")
    if abs(best["gap_pp"]) > 100*TOLERANCE:
        print("No run within 0.5 percentage points. Report the remaining gap.")


def main(root, signal):
    results = []
    for alpha in (.5, 1):
        search(root, signal, alpha, results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
