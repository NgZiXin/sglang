"""Aggregate completed cases with the dense case as the timing reference."""
import csv
import json
import math
import sys
from pathlib import Path


def frame_errors(reference, candidate):
    import numpy as np
    absolute = squared = count = frames = 0
    for x, y in zip(reference, candidate, strict=True):
        if x.shape != y.shape:
            raise ValueError("Different video dimensions")
        diff = x.astype(np.float32) - y.astype(np.float32)
        absolute += np.abs(diff).sum(dtype=np.float64)
        squared += (diff*diff).sum(dtype=np.float64)
        count += diff.size
        frames += 1
    if not count:
        raise ValueError("No decoded frames")
    return dict(frames=frames, rgb_mae=absolute/(255*count),
                psnr_db=10*math.log10(255**2*count/squared) if squared else math.inf)


from policy import POLICIES, WARMUP

CASES = ("dense", *POLICIES)


def montage(root):
    """Synchronized full-size views, with no interpolation or retiming."""
    from contextlib import ExitStack
    import imageio.v2 as io
    import numpy as np

    cases = CASES
    filename = "comparison.mp4"
    with ExitStack() as stack:
        readers = [stack.enter_context(io.get_reader(str(root/c/"video.mp4"), "ffmpeg"))
                   for c in cases]
        writer = stack.enter_context(io.get_writer(str(root/filename), fps=16,
                                     codec="libx264", quality=9, macro_block_size=16))
        for frames in zip(*readers, strict=True):
            from PIL import Image, ImageDraw
            tiles = []
            for frame, name in zip(frames, cases, strict=True):
                tile = Image.fromarray(frame)
                draw = ImageDraw.Draw(tile)
                draw.rectangle((8, 8, 260, 32), fill="black")
                draw.text((16, 13), name.replace("_", " ").title().replace("Cfg", "CFG"), fill="white")
                tiles.append(np.asarray(tile))
            writer.append_data(np.hstack(tiles))


def compare(root, videos=True, require_all=True):
    rows = []
    for mode in CASES:
        folder = root/mode
        if not (folder/"metrics.json").exists():
            if mode == "dense" or require_all:
                raise FileNotFoundError(f"Missing metrics for {mode}")
            continue
        row = json.loads((folder/"metrics.json").read_text())
        if row["mode"] != mode:
            raise ValueError(f"Case mismatch for {mode}")
        perf = json.loads((folder/"perf.json").read_text())["denoise_steps_ms"]
        steps = row["steps"]
        if len(perf) != steps or {r["step"] for r in perf} != set(range(steps)):
            raise ValueError(f"Missing denoise timings for {mode}")
        ms = {r["step"]+1: r["duration_ms"] for r in perf}
        if any(v <= 0 or not math.isfinite(v) for v in ms.values()):
            raise ValueError("Invalid timing")
        with (folder/"activity.csv").open() as f:
            activity = list(csv.DictReader(f))
        if [int(r["step"]) for r in activity] != list(range(1, steps+1)):
            raise ValueError("Unexpected step numbers")
        if any(not 0 <= int(r["active"]) <= row["tokens"] for r in activity):
            raise ValueError(f"Invalid active count for {mode}")
        if mode != "dense" and (row["warmup"], row["tail"], row["max_age"]) != (WARMUP, 2, None):
            raise ValueError("Unexpected cache schedule")
        if (steps, row["tokens"]) != (50, 32760):
            raise ValueError("Unexpected video configuration")
        if mode != "dense":
            import numpy as np
            masks = np.load(folder/"selected.npy", allow_pickle=False)
            if masks.shape != (50, 21, 30, 52) or masks.dtype != np.bool_:
                raise ValueError("Invalid selection maps")
            if masks.sum(axis=(1,2,3)).tolist() != [int(r["active"]) for r in activity]:
                raise ValueError("Mask counts disagree with activity")
            scores = np.load(folder/"priority.npy", allow_pickle=False)
            if scores.shape != masks.shape or not np.isfinite(scores).all():
                raise ValueError("Invalid priority maps")
            for mask, score in zip(masks, scores):
                if mask.any() and not mask.all() and score[mask].min() < score[~mask].max():
                    raise ValueError(f"Non-top-k selection in {mode}")
            column, alpha = POLICIES[mode]
            if row["alpha"] != alpha:
                raise ValueError(f"Incorrect scale for {mode}")
            with (root/"schedule.txt").open() as f:
                for r, signal in zip(activity, csv.DictReader(f), strict=True):
                    t = int(r["step"])
                    ratio = 1 if t <= WARMUP or t > 48 else min(1., row["alpha"]*float(signal[column]))
                    if int(r["active"]) != round(ratio*row["tokens"]):
                        raise ValueError(f"Allocation mismatch at step {t}")
        expected = sum(int(r["active"]) for r in activity)/(steps*row["tokens"])
        if not math.isclose(row["active_fraction"], expected):
            raise ValueError("Inconsistent refresh frequency")
        for r in activity:
            if (int(r["step"]) <= WARMUP or int(r["step"]) > steps-2) and int(r["active"]) != row["tokens"]:
                raise ValueError("Incomplete warmup or tail")
            r["duration_ms"] = ms[int(r["step"])]
        write(folder/"steps.csv", activity)
        row["first_step_s"] = ms[1]/1000
        row["after_first_s"] = sum(v for i, v in ms.items() if i > 1)/1000
        row["denoise_s"] = sum(ms.values())/1000
        if mode == "dense":
            baseline = row["denoise_s"]
            baseline_after_first = row["after_first_s"]
        row["speedup_after_first"] = baseline_after_first / row["after_first_s"]
        row["speedup"] = baseline / row["denoise_s"]
        print("{mode:12} {active_fraction:6.1%} active  {denoise_s:7.2f}s  "
              "{speedup:5.2f}x  latent rel L1={latent_rel_l1:.4f}".format(**row))
        if videos:
            import imageio.v2 as io
            with io.get_reader(str(root/"dense"/"video.mp4"), "ffmpeg") as reference, \
                    io.get_reader(str(folder/"video.mp4"), "ffmpeg") as candidate:
                row.update(frame_errors(reference, candidate))
                if row["frames"] != 81:
                    raise ValueError("Expected 81 video frames")
        rows.append(row)
    write(root/"summary.csv", rows)
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def suite(root):
    results = []
    with (root/"prompts.tsv").open() as f:
        prompts = list(csv.reader(f, delimiter="\t"))
    if len(prompts) != 3 or len({name for name, _ in prompts}) != 3:
        raise ValueError("Expected three prompts")
    for name, prompt in prompts:
        folder = root/name
        if (folder/"prompt.txt").read_text().strip() != prompt:
            raise ValueError("Prompt mismatch")
        seed = int((folder/"seed.txt").read_text())
        for row in compare(folder):
            results.append(dict(case=name, prompt=prompt, seed=seed, **row))
        montage(folder)
    write(root/"summary.csv", results)


if __name__ == "__main__":
    suite(Path(sys.argv[1]).resolve())
