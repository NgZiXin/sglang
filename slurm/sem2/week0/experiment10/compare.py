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


CASES = ("dense", "cfg_sigma", "abs_step", "abs_sigma", "rel_step", "rel_sigma")


def montage(root):
    """Synchronized full-size views, with no interpolation or retiming."""
    from contextlib import ExitStack
    import imageio.v2 as io
    import numpy as np

    with ExitStack() as stack:
        readers = [stack.enter_context(io.get_reader(str(root/c/"video.mp4"), "ffmpeg"))
                   for c in CASES]
        writer = stack.enter_context(io.get_writer(str(root/"comparison.mp4"), fps=16,
                                     codec="libx264", quality=9, macro_block_size=16))
        for frames in zip(*readers, strict=True):
            top = np.concatenate(frames[:3], axis=1)
            bottom = np.concatenate(frames[3:], axis=1)
            writer.append_data(np.concatenate([top, bottom], axis=0))


def compare(root, videos=True, require_all=True):
    matches = json.loads((root/"selected.json").read_text())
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
        if mode != "dense" and (row["warmup"], row["tail"], row["max_age"]) != (2, 2, None):
            raise ValueError("Unexpected cache schedule")
        expected = sum(int(r["active"]) for r in activity)/(steps*row["tokens"])
        if not math.isclose(row["active_fraction"], expected):
            raise ValueError("Inconsistent refresh frequency")
        for r in activity:
            if (int(r["step"]) <= 2 or int(r["step"]) > steps-2) and int(r["active"]) != row["tokens"]:
                raise ValueError("Incomplete warmup or tail")
            r["duration_ms"] = ms[int(r["step"])]
        write(folder/"steps.csv", activity)
        row["matched"] = matches[mode]["matched"]
        row["gap_pp"] = matches[mode]["gap_pp"]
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


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = compare(root, require_all=True)
    montage(root)
