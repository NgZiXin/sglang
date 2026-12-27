"""Aggregate completed cases with the dense case as the timing reference."""
import csv
import json
import math
import sys
from pathlib import Path
from budget import refresh_fraction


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


CASES = {"dense": 0, "db_w2": 2, "db_w4": 4}


def montage(root, cases=CASES):
    """Synchronized full-size views, with no interpolation or retiming."""
    from contextlib import ExitStack
    import imageio.v2 as io
    import numpy as np

    with ExitStack() as stack:
        readers = [stack.enter_context(io.get_reader(str(root/c/"video.mp4"), "ffmpeg"))
                   for c in cases]
        writer = stack.enter_context(io.get_writer(str(root/"comparison.mp4"), fps=16,
                                     codec="libx264", quality=9, macro_block_size=16))
        for frames in zip(*readers, strict=True):
            from PIL import Image, ImageDraw, ImageFont
            tiles = []
            for frame, title in zip(frames, ("Dense", "Global F4 + CFG   /   Warmup 2", "Global F4 + CFG   /   Warmup 4"), strict=True):
                tile = Image.fromarray(frame)
                draw = ImageDraw.Draw(tile)
                try:
                    font = ImageFont.truetype("DejaVuSans.ttf", 20)
                except OSError:
                    font = ImageFont.load_default()
                draw.rectangle((0,0,draw.textbbox((12,6),title,font=font)[2]+12,37),fill="#102235")
                draw.text((12,6),title,font=font,fill="white")
                tiles.append(np.asarray(tile))
            writer.append_data(np.concatenate(tiles, axis=1))


def compare(root, videos=True, require_all=True, cases=CASES):
    rows = []
    for mode in cases:
        folder = root/mode
        if not (folder/"metrics.json").exists():
            if mode == "dense" or require_all:
                raise FileNotFoundError(f"Missing metrics for {mode}")
            continue
        row = json.loads((folder/"metrics.json").read_text())
        policy = mode
        if row["mode"] != policy:
            raise ValueError(f"Case mismatch for {mode}")
        row["case"] = mode
        if (row["steps"], row["tokens"]) != (50, 32760):
            raise ValueError("Unexpected video configuration")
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
        if mode != "dense" and (row["warmup"], row["tail"], row["max_age"]) != (cases[mode], 2, None):
            raise ValueError("Unexpected cache schedule")
        expected = sum(int(r["active"]) for r in activity)/(steps*row["tokens"])
        if not math.isclose(row["active_fraction"], expected):
            raise ValueError("Inconsistent refresh frequency")
        start = cases[mode]
        row["adaptive_fraction"] = sum(int(r["active"]) for r in activity[start:-2]) / ((steps-start-2)*row["tokens"]) if start else None
        row["common_fraction_5_48"] = sum(int(r["active"]) for r in activity[4:-2]) / (44*row["tokens"])
        if start:
            if start == 2:
                alpha = row["alpha"]
            if row["alpha"] != alpha:
                raise ValueError("Different F4 multipliers")
            for r in activity:
                t = int(r["step"])
                expected_count = row["tokens"]
                if start < t <= steps-2:
                    expected_count = round(row["tokens"]*refresh_fraction(float(r["global_f4"]),alpha))
                if int(r["active"]) != expected_count:
                    raise ValueError("Unexpected global refresh count")
        for r in activity:
            if (int(r["step"]) <= start or int(r["step"]) > steps-2) and int(r["active"]) != row["tokens"]:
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
        print("{case:12} {active_fraction:6.1%} active  {denoise_s:7.2f}s  "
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
    compare(root)
    montage(root)
