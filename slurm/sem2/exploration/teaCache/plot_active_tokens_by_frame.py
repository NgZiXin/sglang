"""Save one spatial token activity chart per latent frame, covering all steps.

python plot_active_tokens_by_frame.py path/to/experiment11 path/to/experiment12
python plot_active_tokens_by_frame.py path/to/threshold_0.04/steps.csv

Requires NumPy, Pillow and Matplotlib (for its bundled DejaVu fonts).
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont


def load_activity(path):
    cfg = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    grid = tuple(cfg["latent_patch_grid"])
    total = cfg["num_inference_steps"]
    n = math.prod(grid)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if [int(row["step"]) for row in rows] != list(range(1, total + 1)):
        raise ValueError(f"{path}: missing or unordered steps")

    with np.load(path.with_name("per_step_arrays.npz")) as data:
        steps, masks = data["steps"], data["active_masks"]
    if masks.shape != (len(steps), n) or not np.isin(masks, [0, 1]).all():
        raise ValueError(f"{path}: invalid active masks for grid {grid}")
    by_step = dict(zip(steps, masks))
    if len(by_step) != len(steps):
        raise ValueError(f"{path}: duplicate mask steps")

    activity = np.empty((total, n), dtype=np.uint8)
    for step, row in enumerate(rows, 1):
        # Warmup has no masks. A full fallback can override the recorded mask.
        mode = row["mode"]
        if mode in ("full", "skip"):
            activity[step - 1].fill(int(mode == "full"))
        elif mode == "partial" and step in by_step:
            activity[step - 1] = by_step[step]
        else:
            raise ValueError(f"{path}: missing mask or invalid mode at step {step}")
        if activity[step - 1].sum() != int(row["active_count"]):
            raise ValueError(f"{path}: active count mismatch at step {step}")
    return cfg, activity.reshape(total, *grid)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


def plot(path):
    cfg, activity = load_activity(path)
    total, frames, height, width = activity.shape
    run = next((p.name for p in path.parents if p.name.startswith("experiment")), "")
    output = path.parent / "active_tokens_by_frame"
    output.mkdir(exist_ok=True)
    cols = min(10, total)
    scale = max(1, math.ceil(230 / width))
    w, h = width * scale, height * scale
    dx, dy = w + 24, h + 62
    page_width = max(1850, cols * dx + 72)
    page_height = 160 + math.ceil(total / cols) * dy
    title, label, small, number = font(41, True), font(26), font(22), font(22, True)
    ink, muted = "#172e47", "#46566c"
    colors = np.array([[224, 232, 240], [0, 122, 119]], dtype=np.uint8)

    for frame in range(frames):
        maps = activity[:, frame]
        page = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(page)
        draw.text((48, 24), f"Token activity by denoising step    /    Latent frame {frame+1:02d} of {frames}",
                  ink, title)
        details = [run, f"Threshold {cfg['tau']}", f"{width} × {height} tokens",
                   f"Mean computed {maps.mean():.1%}", f"Warmup through step {cfg['warmup_steps']}"]
        draw.text((48, 92), "    /    ".join(filter(None, details)), muted, label)
        for i, name in enumerate(("Computed", "Reused")):
            x = page_width - 418 + i * 210
            draw.rectangle((x, 46, x + 30, 76), fill=tuple(map(int, colors[1-i])))
            draw.text((x + 44, 44), name, ink, label)
        for index, mask in enumerate(maps):
            row, col = divmod(index, cols)
            x, y = 48 + col * dx, 154 + row * dy
            draw.text((x, y), f"Step {index+1:02d}", ink, number)
            count = int(mask.sum())
            rate = f"{count / mask.size:.1%}" if 0 < count < mask.size else ("100%" if count else "0%")
            draw.text((x + w, y), rate, muted, small, anchor="ra")
            tile = Image.fromarray(colors[mask]).resize((w, h), Image.Resampling.NEAREST)
            page.paste(tile, (x, y + 34))
        page.save(output / f"frame_{frame+1:02d}.png", compress_level=3)
    print(f"{frames} frames saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="steps.csv files or run folders")
    for path in parser.parse_args().inputs:
        files = sorted(path.rglob("steps.csv")) if path.is_dir() else [path]
        if not files or not path.exists():
            parser.error(f"No steps.csv found at {path}")
        for file in files:
            plot(file)


if __name__ == "__main__":
    main()
