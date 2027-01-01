"""Plot all latent frames in TeaCache sensitivity archives using NumPy and Pillow.

python plot_sensitivity.py path/to/sensitivity.npz
python plot_sensitivity.py path/to/experiment9 path/to/experiment10

Each plot is saved beside its archive. Keep config.json beside sensitivity.npz
for grid dimensions and labels, or supply --grid FRAMES HEIGHT WIDTH.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Fixed dark-to-yellow ramp shared by all runs, with no per-frame rescaling.
COLORS = np.array(
    [
        list(bytes.fromhex(color))
        for color in (
            "000004 0b0724 210c4a 3b0964 57106e 71196e 8a226a a52c60 bc3754 "
            "d44842 e65c2e f37819 f98e09 fbb61a f5db4c f2ef7d fcffa4"
        ).split()
    ]
)


def heatmap(values):
    stops = np.linspace(0, 1, len(COLORS))
    rgb = np.stack([np.interp(values, stops, c) for c in COLORS.T], axis=-1)
    return Image.fromarray(rgb.round().astype(np.uint8))


@lru_cache(None)
def font(size, bold):
    for name in (
        "arialbd.ttf" if bold else "arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)  # Pillow >= 10.1


def plot(path, grid=None, warmup=None):
    config = path.with_name("config.json")
    cfg = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    grid = grid or cfg.get("latent_patch_grid", [21, 30, 52])
    frames, height, width = grid
    if min(grid) <= 0:
        raise ValueError(f"{path}: invalid grid {grid}")
    if warmup is None:
        warmup = cfg.get("warmup_steps", 10)
    with np.load(path, allow_pickle=False) as data:
        initial = data["s_clamped"].reshape(-1)
        steps = [warmup, *data.get("recalib_steps", [])]
        updates = data.get("recalib_s_clamped", np.empty((0, initial.size)))
        if initial.size != frames * height * width:
            raise ValueError(f"{path}: grid {grid} does not match {initial.size} tokens")
        if updates.shape != (len(steps) - 1, initial.size):
            raise ValueError(f"{path}: recalibration maps and step labels do not match")
        maps = np.vstack((initial, updates)).reshape(len(steps), *grid)
    if not np.isfinite(maps).all():
        raise ValueError(f"{path}: non-finite sensitivity values")

    compare = len(steps) > 1
    cols = len(steps) if compare else min(3, frames)
    rows = frames if compare else (frames + cols - 1) // cols
    w = max(364, 1150 // cols) if compare else max(520, 1150 // cols)
    h = round(w * height / width)
    left, top, gap = (100, 182, 10) if compare else (36, 135, 48)
    canvas = Image.new(
        "RGB", (left + cols * (w + 14) + 22, top + rows * (h + gap) + 20), "white"
    )
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=24, bold=False, anchor="lm"):
        draw.text((x, y), text, font=font(size, bold), fill="#182339", anchor=anchor)

    experiment = next(
        (p.name for p in path.parents if p.name.lower().startswith("experiment")), ""
    )
    title = "Token sensitivity" if compare else f"Warmup sensitivity at step {warmup}"
    details = [
        experiment,
        f"Threshold {cfg['tau']}" if "tau" in cfg else "",
        f"{frames} latent frames",
        f"{height} x {width} tokens",
    ]
    subtitle = "   /   ".join(filter(None, details))
    x = canvas.width - 496
    label(36, 41, title, 38, True)
    label(36, 90, subtitle, 21)
    label(x, 34, "Clamped sensitivity", 22, True)
    canvas.paste(heatmap(np.linspace(0, 1, 441)[None, :]).resize((441, 22)), (x, 56))
    for tick in range(5):
        label(x + tick * 110, 99, f"{tick / 4:g}", 20, anchor="mm")
    for i, step in enumerate(steps):
        if compare:
            heading = f"Step {step}" + (" (warmup)" if i == 0 else "")
            label(left + i * (w + 14) + w // 2, 151, heading, 29, True, "mm")
        for frame in range(frames):
            row, col = (frame, i) if compare else divmod(frame, cols)
            x, y = left + col * (w + 14), top + row * (h + gap)
            tile = heatmap(maps[i, frame]).resize((w, h), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, y))
            if not compare:
                label(x, y + h + 20, f"t{frame:02}", 22, True)
            elif i == 0:
                label(30, y + h // 2, f"t{frame:02}", 24, True)
    output = path.with_name(f"{path.stem}_heatmap.png")
    canvas.save(output)
    print(f"{output} ({frames} frames x {len(steps)} steps)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Archives or run folders")
    parser.add_argument("--grid", type=int, nargs=3, metavar=("FRAMES", "HEIGHT", "WIDTH"))
    parser.add_argument("--warmup", type=int, help="Override the warmup step label")
    args = parser.parse_args()
    for path in args.inputs:
        archives = sorted(path.rglob("sensitivity.npz")) if path.is_dir() else [path]
        if not archives or not path.exists():
            parser.error(f"No sensitivity archive found at {path}")
        for archive in archives:
            plot(archive, args.grid, args.warmup)


if __name__ == "__main__":
    main()
