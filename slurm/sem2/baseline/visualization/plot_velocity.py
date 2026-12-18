#!/usr/bin/env python3
"""Render arbitrary-lag heatmaps from full velocity captures (numpy + Pillow).

Optional --video adds matching decoded video frames (requires imageio[ffmpeg]).
Every plot uses one shared scale. Raw, unclipped values stay in the NPZ.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from velocity_metrics import relative_change


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


# Blue -> cyan -> green -> yellow, comparable to Figure 6.
ANCHORS = np.array([[13, 8, 135], [38, 88, 180], [29, 145, 170],
                    [75, 190, 115], [170, 220, 50], [253, 231, 37]])


def colors(values, vmax):
    scaled = np.clip(np.nan_to_num(values, nan=0.0) / vmax, 0, 1)
    points = np.linspace(0, 1, len(ANCHORS))
    return np.stack([np.interp(scaled, points, ANCHORS[:, c]) for c in range(3)], -1).astype("uint8")


def heat(values, size, vmax):
    if np.isnan(values).all():
        tile = Image.new("RGB", size, "#dedede")
        ImageDraw.Draw(tile).text((12, size[1] // 2 - 10), "N/A: no lagged velocity", fill="#555555", font=font(15))
        return tile
    return Image.fromarray(colors(values, vmax)).resize(size, Image.Resampling.NEAREST)


def board(items, labels, title, destination, vmax, columns=5, frames=None, metric_label="L1 relative change"):
    tw = 300
    th = max(60, round(tw * items[0].shape[-2] / items[0].shape[-1]))
    caption = 30
    cellh = th + caption + (th + 8 if frames is not None else 0)
    gap, margin, header, footer = 14, 24, 78, 74
    rows = math.ceil(len(items) / columns)
    width = 2 * margin + columns * tw + (columns - 1) * gap
    canvas = Image.new("RGB", (width, header + rows * (cellh + gap) + footer), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 14), title, fill="#18202b", font=font(24))
    draw.text((margin, 47), f"Post-CFG velocity | per-token {metric_label} | shared color scale", fill="#555555", font=font(16))
    for j, (values, label) in enumerate(zip(items, labels)):
        x = margin + (j % columns) * (tw + gap)
        y = header + (j // columns) * (cellh + gap)
        draw.text((x, y), label, fill="#18202b", font=font(16))
        canvas.paste(heat(values, (tw, th), vmax), (x, y + caption))
        if frames is not None:
            canvas.paste(frames[j].resize((tw, th), Image.Resampling.LANCZOS), (x, y + caption + th + 8))
    y = canvas.height - footer + 12
    ramp = np.linspace(0, vmax, 450)[None, :].repeat(16, axis=0)
    canvas.paste(Image.fromarray(colors(ramp, vmax)), (margin, y))
    draw.text((margin, y + 22), f"0                         {metric_label}                         {vmax:.4g}", fill="#333333", font=font(14))
    draw.text((margin + 490, y + 2), "Values above the scale limit are clipped for display only.", fill="#555555", font=font(14))
    canvas.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Full velocities.npz from capture_velocity.py")
    parser.add_argument("--lag", type=int, default=1, help="Compare v_i to v_(i-lag); default 1")
    parser.add_argument("--metric", choices=("l1", "relative-l1"), default="relative-l1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", help="Zero-based latent frames; default: all")
    parser.add_argument("--video", type=Path, help="Optional final MP4 for Figure 6 comparison rows")
    parser.add_argument("--vmax", type=float, help="Fixed display maximum, e.g. 0.05")
    parser.add_argument("--percentile", type=float, default=99, help="Shared scale percentile; default 99")
    parser.add_argument("--expected-steps", type=int, help="Optional check; default reads capture metadata")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        if "metadata" not in data:
            parser.error("Missing full-capture metadata; use capture_velocity.py to rerun generation")
        metadata = json.loads(str(data["metadata"].item()))
        if metadata.get("format_version") != 1 or not metadata.get("complete"):
            parser.error("Unsupported or incomplete full velocity capture")
        steps = int(metadata["steps"])
        if args.expected_steps is not None and steps != args.expected_steps:
            parser.error(f"Expected {args.expected_steps} steps; capture has {steps}")
        if not 1 <= args.lag < steps:
            parser.error(f"--lag must be in 1..{steps-1}")
        sigmas = data["sigmas"]
        timesteps = data["timesteps"]
        shape = tuple(metadata["velocity_shape"])
        calculated = []
        for i in range(steps):
            current = data[f"velocity_{i:04d}"]
            previous = data[f"velocity_{i-args.lag:04d}"] if i >= args.lag else None
            if current.shape != shape or not np.isfinite(current).all():
                parser.error(f"Invalid velocity at step {i+1}")
            calculated.append(relative_change(current, previous, metric=args.metric))
        maps = np.stack(calculated)
    if maps.ndim != 5 or maps.shape[1] != 1:
        parser.error(f"Expected [steps,1,F,H,W] metrics, got {maps.shape}")
    if not np.isfinite(maps[args.lag:]).all():
        parser.error("Metric produced non-finite values")
    if not 0 < args.percentile <= 100:
        parser.error("--percentile must be in (0,100]")
    frames = list(range(maps.shape[2])) if args.frames is None else args.frames
    if not frames or len(set(frames)) != len(frames) or any(f < 0 or f >= maps.shape[2] for f in frames):
        parser.error(f"--frames must contain unique indices in 0..{maps.shape[2]-1}")
    maps = maps[:, 0]
    finite = maps[args.lag:]
    vmax = args.vmax if args.vmax is not None else float(np.percentile(finite, args.percentile))
    if not np.isfinite(vmax) or vmax < 0 or (args.vmax is not None and vmax == 0):
        parser.error("--vmax must be positive and finite")
    vmax = max(vmax, 1e-8)
    output = args.output_dir or args.data.parent / f"plots_{args.metric}_lag{args.lag}"
    output.mkdir(parents=True, exist_ok=True)
    metric_label = "L1 difference" if args.metric == "l1" else "L1 relative change"
    references = None
    if args.video:
        try:
            import imageio.v2 as iio
        except ImportError:
            parser.error("--video requires imageio[ffmpeg]: python -m pip install 'imageio[ffmpeg]'")
        reader = iio.get_reader(str(args.video))
        try:
            references = [Image.fromarray(reader.get_data(f * 4)) for f in frames]
        finally:
            reader.close()
    for f in frames:
        labels = [f"Step {i+1:02d} | sigma={sigmas[i]:.3f}" for i in range(len(maps))]
        board(list(maps[:, f]), labels, f"All {len(maps)} steps | lag {args.lag} | latent frame {f}",
              output / f"frame_{f:02d}_all_steps.png", vmax, metric_label=metric_label)
    for i in range(len(maps)):
        board([maps[i, f] for f in frames], [f"Latent {f} | video frame {f*4}" for f in frames],
              f"Step {i+1:02d}/{len(maps)} | lag {args.lag} | sigma={sigmas[i]:.4f}",
              output / f"step_{i+1:02d}_all_frames.png", vmax, frames=references, metric_label=metric_label)
    average = maps[args.lag:].mean(axis=0)
    board([average[f] for f in frames], [f"Latent {f} | video frame {f*4}" for f in frames],
          f"Mean change | lag {args.lag} | steps {args.lag+1}-{len(maps)} ({len(maps)-args.lag} comparisons)",
          output / "mean_all_steps.png", vmax, frames=references, metric_label=metric_label)
    np.savez_compressed(output / "velocity_change.npz", values=maps, sigmas=sigmas, timesteps=timesteps,
                        lag=np.asarray(args.lag), metric=np.asarray(args.metric))
    with (output / "step_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step_1based", "sigma", "timestep", "mean", "median", "p95", "max"])
        for i, values in enumerate(maps):
            stats = ["N/A"] * 4 if i < args.lag else [float(values.mean()), float(np.median(values)),
                        float(np.percentile(values, 95)), float(values.max())]
            writer.writerow([i+1, float(sigmas[i]), float(timesteps[i]), *stats])
    metadata.update({"display_vmax": vmax, "display_percentile": args.percentile,
                     "selected_latent_frames": frames, "video": str(args.video) if args.video else None,
                     "mean_steps_1based": [args.lag+1, len(maps)], "lag": args.lag,
                     "metric": args.metric,
                     "formula": "sum(abs(v_i-v_(i-lag)))" + ("/max(sum(abs(v_i)),1e-8)" if args.metric == "relative-l1" else "")})
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(frames)} frame grids, {len(maps)} step grids, mean map and statistics to {output}")


if __name__ == "__main__":
    main()
