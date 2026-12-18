"""Figure 6 metric on Wan [B,C,F,H,W] flow predictions (NumPy only)."""

import numpy as np


def token_l1(x, patch=(1, 2, 2)):
    """Sum absolute values over channels and each DiT patch, preserving B,F,H,W."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 5:
        raise ValueError(f"Expected Wan [B,C,F,H,W], got {x.shape}")
    b, c, f, h, w = x.shape
    pt, ph, pw = patch
    if f % pt or h % ph or w % pw:
        raise ValueError(f"Latent shape {x.shape} is not divisible by patch {patch}")
    return np.abs(x).reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw).sum(
        axis=(1, 3, 5, 7), dtype=np.float32
    )


def relative_change(current, previous, eps=1e-8, metric="relative-l1"):
    """Eq. 7: ||v_i-v_(i-1)||_1 / max(||v_i||_1, eps), per token."""
    current = np.asarray(current, dtype=np.float32)
    if previous is None:
        return np.full(token_l1(current).shape, np.nan, dtype=np.float32)
    if current.shape != previous.shape:
        raise ValueError("Consecutive velocity shapes differ")
    difference = token_l1(current - previous)
    if metric == "l1":
        return difference
    if metric != "relative-l1":
        raise ValueError(f"Unknown metric: {metric}")
    return difference / np.maximum(token_l1(current), eps)
