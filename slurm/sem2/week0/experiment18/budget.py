"""Continuous mapping from global relative F4 drift to token fraction."""
import math


def refresh_fraction(score, alpha):
    if not (math.isfinite(score) and score >= 0 and math.isfinite(alpha) and alpha > 0):
        raise ValueError("Expected nonnegative F4 drift and positive multiplier")
    return min(1., alpha*score)
