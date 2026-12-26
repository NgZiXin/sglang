"""One-step residual reuse demand."""
import csv
from pathlib import Path

import numpy as np

TOLS = (.06, .10, .14, .18)
STEPS = 50
TAIL = 2
SIGNALS = ("step","sigma_step","raw","mod","f4","hist_mean","hist_fraction")


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expected_keys():
    return {(tol,t) for tol in TOLS for t in range(3, STEPS-TAIL+1)}


def validate(rows):
    keys = {(float(r["tolerance"]),int(r["step"])) for r in rows}
    if keys != expected_keys() or len(rows) != len(keys):
        raise ValueError("Missing, duplicated or out-of-window measurements")
    for row in rows:
        if not all(np.isfinite(float(row[k])) and float(row[k])>=0 for k in (*SIGNALS,"oracle")):
            raise ValueError("Invalid signal or target")
        if any(float(row[k])>1 for k in ("oracle","hist_fraction")):
            raise ValueError("Invalid fraction")
