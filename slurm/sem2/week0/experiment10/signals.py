"""Evaluate signals on common dense steps using only past measurements."""
import numpy as np

from velocity import VELOCITY


def top(x):
    # Highest quarter. Stable token order resolves exact boundary ties.
    k = max(1, x.size//4)
    mask = np.zeros(x.size, dtype=bool)
    mask[np.argsort(-x, kind="stable")[:k]] = True
    return mask


def corr(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a,b)[0,1])


def report(folder, samples, sigma, thresholds, write):
    if samples.shape[:2] != (len(sigma)-1, 3) or not np.isfinite(samples).all():
        raise ValueError("Incomplete dense signals")
    rows = []
    for t in range(2, len(sigma)-2):
        # samples[0] compares steps 2 and 1. At step 3 it is the latest available.
        cfg, absolute, relative = samples[t-2]
        target = samples[t-1,0]
        ratio = (sigma[t-1]-sigma[t])/(sigma[t-2]-sigma[t-1])
        base = cfg*ratio
        cfg_mask = base > thresholds["cfg_sigma"]
        top_cfg, top_target = top(cfg), top(target)
        for mode in ("cfg_sigma", *VELOCITY):
            score = cfg if mode=="cfg_sigma" else (absolute if mode.startswith("abs") else relative)
            pred = score*ratio if mode.endswith("sigma") else score
            mask = pred > thresholds[mode]
            union = (cfg_mask | mask).sum()
            selected = top(score)
            rows.append(dict(mode=mode, step=t+1, correlation_cfg=corr(score,cfg),
                             overlap_top25_cfg=(selected & top_cfg).sum()/selected.sum(),
                             agreement_cfg=(mask==cfg_mask).mean(),
                             jaccard_cfg=(mask & cfg_mask).sum()/union if union else float("nan"),
                             fraction=mask.mean(), recall_top25_next=(selected & top_target).sum()/selected.sum(),
                             mae_next=np.abs(pred-target).mean() if not mode.startswith("rel") else None))
    write(folder/"signal_steps.csv", rows)
    summary = []
    for mode in ("cfg_sigma", *VELOCITY):
        group = [r for r in rows if r["mode"]==mode]
        item = dict(mode=mode)
        for key in list(group[0])[2:]:
            vals = [r[key] for r in group if r[key] is not None and np.isfinite(r[key])]
            item[key] = float(np.mean(vals)) if vals else None
        summary.append(item)
    write(folder.parent/"signal_summary.csv", summary)
