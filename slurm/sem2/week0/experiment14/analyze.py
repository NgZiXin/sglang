"""Summarize one dense Experiment 14 archive using NumPy only."""
import csv
from pathlib import Path
import sys

import numpy as np


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(y, score, k, threshold):
    # Stable order for ties. Hold the number selected equal to A at each step.
    ids = np.argsort(-score, kind="stable")[:k]
    keep = np.ones(len(y),bool)
    keep[ids] = False
    return dict(mae=np.abs(score-y).mean(dtype=float), bias=(score-y).mean(dtype=float),
                active_pct=100*(score>threshold).mean(), matched_pct=100*k/len(y),
                remaining=y[keep].sum(dtype=float)/len(y),
                missed_pct=100*((y>.1)&keep).mean())


def analyze(path):
    with np.load(path,allow_pickle=False) as z:
        if int(z["version"])!=14:
            raise ValueError("Expected Experiment 14")
        t,g = z["step"],z["gap"]
        threshold = float(z["threshold"])
        data = {m:z[m] for m in ("truth","A","head_only","B","C")}
        shape = (len(t),int(np.prod(z["grid"])))
        if any(v.shape!=shape or not np.isfinite(v).all() or v.min()<0 for v in data.values()):
            raise ValueError("Invalid score arrays")
    expected = {(i,d) for i in range(3,49) for d in (0,1,2,4,6,8) if i-d>=2}
    if len(t)!=len(expected) or set(zip(t,g))!=expected:
        raise ValueError("Incomplete step/gap coverage")
    truth = data.pop("truth")
    rows = []
    for i,(step,gap) in enumerate(zip(t,g)):
        k = int((data["A"][i]>threshold).sum())
        if k==1:
            k=2
        for mode,scores in data.items():
            rows.append(dict(step=step,gap=gap,mode=mode,
                             **metrics(truth[i],scores[i],k,threshold)))
    summary = []
    for gap in sorted(set(g)):
        windows = [("common",10,48)]
        if gap<=1:
            windows += [("all",3,48),("early",3,9),("middle",10,38),("late",39,48)]
        for phase,lo,hi in windows:
            for mode in data:
                group = [r for r in rows if r["gap"]==gap and r["mode"]==mode and lo<=r["step"]<=hi]
                means = {key:float(np.mean([r[key] for r in group])) for key in list(rows[0])[3:]}
                if mode=="A":
                    base=means
                summary.append(dict(gap=gap,phase=phase,mode=mode,steps=len(group),**means,
                                    mae_gain=base["mae"]-means["mae"],
                                    remaining_gain=base["remaining"]-means["remaining"]))
                if gap==0 and phase=="all":
                    print(mode,means)
    write(path.parent/"steps.csv",rows)
    write(path.parent/"summary.csv",summary)
    return summary


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
