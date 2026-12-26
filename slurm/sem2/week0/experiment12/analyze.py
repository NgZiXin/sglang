"""Compare historical CFG and current F4 from a single saved trajectory."""
import argparse
import csv
from pathlib import Path

import numpy as np

from replay import Archive, evaluate


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def avg(xs):
    x = np.asarray(xs,dtype=float)
    return x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan


def fit(x,y):
    # Expanding linear fit. Only prior rows supply measured targets.
    train = x[:-1]
    z = (x-train.mean(0))/train.std(0).clip(min=1e-8)
    a = z[:-1]
    beta = np.linalg.solve(a.T@a+.01*len(a)*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return float(np.clip(y.mean()+z[-1]@beta,0,1))


def summarize(rows,common_start):
    y = np.array([r["oracle"] for r in rows])
    features = np.array([[r["hist_fraction"],r["f4_global"]] for r in rows])
    for i,r in enumerate(rows):
        for name,cols in (("hist_fit",[0]),("f4_fit",[1]),("combined",[0,1])):
            r[name] = fit(features[:i+1,cols],y[:i]) if i>=8 else None
    result = []
    for window in ("all","common"):
        group = [r for r in rows if window=="all" or r["step"]>=common_start]
        if not group:
            continue
        scored = [r for r in group if r["combined"] is not None and (window=="all" or r["step"]>=common_start+8)]
        stats = dict(window=window,steps=len(group),fit_steps=len(scored),
                     demand_pct=100*avg([r["oracle"] for r in group]),
                     hist_direct_all_mae_pp=100*avg([abs(r["hist_fraction"]-r["oracle"]) for r in group]))
        for name in ("hist_fraction","hist_fit","f4_fit","combined"):
            diff = [100*(r[name]-r["oracle"]) for r in scored]
            stats[name+"_mae_pp"] = avg(np.abs(diff))
            stats[name+"_under_pp"] = avg(np.maximum(-np.array(diff),0))
        stats["f4_gain_pp"] = stats["hist_fit_mae_pp"]-stats["combined_mae_pp"]
        for name in ("hist","f4","oracle"):
            for metric in ("recall","removed","remaining_mae"):
                key = name+"_"+metric
                stats[key] = avg([r[key] for r in group])
        stats["rank_steps"] = sum(r["oracle"]>0 for r in group)
        result.append(stats)
    return result


def analyze(path,intervals=(1,2,4,6,8,10),threshold=.158489,tol=.1,previous_gap=1,out=None):
    db = Archive(path)
    intervals = sorted(set(intervals))
    if (not intervals or min(intervals)<1 or previous_gap<1 or max(intervals)+previous_gap>db.steps-3
            or not np.isfinite([threshold,tol]).all() or min(threshold,tol)<0):
        raise ValueError("Invalid intervals, previous gap, threshold or tolerance")
    out = Path(out) if out else Path(path).parent/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    common = 1+max(intervals)+previous_gap
    details,summary,ages = [],[],[]
    def collect(label,rows):
        meta = dict(interval=label,previous_gap=previous_gap if label!="async" else None,
                    threshold=threshold if label=="async" else None,tolerance=tol)
        for s in summarize(rows,common):
            summary.append(dict(**meta,**s))
        details.extend(dict(**meta,**r) for r in rows)

    for gap in intervals:
        rows = [evaluate(t,a,h,p,tol) for t,a,h,p in db.fixed(gap,previous_gap)]
        collect(gap,rows)

    async_rows = []
    for t,last,h,p,active in db.asynchronous(threshold):
        async_rows.append(evaluate(t,last,h,p,tol,active))
        age = t-last
        for d in np.unique(age):
            ix = age==d
            observed = p[0][ix]
            predicted = h[ix]
            ages.append(dict(step=t,age=d,tokens=int(ix.sum()),active=int(active[ix].sum()),
                             needed=int((observed>tol).sum()),missed=int(((observed>tol)&~active[ix]).sum()),
                             hist_mae=float(np.abs(predicted-observed).mean()),
                             mean_error=float(observed.mean()),mean_prediction=float(predicted.mean())))
    collect("async",async_rows)
    write(out/"summary.csv",summary)
    write(out/"steps.csv",details)
    write(out/"async_ages.csv",ages)
    print("Results in",out)
    for r in summary:
        if r["window"]=="all":
            print("interval {interval!s:>5}   scored steps {fit_steps:2}   "
                  "budget MAE (pp)   history {hist_fit_mae_pp:.2f}   F4 {f4_fit_mae_pp:.2f}   "
                  "combined {combined_mae_pp:.2f}".format(**r))
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--intervals",type=int,nargs="+",default=[1,2,4,6,8,10])
    p.add_argument("--previous-gap",type=int,default=1)
    p.add_argument("--threshold",type=float,default=.158489)
    p.add_argument("--tolerance",type=float,default=.1)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    analyze(args.archive,args.intervals,args.threshold,args.tolerance,args.previous_gap,args.out)
