"""Compare the original horse findings across prompts without pooling tokens."""
import csv

import numpy as np

from analyze import fit, write


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def mae(actual,predicted):
    return float(100*np.mean(np.abs(actual-predicted)))


def collect(folder,key,seed,sigmas):
    details = read(folder/"steps.csv")
    rows = [r for r in details if r["interval"]=="async"]
    t = np.array([int(r["step"]) for r in rows])
    if not np.array_equal(t,np.arange(3,49)):
        raise ValueError("Expected asynchronous steps 3 through 48")
    def col(k):
        return np.array([float(r[k]) for r in rows])
    y = col("oracle")
    # The same cheap features used in the initial horse follow-up.
    x = np.column_stack((col("hist_fraction"),col("f4_global"),
                         sigmas[t-2]-sigmas[t-1],col("mean_age")))
    case = dict(prompt_id=key,seed=seed)
    scores = dict(case)
    scored = slice(8,None)
    for name in ("hist_fit","f4_fit","combined"):
        p = np.array([float(r[name]) for r in rows[8:]])
        scores[name+"_pp"] = mae(y[scored],p)
        scores[name+"_early_pp"] = mae(y[8:36],p[:28])
        scores[name+"_late_pp"] = mae(y[36:],p[28:])
    for name,idx in (("cheap",[0,2,3]),("cheap_f4",[0,2,3,1])):
        p = np.array([fit(x[:i+1,idx],y[:i]) for i in range(8,len(y))])
        scores[name+"_pp"] = mae(y[scored],p)
    scores["combined_gain_pp"] = scores["hist_fit_pp"]-scores["combined_pp"]
    scores["incremental_f4_gain_pp"] = scores["cheap_pp"]-scores["cheap_f4_pp"]
    scores["early_hist_advantage_pp"] = scores["f4_fit_early_pp"]-scores["hist_fit_early_pp"]
    scores["late_f4_advantage_pp"] = scores["hist_fit_late_pp"]-scores["f4_fit_late_pp"]
    for name in ("hist_recall","f4_recall","hist_removed","f4_removed","oracle_removed",
                 "active_fraction","oracle"):
        scores[name+"_pct"] = 100*float(np.nanmean(col(name)))
    scores["hist_rank_advantage_pp"] = scores["hist_recall_pct"]-scores["f4_recall_pct"]
    fixed = []
    for r in read(folder/"summary.csv"):
        if r["window"]!="common" or r["interval"]=="async":
            continue
        group = [v for v in details if v["interval"]==r["interval"] and int(v["step"])>=12]
        if len(group)!=37 or int(r["fit_steps"])!=29:
            raise ValueError("Expected default fixed intervals with common scoring window")
        fixed.append(dict(**case,interval=int(r["interval"]),
                          hist_pp=float(r["hist_fit_mae_pp"]),f4_pp=float(r["f4_fit_mae_pp"]),
                          combined_pp=float(r["combined_mae_pp"]),
                          saturation_pct=100*float(np.mean([float(v["hist_fraction"])==1 for v in group]))))
    if [r["interval"] for r in fixed]!=[1,2,4,6,8,10]:
        raise ValueError("Unexpected interval set")
    return scores,fixed,(x,y)


def transfer(features):
    # Frozen coefficients. Neither seed of the test prompt enters the training set.
    results = []
    for (key,seed),(x,y) in features.items():
        train = [v for (other,_),v in features.items() if other!=key]
        tx,ty = (np.concatenate(items) for items in zip(*train))
        row = dict(prompt_id=key,seed=seed)
        for name,idx in (("hist",[0]),("f4",[1]),("combined",[0,1]),
                         ("cheap",[0,2,3]),("cheap_f4",[0,2,3,1])):
            pred = [fit(np.vstack((tx[:,idx],test)),ty) for test in x[8:,idx]]
            row[name+"_pp"] = mae(y[8:],np.array(pred))
        row["combined_gain_pp"] = row["hist_pp"]-row["combined_pp"]
        row["incremental_f4_gain_pp"] = row["cheap_pp"]-row["cheap_f4_pp"]
        results.append(row)
    return results


def aggregate(root,runs,windows,features):
    index = {(r["prompt_id"],r["seed"]):r for r in runs}
    keys = sorted({k for k,_ in index})
    if len(keys)!=6 or len(runs)!=12 or set(index)!={(k,s) for k in keys for s in (42,123)}:
        raise ValueError("Incomplete prompt/seed pairs")
    paired = []
    for k in keys:
        a,b = index[k,42],index[k,123]
        row = dict(prompt_id=k)
        for metric in a:
            if metric in ("prompt_id","seed"):
                continue
            row[metric+"_42"] = a[metric]
            row[metric+"_123"] = b[metric]
            row[metric+"_delta"] = b[metric]-a[metric]
        paired.append(row)
    write(root/"paired_seeds.csv",paired)
    frozen = transfer(features)
    write(root/"heldout.csv",frozen)
    findings = []
    for name,table in (("rolling",runs),("heldout",frozen)):
        for metric in table[0]:
            if not metric.endswith(("gain_pp","advantage_pp")):
                continue
            gains = {(r["prompt_id"],r["seed"]):r[metric] for r in table}
            v = np.array(list(gains.values()))
            findings.append(dict(evaluation=name,metric=metric,mean_pp=v.mean(),median_pp=np.median(v),
                horse_42_pp=gains["horse",42],positive_runs=int((v>0).sum()),
                positive_both_seeds=sum(gains[k,42]>0 and gains[k,123]>0 for k in keys),
                mean_seed42_pp=np.mean([gains[k,42] for k in keys]),
                mean_seed123_pp=np.mean([gains[k,123] for k in keys])))
    write(root/"findings.csv",findings)
    totals = []
    for gap in (1,2,4,6,8,10):
        subset = [r for r in windows if r["interval"]==gap]
        totals.append(dict(interval=gap,**{k:np.mean([r[k] for r in subset])
                          for k in ("hist_pp","f4_pp","combined_pp","saturation_pct")},
                          f4_wins=sum(r["f4_pp"]<r["hist_pp"] for r in subset)))
    write(root/"interval_summary.csv",totals)
