"""Single-trajectory descriptive signals and rolling predictions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from study import SIGNALS, TOLS, validate, write

START = 8


def rolling(data, i):
    y = data["oracle"][:i]
    out = {"constant":float(y.mean()) if i>=START else None,
           "hist_direct":float(data["hist_fraction"][i])}
    for key in (*SIGNALS,"step+mod","hist_fraction+mod"):
        if i<START:
            out[key] = None
            continue
        x = np.stack([data[k][:i+1] for k in key.split("+")],axis=1)
        z = (x-x[:-1].mean(0))/x[:-1].std(0).clip(min=1e-8)
        a = z[:-1]
        beta = np.linalg.solve(a.T@a+.01*i*np.eye(a.shape[1]),a.T@(y-y.mean()))
        out[key] = float(np.clip(y.mean()+z[-1]@beta,0,1))
    return out


def analyze(root):
    with (root/"horse"/"budgets.csv").open() as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    predictions, summary = [], []
    for tol in TOLS:
        group = sorted((r for r in rows if float(r["tolerance"])==tol), key=lambda r:int(r["step"]))
        data = {k:np.array([float(r[k]) for r in group]) for k in (*SIGNALS,"oracle")}
        y = data["oracle"]
        forecasts = [rolling(data,i) for i in range(len(y))]
        for i,row in enumerate(forecasts):
            predictions.append(dict(tolerance=tol,denoise_step=int(data["step"][i]),oracle=y[i],**row))
        def errors(key):
            return 100*(np.array([r[key] for r in forecasts[START:]])-y[START:])
        for key in forecasts[0]:
            err = errors(key)
            ref = key.split("+")[0] if "+" in key else "constant"
            corr = None
            if key in data and np.ptp(data[key])>0 and np.ptp(y)>0:
                corr = np.corrcoef(data[key],y)[0,1]
            summary.append(dict(tolerance=tol,predictor=key,raw_pearson=corr,
                                mae_pp=np.abs(err).mean(),bias_pp=err.mean(),
                                reference=ref,gain_pp=np.abs(errors(ref)).mean()-np.abs(err).mean()))
    write(root/"predictions.csv",predictions)
    write(root/"summary.csv",summary)
    write(root/"primary.csv",[r for r in summary if r["tolerance"]==.10])
    page = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    (root/"budget.html").write_text(page.replace("__DATA__",json.dumps(predictions,allow_nan=False)),encoding="utf-8")
    return summary


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
