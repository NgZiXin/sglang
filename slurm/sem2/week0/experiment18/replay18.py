"""Replay on Experiment 12. Its CFG target uses the full-stack residual."""
import csv
from pathlib import Path
import numpy as np
from budget import refresh_fraction


def simulate(path, alpha):
    with np.load(path, allow_pickle=False) as z:
        e,d,norm,s = (z[k] for k in ("cfg_mae","f4_delta","f4_norm","sigmas"))
        t,a = np.tril_indices(50,-1)
        assert np.array_equal(z['step'],t+1) and np.array_equal(z['anchor'],a+1)
        assert e.shape==d.shape==(1225,32760) and norm.shape==(50,32760)
        assert (np.diff(s)<0).all()
    ids = np.arange(e.shape[1])
    rows = [dict(step=t) for t in range(1,51)]
    for warm in (2,4):
        for oracle in (False,True):
            key = ("oracle" if oracle else "f4")+f"_w{warm}"
            last = np.ones(len(ids),dtype=int)
            rate = np.zeros(len(ids),dtype=np.float32)
            for t,row in enumerate(rows,1):
                forced = t<=warm or t>=49
                if t==1:
                    row[key] = 100.
                    continue
                ix = (t-1)*(t-2)//2+last-1
                dist = s[last-1]-s[t-1]
                truth = e[ix,ids]
                if forced:
                    active = np.ones(len(ids),dtype=bool)
                elif oracle:
                    active = truth>.1
                else:
                    score = d[ix,ids].mean(dtype=float)/max(norm[last-1,ids].mean(dtype=float),1e-8)
                    count = round(len(ids)*refresh_fraction(score,alpha))
                    active = np.zeros(len(ids),bool)
                    if count:
                        active[np.argpartition(rate*dist,-count)[-count:]]=True
                row[key] = 100*active.mean()
                rate[active] = truth[active]/dist[active]
                last[active] = t
    return rows


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--alpha",type=float,default=3.)
    args=p.parse_args()
    rows=simulate(args.archive,args.alpha)
    with args.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in list(rows[0])[1:]:
        v=np.array([r[key] for r in rows])
        print(key,"all",v.mean(),"5-48",v[4:48].mean(),"39-48",v[38:48].mean())
