"""NumPy-only replay. Public step and anchor indices start at one."""
import numpy as np


class Archive:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            if int(z["version"]) != 1:
                raise ValueError("Unsupported archive version")
            self.grid = tuple(z["grid"])
            self.n = int(np.prod(self.grid))
            self.sigma = z["sigmas"]
            self.steps = len(self.sigma)
            cur, old = np.tril_indices(self.steps,-1)
            if not (np.array_equal(z["step"],cur+1) and np.array_equal(z["anchor"],old+1)):
                raise ValueError("Incomplete or reordered pairs")
            self.error,self.delta,self.norm = z["cfg_mae"],z["f4_delta"],z["f4_norm"]
        if (self.error.shape!=(len(cur),self.n) or self.delta.shape!=self.error.shape
                or self.norm.shape!=(self.steps,self.n) or not (np.diff(self.sigma)<0).all()):
            raise ValueError("Bad archive dimensions or scheduler")
        self.tokens = np.arange(self.n)

    @staticmethod
    def index(t,a):
        return (t-1)*(t-2)//2+a-1

    def pair(self,t,a):
        if not np.all((1<=a)&(a<t)&(t<=self.steps)):
            raise ValueError("Expected 1 <= anchor < step <= total steps")
        idx = self.index(t,a)
        if np.ndim(idx)==0:
            return self.error[idx], self.delta[idx], self.norm[a-1]
        return (self.error[idx,self.tokens],self.delta[idx,self.tokens],
                self.norm[a-1,self.tokens])

    def fixed(self,interval,previous_gap=1):
        # Last two observations are at p and a. Never update from intermediate steps.
        for t in range(1+interval+previous_gap,self.steps-1):
            a = t-interval
            p = a-previous_gap
            past = self.error[self.index(a,p)]
            rate = past/(self.sigma[p-1]-self.sigma[a-1])
            hist = rate*(self.sigma[a-1]-self.sigma[t-1])
            yield t,a,hist,self.pair(t,a)

    def asynchronous(self,threshold):
        # All tokens refreshed at steps one and two. Only selected tokens
        # reveal their errors to the scheduler. The last two steps are dense.
        last = np.full(self.n,2,dtype=np.int64)
        rate = self.error[self.index(2,1)]/(self.sigma[0]-self.sigma[1])
        for t in range(3,self.steps-1):
            elapsed = self.sigma[last-1]-self.sigma[t-1]
            hist = rate*elapsed
            active = hist>threshold
            ids = np.flatnonzero(active)
            if ids.size==1:
                active[(ids[0]+1)%self.n] = True
            pair = self.pair(t,last)
            yield t,last.copy(),hist,pair,active
            rate[active] = pair[0][active]/elapsed[active]
            last[active] = t


def selection(score,error,needed):
    # Expected statistics for uniform random selection among ties at the cutoff.
    k = int(needed.sum())
    if not k:
        return np.nan,np.nan
    cutoff = np.partition(score,-k)[-k]
    above,equal = score>cutoff,score==cutoff
    share = (k-above.sum())/equal.sum()
    hits = (needed & above).sum()+share*(needed & equal).sum()
    removed = error[above].sum(dtype=float)+share*error[equal].sum(dtype=float)
    return hits/k,removed/error.sum(dtype=float)


def evaluate(t,anchor,hist,pair,tol,active=None):
    error,delta,norm = pair
    needed = error>tol
    f4 = delta/np.maximum(norm,1e-8)
    row = dict(step=t,mean_age=float(np.mean(t-anchor)),oracle=float(needed.mean()),
               hist_fraction=float((hist>tol).mean()),
               f4_global=float(delta.mean()/max(norm.mean(),1e-8)),
               active_fraction=None if active is None else float(active.mean()),
               actual_miss_fraction=None if active is None else float((needed & ~active).mean()))
    for name,score in (("hist",hist),("f4",f4),("oracle",error)):
        recall,removed = selection(score,error,needed)
        row[name+"_recall"],row[name+"_removed"] = recall,removed
        row[name+"_remaining_mae"] = error.mean()*(1-removed if needed.any() else 1.)
    return row
