"""Question-cluster percentile bootstrap; weighted by contexts, not cluster means."""
from collections import defaultdict
import numpy as np
def cluster_ci(groups,seed=42,draws=2000):
    if draws<2000:raise ValueError("Use at least 2000 bootstrap resamples")
    # groups: question -> (sum of observations, number of observations)
    pairs=np.asarray(list(groups.values()),dtype=float)
    if not len(pairs):return {"n":0,"n_question_clusters":0,"mean":None,"ci95":None}
    total,n=pairs.sum(axis=0)
    ci=None
    if len(pairs)>=2:
        rng=np.random.default_rng(seed)
        samples=[]
        # Chunk allocations to bound memory for thousands of questions.
        step=max(1,min(128,1000000//len(pairs)))
        for start in range(0,draws,step):
            idx=rng.integers(0,len(pairs),size=(min(step,draws-start),len(pairs)))
            sums=pairs[idx].sum(axis=1)
            samples.extend(sums[:,0]/sums[:,1])
        ci=[float(x) for x in np.percentile(samples,[2.5,97.5])]
    return {"n":int(n),"n_question_clusters":len(pairs),"mean":float(total/n),"ci95":ci,
            "draws":draws,"cluster":"target_qid"}
class Accumulator:
    def __init__(self):self.data=defaultdict(lambda:defaultdict(lambda:[0.,0]))
    def add(self,key,qid,value):
        if value is not None:
            x=self.data[key][qid];x[0]+=float(value);x[1]+=1
    def summary(self,seed=42,draws=2000):
        return {key:cluster_ci(groups,seed,draws) for key,groups in self.data.items()}
