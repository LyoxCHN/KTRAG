"""Question-level and KC-proxy calibration; no claim of observed KC mastery."""
import numpy as np
from .automatic_eval import safe_auc
def question_probability(sc):
    p=np.clip([sc["state"].get(k,.5) for k in sc["target_skills"]],1e-7,1-1e-7)
    # Match training's sigmoid(mean logits), not mean of sigmoids.
    return float(1/(1+np.exp(-np.mean(np.log(p/(1-p))))))
def probability_metrics(y,p,bins=10):
    y=np.asarray(y,dtype=float);p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    if not len(y):return {"n":0,"auc":None,"log_loss":None,"brier":None,"ece":None,"bins":[]}
    idx=np.minimum((p*bins).astype(int),bins-1)
    rows=[]
    for i in range(bins):
        m=idx==i
        rows.append({"lower":i/bins,"upper":(i+1)/bins,"n":int(m.sum()),
                     "mean_probability":float(p[m].mean()) if m.any() else None,
                     "observed_correct":float(y[m].mean()) if m.any() else None})
    return {"n":len(y),"auc":safe_auc(y.tolist(),p.tolist()),
            "log_loss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
            "brier":float(np.mean((y-p)**2)),
            "ece":sum(r["n"]*abs(r["mean_probability"]-r["observed_correct"])
                      for r in rows if r["n"])/len(y),"bins":rows}
