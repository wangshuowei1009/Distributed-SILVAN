"""Heuristic overlap prediction; not a theoretical confidence guarantee."""
import math
import numpy as np
from scipy.special import erfc

def cdf(z):
    # Prior simulator uses the same cutoff, with erfc(-z)/2.
    return np.where(z>5.8,1.0,np.where(z< -5.8,0.0,0.5*erfc(-z)))

def predictions(S,Q,q,ranked,ks):
    """Return heuristic predicted overlaps, not confidence bounds."""
    S=np.asarray(S,dtype=np.float64); Q=np.asarray(Q,dtype=np.float64)
    mu=(S+.5)/(q+1)
    V=(Q+.5)/(q+1)-mu**2
    positive=S!=0
    nz=len(S)-int(positive.sum())
    results={}
    inv=np.sqrt(q/(2*V))
    mup=mu[positive]; invp=inv[positive]
    if nz:
        mup=np.append(mup,.5/(q+1))
        invp=np.append(invp,math.sqrt(q/(2*(.5/(q+1))*(1-.5/(q+1)))))
    weights=np.ones(len(mup))
    if nz: weights[-1]=nz
    for k in ks:
        lo,hi=0.,1.
        for _ in range(30):
            t=(lo+hi)/2
            total=np.sum(weights*cdf((mup-t)*invp))
            if total>k:lo=t
            else:hi=t
        t=(lo+hi)/2
        idx=ranked[:k]
        results[k]={"p_empirical":float(cdf((mu[idx]-t)*inv[idx]).mean())}
    return results

