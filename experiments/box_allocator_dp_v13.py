"""Variable-object conservative dynamic-programming allocator for ABC v13."""
from __future__ import annotations
import numpy as np

def allocate_dp(risk,gain,budget,bins=4000):
    risk=np.asarray(risk,float);gain=np.asarray(gain,float)
    if risk.shape!=gain.shape or risk.ndim!=3:raise ValueError("risk/gain must be [image,object,action]")
    n,m,k=risk.shape
    if budget<=0:return np.zeros((n,m),np.int8)
    cap=int(bins);out=np.zeros((n,m),np.int8)
    for i in range(n):
        costs=np.ceil(np.clip(risk[i],0,None)/budget*cap-1e-12).astype(int);costs[:,0]=0
        dp=np.full(cap+1,-np.inf);dp[0]=0.;parents=[]
        for o in range(m):
            ndp=np.full_like(dp,-np.inf);pa=np.full(cap+1,-1,np.int32);pc=np.full(cap+1,-1,np.int32)
            finite=np.flatnonzero(np.isfinite(dp))
            for c in finite:
                for a in range(k):
                    nc=c+costs[o,a]
                    if nc<=cap:
                        val=dp[c]+gain[i,o,a]-1e-12*risk[i,o,a]
                        if val>ndp[nc]:ndp[nc]=val;pa[nc]=a;pc[nc]=c
            dp=ndp;parents.append((pa,pc))
        c=int(np.nanargmax(dp))
        for o in range(m-1,-1,-1):
            pa,pc=parents[o];a=int(pa[c]);out[i,o]=max(a,0);c=max(int(pc[c]),0)
    return out
