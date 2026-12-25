"""Exact normalized BC via batched sparse Brandes, for OFFLINE ground truth only."""
import numpy as np
from scipy.sparse import csr_matrix

def adjmat(n,edges):
    a=np.array(sorted(edges),dtype=np.int32)
    r=np.r_[a[:,0],a[:,1]];c=np.r_[a[:,1],a[:,0]]
    return csr_matrix((np.ones(len(r),dtype=np.float64),(r,c)),shape=(n,n))

def exact_bc(A,batch=64):
    """All-source unweighted Brandes in Python/SciPy, exact up to float rounding.
    Each batch propagates shortest-path counts and dependencies by BFS layer."""
    n=A.shape[0];acc=np.zeros(n)
    maxdist=0
    for a in range(0,n,batch):
        b=min(a+batch,n);ids=np.arange(a,b);row=np.arange(b-a)
        sigma=np.zeros((n,b-a))
        sigma[ids,row]=1.
        frontier=sigma.copy()
        dist=np.full((n,b-a),-1,dtype=np.int16)
        dist[ids,row]=0
        depth=0
        while True:
            f=A@frontier
            f[dist>=0]=0.
            mask=f>0
            if not np.any(mask):break
            depth+=1
            dist[mask]=depth
            sigma[mask]=f[mask]
            frontier=f
        assert (dist>=0).all()
        maxdist=max(maxdist,depth)
        deps=np.zeros_like(sigma)
        for l in range(depth,0,-1):
            z=np.zeros_like(sigma)
            mask=dist==l
            np.divide(1+deps,sigma,out=z,where=mask)
            deps+=np.where(dist==l-1,sigma*(A@z),0.0)
        deps[ids,row]=0
        acc+=deps.sum(axis=1)
    return acc/((n-1)*(n-2)),maxdist

def direct_bc(n,edges):
    # Independent textbook scalar Brandes implementation, used to verify the batching.
    adj=[[] for _ in range(n)]
    for u,v in edges:adj[u].append(v);adj[v].append(u)
    acc=np.zeros(n)
    for s in range(n):
        Q=[s];dist=[-1]*n;dist[s]=0;sigma=[0]*n;sigma[s]=1;pred=[[] for _ in range(n)]
        for u in Q:
            for v in adj[u]:
                if dist[v]<0:dist[v]=dist[u]+1;Q.append(v)
                if dist[v]==dist[u]+1:sigma[v]+=sigma[u];pred[v].append(u)
        dep=np.zeros(n)
        for w in reversed(Q):
            for v in pred[w]:dep[v]+=(1+dep[w])*sigma[v]/sigma[w]
            if w!=s:acc[w]+=dep[w]
    return acc/((n-1)*(n-2))

