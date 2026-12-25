"""Independent controlled articulation-module replication.
Gateways are ordinary randomly selected vertices, not universal hubs.
k is set to the number of communities (5 or 10) before exact BC is computed.
3 topologies × 2 sizes × 2 community counts × 2 graph seeds = 24 graphs.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools
import numpy as np,pandas as pd
from .generate_networks import adjmat,exact_bc,normedge,kset
P=Path(__file__).resolve().parents[1]/"generated"
P.mkdir(exist_ok=True)
(P/"data").mkdir(exist_ok=True)
(P/"properties").mkdir(exist_ok=True)
def one(job):
    n,h,seed,kind=job; rng=np.random.default_rng(seed+5000); sizes=np.full(h,n//h);sizes[:n%h]+=1
    groups=np.split(rng.permutation(n),np.cumsum(sizes)[:-1]); ports=[int(rng.choice(g)) for g in groups]
    e=set()
    for g in groups:
        # Random spanning tree then uniformly added edges; avg degree near 16.
        perm=rng.permutation(g);local=set()
        for j in range(1,len(perm)):local.add(normedge(int(perm[j]),int(perm[rng.integers(j)])))
        while len(local)<8*len(g):
            u,v=map(int,rng.choice(g,2,replace=False));local.add(normedge(u,v))
        e.update(local)
    perm=rng.permutation(ports)
    if kind=='Path':
        for i in range(h-1):e.add(normedge(int(perm[i]),int(perm[i+1])))
    elif kind=='Ring':
        for i in range(h):e.add(normedge(int(perm[i]),int(perm[(i+1)%h])))
    else:
        for j in range(1,h):e.add(normedge(int(perm[j]),int(perm[rng.integers(j)])))
    A=adjmat(n,e);truth,diam=exact_bc(A);name=f'CT_{kind}_n{n}_h{h}_g{seed}'
    with (P/'data'/f'{name}.graph').open('w') as f:
        f.write(f'{n} {len(e)}\n')
        for u,v in sorted(e):f.write(f'{u} {v}\n')
    truth.astype('<f8').tofile(P/'data'/f'{name}.truth')
    rank=np.sort(truth)[::-1]; dr=np.asarray(A.sum(axis=1)).ravel()
    return [dict(graph=name,family=kind,graph_seed=seed,n=n,edges=len(e),mean_degree=2*len(e)/n,diameter=diam,max_degree=int(dr.max()),top=lab,k=k,preset_k=h,bc_k=rank[k-1],bc_k_plus_1=rank[k],gap=rank[k-1]-rank[k],relative_gap=(rank[k-1]-rank[k])/rank[k-1] if rank[k-1]>0 else 0,topk_mean_bc=rank[:k].mean(),max_bc=rank[0],brandes=2*len(e)*(n-1)) for lab,k in kset(n)]
if __name__=='__main__':
    jobs=list(itertools.product((1200,2400),(5,10),(811,829),('Path','Ring','Tree')));rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,f in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):
            r=f.result();rows+=r;print(i,'/',len(jobs),r[0]['graph'],flush=True)
    pd.DataFrame(rows).to_csv(P/'connector_properties.csv',index=False)
