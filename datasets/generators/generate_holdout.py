"""Independent holdout graphs. Six families × two sizes × two graph seeds.
No graph/seed/k is filtered by BC outcomes.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools
import numpy as np,pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .generate_networks import uniform,preferential,adjmat,exact_bc,check,normedge,kset
P=Path(__file__).resolve().parents[1]/"generated"
P.mkdir(exist_ok=True)
(P/"data").mkdir(exist_ok=True)
(P/"properties").mkdir(exist_ok=True)
N=(1000,2400)
SEEDS=(701,719)
F=('ER','PA','SmallWorld','SBM','SpatialShortcut','ModularBroker')
def ensure(n,e,r):
    a=adjmat(n,e);c,labels=connected_components(a,directed=False)
    for j in range(1,c):
        e.add(normedge(int(r.choice(np.flatnonzero(labels==j-1))),int(r.choice(np.flatnonzero(labels==j)))))
    return e
def random_pairs(r,n,num,edges):
    while num:
        a,b=map(int,r.integers(n,size=2));v=normedge(a,b)
        if a!=b and v not in edges:edges.add(v);num-=1
def generate(n,seed,family):
    rng=np.random.default_rng(seed);m=n*8;d=16
    if family=='ER':return uniform(n,m,seed)
    if family=='PA':return preferential(n,m,seed)
    if family=='SmallWorld':
        e={normedge(u,(u+j)%n) for u in range(n) for j in range(1,9)}
        for u in range(n):
            for j in range(1,9):
                if rng.random()<.35:
                    old=normedge(u,(u+j)%n)
                    if old not in e:continue
                    while True:
                        v=int(rng.integers(n));new=normedge(u,v)
                        if u!=v and new not in e:break
                    e.remove(old);e.add(new)
        return ensure(n,e,rng)
    if family=='SpatialShortcut':
        # Local edges from 3D nearest-neighbor graph, plus a 15% random edge budget.
        pts=rng.random((n,3))
        _,ix=cKDTree(pts).query(pts,k=13)
        e={normedge(u,int(v)) for u,row in enumerate(ix) for v in row[1:]}
        if len(e)>m:
            li=sorted(e);e={li[i] for i in rng.choice(len(li),size=m,replace=False)}
        random_pairs(rng,n,m-len(e),e)
        return ensure(n,e,rng)
    # Independent stochastic block model; unequal groups; mix of unstructured
    # cross links and bottlenecked random gateways, no forced all-to-hub stars.
    weights=rng.dirichlet(np.full(8,7.))
    sizes=20+rng.multinomial(n-160,weights)
    perm=rng.permutation(n)
    groups=np.split(perm,np.cumsum(sizes)[:-1])
    e=set()
    cross=int(m*(.12 if family=='SBM' else .035))
    local=m-cross
    targets=np.floor(local*sizes/n).astype(int);targets[:local-targets.sum()]+=1
    for nodes,c in zip(groups,targets):
        assert c<len(nodes)*(len(nodes)-1)//2
        cur=set()
        # random spanning tree ensures every community connected.
        for j in range(1,len(nodes)):cur.add(normedge(int(nodes[j]),int(nodes[rng.integers(j)])))
        while len(cur)<c:
            u,v=map(int,rng.choice(nodes,2,replace=False));cur.add(normedge(u,v))
        e.update(cur)
    if family=='ModularBroker':
        ports=[rng.choice(nodes,size=int(rng.integers(1,4)),replace=False) for nodes in groups]
        # Restrict cross edges to broker on sending side and arbitrary receiving community nodes.
        for i in range(len(groups)):
            u=int(rng.choice(ports[i]));v=int(rng.choice(ports[(i+1)%len(groups)]));e.add(normedge(u,v))
        while len(e)<m:
            i,j=rng.choice(len(groups),2,replace=False);u=int(rng.choice(ports[i]));v=int(rng.choice(groups[j]));e.add(normedge(u,v))
    else:
        while len(e)<m:
            i,j=rng.choice(len(groups),2,replace=False)
            u=int(rng.choice(groups[i]));v=int(rng.choice(groups[j]));e.add(normedge(u,v))
    return ensure(n,e,rng)

def one(job):
    n,seed,family=job;e=generate(n,seed,family);A=adjmat(n,e)
    truth,diam=exact_bc(A);name=f'HO_{family}_n{n}_g{seed}';deg=np.asarray(A.sum(axis=1)).ravel()
    with (P/'data'/f'{name}.graph').open('w') as f:
        f.write(f'{n} {len(e)}\n')
        for u,v in sorted(e):f.write(f'{u} {v}\n')
    truth.astype('<f8').tofile(P/'data'/f'{name}.truth')
    rank=np.sort(truth)[::-1]
    return [dict(graph=name,family=family,graph_seed=seed,n=n,edges=len(e),mean_degree=2*len(e)/n,diameter=diam,max_degree=int(deg.max()),top=lab,k=k,bc_k=rank[k-1],bc_k_plus_1=rank[k],gap=rank[k-1]-rank[k],relative_gap=(rank[k-1]-rank[k])/rank[k-1] if rank[k-1]>0 else 0,topk_mean_bc=rank[:k].mean(),max_bc=rank[0],brandes=2*len(e)*(n-1)) for lab,k in kset(n)]
if __name__=='__main__':
    check();jobs=list(itertools.product(N,SEEDS,F));rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,f in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):
            r=f.result();rows+=r;print(i,'/',len(jobs),r[0]['graph'],flush=True)
    pd.DataFrame(rows).to_csv(P/'holdout_properties.csv',index=False)
