"""New graph realizations with 5, 20, or 30 brokers, and larger preferential-attachment controls."""
import numpy as np,pandas as pd, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from .generate_networks import adjmat,exact_bc,preferential,normedge,kset
P=Path(__file__).resolve().parents[1]/"generated"
P.mkdir(exist_ok=True)
(P/"data").mkdir(exist_ok=True)
(P/"properties").mkdir(exist_ok=True)

def unequal_brokers(n,m,h,seed,p):
    rng=np.random.default_rng(seed)
    w=rng.uniform(.85,1.15,h);size=n*w/w.sum();sizes=np.floor(size).astype(int)
    sizes[np.argsort(-(size-sizes))[:n-sizes.sum()]]+=1
    groups=np.split(np.arange(n),np.cumsum(sizes)[:-1]);assert len(groups)==h
    hub=[int(g[0]) for g in groups]
    edges={normedge(b,int(v)) for b,g in zip(hub,groups) for v in g[1:]}
    edges.update(itertools.combinations(hub,2))
    # Per-community edge counts proportional to community size.
    need=m-len(edges);share=need*sizes/n;qty=np.floor(share).astype(int)
    qty[np.argsort(-(share-qty))[:need-qty.sum()]]+=1
    inner=[]
    for g,k in zip(groups,qty):
        pool=list(itertools.combinations([int(v) for v in g[1:]],2))
        assert len(pool)>=k
        inner.extend(pool[j] for j in rng.choice(len(pool),size=k,replace=False))
    edges.update(inner); assert len(edges)==m
    # Degree-preserving between-group swaps, matched to same base graph.
    rng=np.random.default_rng(seed+12345)
    gidx={int(v):i for i,g in enumerate(groups) for v in g};pool=inner.copy()
    target=round(p*len(inner)/2);actual=0
    while actual<target:
        i,j=rng.choice(len(pool),2,replace=False)
        a,b=pool[i];c,d=pool[j]
        if gidx[a]==gidx[c]:continue
        if rng.integers(2):c,d=d,c
        x,y=normedge(a,c),normedge(b,d)
        if x in edges or y in edges:continue
        edges.remove(pool[i]);edges.remove(pool[j]);edges.add(x);edges.add(y)
        for index in sorted((i,j),reverse=True):
            pool[index]=pool[-1];pool.pop()
        actual+=1
    assert len(edges)==m
    return edges,2*actual/len(inner)

def one(task):
    fam,n,deg,h,p,seed=task;m=n*deg//2
    if fam=="UnequalBroker":
        edges,actual=unequal_brokers(n,m,h,seed,p);name=f"Follow_Broker{h}_p{int(p*100):02d}_n{n}_d{deg}_g{seed}"
    else:
        edges=preferential(n,m,seed);actual=np.nan;name=f"Follow_Preferential_n{n}_d{deg}_g{seed}"
    A=adjmat(n,edges);bc,diam=exact_bc(A)
    with (P/"data"/f"{name}.graph").open("w") as f:
        f.write(f"{n} {m}\n")
        for u,v in sorted(edges):f.write(f"{u} {v}\n")
    bc.astype("<f8").tofile(P/"data"/f"{name}.truth")
    rank=np.sort(bc)[::-1];rows=[]
    for label,k in kset(n):
        gap=rank[k-1]-rank[k]
        rows.append(dict(graph=name,family=fam,n=n,edges=m,mean_degree=deg,graph_seed=seed,brokers=h,rewired_local_fraction=actual,diameter=diam,max_degree=int(A.sum(axis=1).max()),top=label,k=k,bc_k=rank[k-1],bc_k_plus_1=rank[k],gap=gap,relative_gap=gap/rank[k-1] if rank[k-1] else 0.,topk_mean_bc=rank[:k].mean(),max_bc=rank[0],brandes=2*m*(n-1)))
    pd.DataFrame(rows).to_csv(P/"properties"/f"{name}.csv",index=False)
    return name
def main():
    tasks=[("UnequalBroker",2000,36,h,p,s) for h,p,s in itertools.product((5,20,30),(.05,.20),(41,53))]
    tasks.extend(("Preferential",5000,d,0,0,s) for d,s in itertools.product((12,36),(41,53)))
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i,f in enumerate(as_completed([ex.submit(one,j) for j in tasks]),1):
            print(i,"/",len(tasks),f.result(),flush=True)
    pd.concat([pd.read_csv(f) for f in sorted((P/"properties").glob("Follow*.csv"))],ignore_index=True).to_csv(P/"followup_properties.csv",index=False)
if __name__=="__main__":main()
