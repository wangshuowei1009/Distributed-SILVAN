"""Controlled synthetic-network experiment; exact Brandes truth using batched sparse matrix BFS."""
import numpy as np, pandas as pd, itertools, argparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
P=Path(__file__).resolve().parents[1]/"generated"
P.mkdir(exist_ok=True)
(P/"data").mkdir(exist_ok=True)
(P/"properties").mkdir(exist_ok=True)
SIZES=(800,2000)
DEGREES=(12,36)
FAMILIES=("Gateway","Rewire05","Rewire20","Uniform","Preferential")
GRAPH_SEEDS=(17,29)
K_LABELS=("Top1","Top5","Top10","Top20","Top30","Top100","Top10%")
def kset(n): return zip(K_LABELS,(1,5,10,20,30,100,(n+9)//10))
def normedge(a,b):return (a,b) if a<b else (b,a)

def gateway(n,m,seed):
    rng=np.random.default_rng(seed)
    groups=np.array_split(np.arange(n),10)
    hubs=[int(g[0]) for g in groups]
    edges={normedge(h,int(v)) for g,h in zip(groups,hubs) for v in g[1:]}
    edges.update(itertools.combinations(hubs,2))
    internal=[]
    # Same community sizes for all networks; unique non-hub local edges.
    need=m-len(edges)
    for i,g in enumerate(groups):
        count=need//10+(i<need%10)
        pool=list(itertools.combinations([int(v) for v in g[1:]],2))
        ix=rng.choice(len(pool),size=count,replace=False)
        internal.extend(pool[j] for j in ix)
    edges.update(internal)
    assert len(edges)==m
    return edges,internal

def rewire(n,m,seed,p):
    # Paired with the same gateway network: replace 2 local edges by 2 cross-group
    # edges, preserving every node's degree and exact size/edge count.
    edges,internal=gateway(n,m,seed)
    rng=np.random.default_rng(seed+12345)
    group={int(v):i for i,g in enumerate(np.array_split(np.arange(n),10)) for v in g}
    pool=internal.copy()
    target=round(p*len(internal)/2)
    actual=0
    while actual<target:
        i,j=rng.choice(len(pool),2,replace=False)
        a,b=pool[i];c,d=pool[j]
        if group[a]==group[c]:continue
        if rng.integers(2):c,d=d,c
        x,y=normedge(a,c),normedge(b,d)
        if x in edges or y in edges:continue
        edges.remove(pool[i]);edges.remove(pool[j]);edges.add(x);edges.add(y)
        for idx in sorted((i,j),reverse=True):
            pool[idx]=pool[-1];pool.pop()
        actual+=1
    return edges,2*actual/len(internal)

def uniform(n,m,seed):
    # Uniform over simple m-edge graphs, conditioned on connectivity.
    rng=np.random.default_rng(seed+333333)
    while True:
        edges=set()
        while len(edges)<m:
            for a,b in rng.integers(n,size=(max(100,m-len(edges)),2)):
                if a!=b:edges.add(normedge(int(a),int(b)))
                if len(edges)==m:break
        adj=adjmat(n,edges)
        if connected_components(adj,directed=False,return_labels=False)==1:return edges

def preferential(n,m,seed):
    # Linear preferential attachment (degree-proportional), exactly m edges.
    rng=np.random.default_rng(seed+777777)
    a=max(3,m//n+1)
    edges=set(itertools.combinations(range(a),2))
    stubs=[u for u in range(a) for _ in range(a-1)]
    base,rem=divmod(m-len(edges),n-a)
    for v in range(a,n):
        qty=base+(v-a<rem)
        assert 1<=qty<=v
        chosen=set()
        while len(chosen)<qty:chosen.add(stubs[int(rng.integers(len(stubs)))])
        for u in sorted(chosen):edges.add((u,v));stubs.append(u);stubs.append(v)
    assert len(edges)==m
    return edges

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

def check():
    n=51; e=uniform(n,140,15)
    b,d=exact_bc(adjmat(n,e),batch=13)
    np.testing.assert_allclose(b,direct_bc(n,e),atol=2e-15,rtol=1e-12)
    e={(0,v) for v in range(1,n)}
    b,d=exact_bc(adjmat(n,e),batch=13)
    np.testing.assert_allclose(b,np.r_[1.,np.zeros(n-1)],atol=2e-15)
    print("Exact BC checked against independent scalar Brandes and analytic star",flush=True)

def one(a):
    n,deg,seed,family=a
    m=n*deg//2
    if family=="Gateway":edges,_=gateway(n,m,seed);p=0.
    elif family.startswith("Rewire"):edges,p=rewire(n,m,seed,int(family[-2:])/100)
    elif family=="Uniform":edges=uniform(n,m,seed);p=np.nan
    else:edges=preferential(n,m,seed);p=np.nan
    name=f"{family}_n{n}_d{deg}_g{seed}"
    A=adjmat(n,edges)
    bc,diam=exact_bc(A)
    degs=np.asarray(A.sum(axis=1)).ravel()
    assert len(edges)==m
    with (P/"data"/f"{name}.graph").open("w") as f:
        f.write(f"{n} {m}\n")
        for u,v in sorted(edges):f.write(f"{u} {v}\n")
    bc.astype("<f8").tofile(P/"data"/f"{name}.truth")
    rank=np.sort(bc)[::-1]
    rows=[]
    for label,k in kset(n):
        gap=rank[k-1]-rank[k]
        rows.append(dict(graph=name,family=family,n=n,edges=m,mean_degree=deg,graph_seed=seed,rewired_local_fraction=p,diameter=diam,max_degree=int(degs.max()),top=label,k=k,bc_k=rank[k-1],bc_k_plus_1=rank[k],gap=gap,relative_gap=gap/rank[k-1] if rank[k-1] else 0.,topk_mean_bc=rank[:k].mean(),max_bc=rank[0],brandes=2*m*(n-1)))
    pd.DataFrame(rows).to_csv(P/"properties"/f"{name}.csv",index=False)
    return name

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    (P/"data").mkdir(exist_ok=True);(P/"properties").mkdir(exist_ok=True)
    check()
    jobs=list(itertools.product(SIZES,DEGREES,GRAPH_SEEDS,FAMILIES))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,f in enumerate(as_completed([ex.submit(one,j) for j in jobs]),1):
            print(i,"/",len(jobs),f.result(),flush=True)
    pd.concat([pd.read_csv(f) for f in sorted((P/"properties").glob("[!F]*.csv"))],ignore_index=True).to_csv(P/"graph_properties.csv",index=False)
if __name__=="__main__":main()
