"""Full-node BC: communication-aware Distributed SILVAN simulation.
Original delta=0.05, 25 signs; reuses archived stopping rule.
"""
import math
import numpy as np
from common.sampling import Sampler
from common.message_counter import group_aggregation, tree_setup
from .stopping import sufficient, schedule, bounds

def run_full(g,seed,eps=.05):
    """Archived SILVAN pilot, formal Bags, MCERA bounds, and stop rule."""
    N=g.n-1; H=max(g.depth); D=2*H+1; m0=math.ceil(math.log(20)/eps)
    pilot=Sampler(g,seed+500000); hist=[]
    for _ in range(m0):pilot.bag();hist.append(pilot.last_length)
    w0=np.array(pilot.sq)
    ids=np.ceil(np.log2(np.minimum(np.divide(m0,w0,out=np.full(g.n,np.inf),where=w0>0),m0))).astype(int)
    groups=[np.flatnonzero(ids==j) for j in np.unique(ids)]
    masks=[1<<int(j) for j in ids]
    for v in reversed(g.order[1:]):masks[g.parent[v]]|=masks[v]
    bins=[x.bit_count() for x in masks[1:]]
    initial,check=group_aggregation(bins)
    setup=tree_setup(g)+pilot.M+initial
    cap,*_=sufficient(float(w0.max()/m0),np.array(hist),D,eps,.025)
    plan=schedule(float(w0.max()/m0),m0,eps,.05,cap)
    dcheck=.05/(2*len(plan))
    sim=Sampler(g,seed+1000); sr=np.random.default_rng(seed+100000)
    A=np.zeros((g.n,25));hist=[];q=0
    for i,target in enumerate(plan,1):
        signs=sr.integers(0,2,size=(target-q,25),dtype=np.int8)*2-1
        for signs_j in signs:
            sim.bag(signs=25);q+=1;hist.append(sim.last_length)
            if sim.last_nodes:A[sim.last_nodes,:]+=np.asarray(sim.last_values)[:,None]*signs_j[None,:]
        sq=np.array(sim.sq)
        b=max(bounds(float(sq[ix].max()/q),float(A[ix,:].max(axis=0).mean()/q),len(ix),q,len(groups),dcheck/2)[3] for ix in groups)
        dyn,*_=sufficient(float(sq.max()/q),np.asarray(hist),D,eps,dcheck/2)
        reason='bound' if b<=eps else 'dynamic_cap' if q>=dyn else 'initial_cap' if q>=cap else ''
        if reason:break
    assert reason
    return np.array(sim.sum)/q,setup+sim.M+check*i,q,i,reason

