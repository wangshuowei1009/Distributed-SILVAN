"""Experiment 2: real networks and optional synthetic-network validation."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(key,"1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from common.data import metadata, load_graph, load_truth
from common.message_counter import distance_vector_messages
from .topk import run_topk, evaluate_topk

def worker(job):
    name, seed, ks, threshold, target_hit = job
    g, m=load_graph(name)
    targets={}
    for x in ks:
        k = (g.n+9)//10 if x=="10%" else m["preset_k"] if x=="preset" else int(x)
        if not k or not 1<=k<g.n:
            raise ValueError(f"invalid k: {x} for {name}")
        targets[f"Top{k}" if x=="preset" else f"Top{x}"]=k
    stops,last=run_topk(g,seed,targets,threshold)
    truth=load_truth(name)
    dv=distance_vector_messages(g.n,g.m,m["diameter"])
    rows=[]
    for label,k in targets.items():
        s,l=stops.get(label),last.get(label)
        hit=evaluate_topk(truth,s["candidates"],k) if s else None
        last_hit=evaluate_topk(truth,l["candidates"],k) if l else None
        diagnostic=s or l
        rows.append(dict(graph=name,group=m["group"],family=m["family"],
                         seed=seed,top=label,k=k,threshold=threshold,target_hit=target_hit,
                         dv_messages=dv,brandes_messages=g.brandes,dv_hit=1.,brandes_hit=1.,
                         trigger=s is not None,success=s is not None and hit>=target_hit and s["messages"]<g.brandes,
                         messages=s["messages"] if s else None,hit=hit,
                         bags=s["bags"] if s else None,prediction=s["prediction"] if s else None,
                         last_messages=l["messages"] if l else None,last_hit=last_hit,
                         last_bags=l["bags"] if l else None,
                         diagnostic_messages=diagnostic["messages"] if diagnostic else None,
                         diagnostic_hit=hit if s else last_hit,
                         saving_vs_dv=(1-s["messages"]/dv) if s else None,
                         saving_vs_brandes=(1-s["messages"]/g.brandes) if s else None))
    return rows

def summarize(df):
    return df.groupby(["group","graph","top","k","threshold","target_hit"],as_index=False).agg(
        trials=("seed","size"),triggered=("trigger","sum"),successes=("success","sum"),
        dv_messages=("dv_messages","first"),brandes_messages=("brandes_messages","first"),
        mean_messages_when_triggered=("messages","mean"),mean_hit_when_triggered=("hit","mean"),
        min_hit_when_triggered=("hit","min"),mean_save_vs_dv_when_triggered=("saving_vs_dv","mean"),
        mean_save_vs_brandes_when_triggered=("saving_vs_brandes","mean"),
        mean_diagnostic_messages=("diagnostic_messages","mean"),mean_diagnostic_hit=("diagnostic_hit","mean"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=("real","discovery","holdout","connector","synthetic"),default="real")
    p.add_argument("--graphs",nargs="+",help="override group")
    p.add_argument("--k",nargs="+",help="e.g. 1 10 20 30 100 10%%; preset for connector")
    p.add_argument("--threshold",type=float,default=.92)
    p.add_argument("--target-hit",type=float,default=.90,help="offline evaluation target; not stopping parameter")
    p.add_argument("--seed-start",type=int,help="defaults to experiment's original seeds")
    p.add_argument("--runs",type=int,help="defaults to 12 real or 8 synthetic")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--out",type=Path,default=Path("results/experiment2_topk"))
    a=p.parse_args()
    if not 0<a.threshold<=1 or not 0<a.target_hit<=1 or a.workers<1 or (a.runs is not None and a.runs<1):
        p.error("invalid threshold, target hit, runs or workers")
    meta=metadata()
    names=a.graphs or [g for g,r in meta.items() if r["group"]==a.group or (a.group=="synthetic" and r["group"]!="real")]
    assert names
    jobs=[]
    for g in names:
        group=meta[g]["group"]
        start=a.seed_start if a.seed_start is not None else {"real":151,"discovery":211 if g.startswith("Follow") else 201,"holdout":301,"connector":401}[group]
        runs=a.runs if a.runs is not None else (12 if group=="real" else 8)
        ks=a.k or (["1","10","20","30","100","10%"] if group=="real" else ["1","5","10","20","30","100","10%"])
        jobs.extend((g,s,ks,a.threshold,a.target_hit) for s in range(start,start+runs))
    a.out.mkdir(parents=True,exist_ok=True); rows=[]
    def collect(it):
        for i,items in enumerate(it,1):
            rows.extend(items)
            print(f'{i}/{len(jobs)} {items[0]["graph"]} seed={items[0]["seed"]}',flush=True)
            pd.DataFrame(rows).to_csv(a.out/"per_run.csv",index=False)
    if a.workers==1: collect(map(worker,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            collect(pool.map(worker,jobs))
    summary=summarize(pd.DataFrame(rows))
    summary.to_csv(a.out/"summary.csv",index=False)
    print(summary.to_string(index=False))
if __name__=="__main__":main()
