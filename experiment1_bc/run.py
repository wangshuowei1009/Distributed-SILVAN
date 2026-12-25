"""Experiment 1: exact BC baselines and Distributed SILVAN all-node BC."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from common.data import metadata, load_graph, load_truth
from common.message_counter import distance_vector_messages, brandes_messages
from .silvan import run_full

def worker(task):
    name, eps, seed = task
    graph, meta = load_graph(name)
    estimate, messages, bags, checks, reason = run_full(graph, seed, eps)
    truth = load_truth(name)
    err = float(np.max(np.abs(estimate-truth)))
    dv = distance_vector_messages(graph.n, graph.m, meta["diameter"])
    b = brandes_messages(graph.n, graph.m)
    return dict(graph=name, epsilon=eps, delta=.05, seed=seed, n=graph.n,
                m=graph.m, diameter=meta["diameter"], dv_messages=dv,
                brandes_messages=b, silvan_messages=messages, bags=bags,
                checks=checks, stop=reason, max_abs_error=err,
                error_ok=err <= eps, saving_vs_dv=1-messages/dv,
                saving_vs_brandes=1-messages/b)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graphs", nargs="+", default=[g for g,r in metadata().items() if r["group"]=="real"])
    p.add_argument("--epsilon", type=float, nargs="+", default=[.005,.05])
    p.add_argument("--seed-start", type=int, default=31)
    p.add_argument("--runs", type=int, default=12)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("results/experiment1_bc"))
    a=p.parse_args()
    if a.runs < 1 or a.workers < 1 or not all(0 < e < .1 for e in a.epsilon):
        p.error("invalid runs/workers/epsilon")
    tasks=[(g,e,s) for g in a.graphs for e in a.epsilon for s in range(a.seed_start,a.seed_start+a.runs)]
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    def collect(it):
        for i,row in enumerate(it,1):
            rows.append(row)
            print(f"{i}/{len(tasks)} {row['graph']} eps={row['epsilon']} seed={row['seed']} M={row['silvan_messages']} maxerr={row['max_abs_error']:.6g}",flush=True)
            pd.DataFrame(rows).to_csv(a.output/"per_run.csv",index=False)
    if a.workers==1:
        collect(map(worker,tasks))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            collect(pool.map(worker,tasks))
    df=pd.DataFrame(rows)
    summary=df.groupby(["graph","epsilon"],as_index=False).agg(
        trials=("seed","size"),dv_messages=("dv_messages","first"),
        brandes_messages=("brandes_messages","first"),mean_silvan_messages=("silvan_messages","mean"),
        max_abs_error=("max_abs_error","max"),passed=("error_ok","sum"),
        mean_saving_vs_dv=("saving_vs_dv","mean"),mean_saving_vs_brandes=("saving_vs_brandes","mean"))
    summary.to_csv(a.output/"summary.csv",index=False)
    print(summary.to_string(index=False))
if __name__=="__main__":main()
