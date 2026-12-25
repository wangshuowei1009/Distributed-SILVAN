"""Final proposed empirical-variance Top-k policy. No access to exact BC here."""
import numpy as np
from common.sampling import Sampler
from common.message_counter import tree_setup, topk_check
from .prediction import predictions

SCHEDULE = (100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000,
            4000, 5000, 6000, 7500, 9000, 10000, 12500, 15000, 20000, 25000, 30000)

def run_topk(graph, seed, targets, threshold=.92):
    """Shared sampling stream; each k stops at its first eligible check.
    Budget and threshold decisions depend only on simulated communication and
    sample statistics. Last affordable checkpoint is diagnostic, not a stop.
    """
    if not targets or not all(1 <= k < graph.n for k in targets.values()):
        raise ValueError("k must satisfy 1 <= k < n")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    sampler = Sampler(graph, seed+1000)
    setup, gather = tree_setup(graph), topk_check(graph)
    active = dict(targets)
    stops, last = {}, {}
    q = 0
    for j, target in enumerate(SCHEDULE, 1):
        while q < target:
            sampler.bag()
            q += 1
            # Same last-affordable-check rule as the original experiments.
            if setup + sampler.M + j*gather >= graph.brandes:
                break
        cost = setup + sampler.M + j*gather
        if cost >= graph.brandes:
            break
        ranked = np.argsort(-np.asarray(sampler.sum), kind="stable")[:max(active.values())]
        pred = predictions(sampler.sum, sampler.sq, q, ranked, set(active.values()))
        for label, k in list(active.items()):
            score = pred[k]["p_empirical"]
            last[label] = dict(bags=q, messages=cost, prediction=score,
                               candidates=ranked[:k].copy())
            if score >= threshold:
                stops[label] = last[label]
                del active[label]
        if not active:
            break
    return stops, last

def evaluate_topk(truth, candidate, k):
    ranked = np.argsort(-truth, kind="stable")[:k]
    return np.intersect1d(ranked, candidate, assume_unique=True).size/k
