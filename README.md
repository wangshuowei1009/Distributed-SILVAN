# Distributed SILVAN: communication-cost experiments

A Python reproducibility package for approximate distributed betweenness centrality (BC) and Top-k identification. The primary metric is the number of **128-bit Messages**, not execution time or real network traffic.

## Experiments

| | Experiment 1: all-node BC | Experiment 2: Top-k |
|---|---|---|
| A | Exact Distance-vector-style BC | Exact BC, then Top-k extraction |
| B | Communication-optimized exact Brandes model | Exact BC, then Top-k extraction |
| C | Distributed SILVAN with absolute-error stopping | Distributed SILVAN with empirical-variance Top-k early stopping |
| Main metrics | Messages, maximum absolute BC error | Messages, actual set overlap, stopping status |

A and B are **analytic core communication models**, not implementations of all distributed protocol steps. C is a single-machine simulator that counts modeled transmissions. All three use the same 128-bit Message size; A/B omit initialization and final collection whereas C includes its modeled initialization, sampling and checks. The comparison should be interpreted within these assumptions, not as an optimality or real-hardware performance claim.

## Quick start

Tested with Python 3.12 and the pinned versions in `requirements.txt`.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run a short example (URV; one trial per experiment):

```bash
python -m experiment1_bc.run --graphs URV --epsilon 0.05 --runs 1
python -m experiment2_topk.run --graphs URV --k 10% --runs 1
```

Outputs are automatically written to `results/` as readable CSV tables. No historical result CSV or intermediate sampling logs are required. The input archives automatically unpack only requested graph/truth files into an ignored local cache.

## Experiment 1: all-node BC

```bash
python -m experiment1_bc.run --epsilon 0.005 0.05 --runs 12 --seed-start 31 --workers 4
```

Default: six real networks, both absolute-error tolerances, 12 random seeds (31–42), fixed delta=0.05. Pure Python can be slow on the larger networks, especially at epsilon=0.005. Select `--graphs`, `--runs` and `--workers` to run a subset. `per_run.csv` includes both exact baseline costs, the simulated SILVAN cost, number of Bags/checks, stopping reason and measured maximum absolute BC error. `summary.csv` reports the averages and error pass count.

## Experiment 2: Top-k

```bash
python -m experiment2_topk.run --k 1 10 20 30 100 10% --runs 12 --seed-start 151 --workers 4
```

The original settings are a predicted overlap threshold of 0.92 and an offline actual-overlap target of 0.90, fixed checkpoints starting at 100 Bags, and a communication budget equal to the optimized Brandes core. The prediction is a heuristic, **not a probabilistic guarantee of 90% actual overlap**. Actual Hit@k is the fraction of the true top-k set recovered; internal order is irrelevant. Equal BC values use ascending dense node ID as the tie-breaker. Ground truth is read only after the decision.

Try a different precision requirement:

```bash
python -m experiment2_topk.run --k 10% --target-hit 0.80 --threshold 0.82 --runs 12
```

Here 0.82 is an example experimental threshold, not a validated calibration. `--target-hit` is the **offline evaluation criterion**; `--threshold` is the **online stopping criterion**. Evaluate alternative thresholds independently before making an accuracy claim.

A success requires predicted stopping, actual Hit@k at least the target, and fewer modeled Messages than optimized Brandes. An unsuccessful run has empty actual stop fields. Last affordable checkpoint values are separately recorded for diagnostics; they are not successful stops or a claim of total attempted communication. The simulator uses the stated checkpoint/budget policy, not a physical online budget oracle.

## Synthetic-network validation

```bash
# Generalization: 56 discovery and 24 independent holdout graphs.
python -m experiment2_topk.run --group discovery --workers 4 --out results/discovery
python -m experiment2_topk.run --group holdout --workers 4 --out results/holdout
# Controlled community connectors: 24 graphs, 8 seeds, k = number of communities.
python -m experiment2_topk.run --group connector --k preset --workers 4 --out results/connector_preset
# Optional full k grid on all 104 synthetic graphs:
python -m experiment2_topk.run --group synthetic --workers 4 --out results/synthetic_grid
```

Seeds are fixed by group: 201–208 (discovery), 211–218 (discovery follow-up), 301–308 (holdout), 401–408 (controlled connectors). Controlled k is pre-specified as 5 or 10, the number of communities, not chosen after inspecting BC. Input snapshots and generator code are retained for reproducibility. The synthetic runner compares the final Top-k method with the two exact models; it deliberately does not reproduce the earlier supplementary ordinary-SILVAN-vs-Top-k comparison.

## Message accounting and code map

- `common/message_counter.py`: 128-bit packing, exact core models and aggregation formulas. A full-send DV record contains an 8-bit tag, node ID, distance and two 64-bit fields. DV cost uses the offline-known graph diameter and the original all-target full-send schedule. Brandes core cost is 2m(n−1) with the assumed one 128-bit record per directed link per nontrivial source.
- `common/sampling.py`: balanced bidirectional BFS, uniform shortest-path draws within each Bag, actual per-link modeled cost; inspect this file for selection, broadcast, traversal, meeting-edge aggregation, path assignment and backward path Messages.
- `experiment1_bc/silvan.py` and `stopping.py`: archived pilot, group and progressive SILVAN stopping implementation; includes formal Rademacher signs.
- `experiment2_topk/topk.py` and `prediction.py`: the final proposed Top-k method, empirical Bag variance, online prediction, early stop.
- `common/exact_bc.py`: offline reproducible exact normalized Brandes implementation; sparse/batched and scalar versions; not a claim that A/B are fully implemented distributed.
- `datasets/`: exact input snapshots, graph statistics, synthetic graph generators and provenance documentation.
- `tests/`: packing, exact BC on analytic graphs, old-result regression checks, qualified and unqualified Top-k stop cases.

## Assumptions and limitations

Undirected, unweighted connected largest-component graphs; IDs 0 to n−1; normalized BC; fixed record widths, per-direction link packing, synchronous communication model. No transport headers, physical link serialization, arbitrary-precision message payload or general distributed termination protocol. Offline-known graph diameter is used only for exact DV cost; exact truth is never an online stopping input. A/B cost excludes initialization and final Top-k collection. The 70%/80%/95% target sweep has not been validated by the archived default experiments. Simulated Message advantage does not guarantee real-hardware speedup. Dataset provenance and redistribution notes are in `datasets/README.md`.

## References

- Distributed exact BC full-send model: Crescenzi et al., arXiv:2001.08108, Algorithm 2 SEND, Algorithm 3 RECEIVE, Theorem 1. <https://arxiv.org/abs/2001.08108>
- Distributed SILVAN approximation and progressively refined stopping, together with the archived experiment implementation and the proposed empirical-variance Top-k stopping heuristic.
