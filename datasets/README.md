# Input datasets

The input archives are **not experiment results**. They contain the exact graph snapshots and offline BC reference vectors used in the experiments, in dense zero-based IDs. The original study uses the undirected, unweighted largest connected component, with self loops and duplicate undirected edges removed.

| Real graph | n | m |
|---|---:|---:|
| URV | 1,133 | 5,451 |
| ca-GrQc | 4,158 | 13,422 |
| ca-HepTh | 8,638 | 24,806 |
| ca-AstroPh | 17,903 | 196,972 |
| ca-CondMat | 21,363 | 91,286 |
| email-Enron | 33,696 | 180,811 |

The five ca-* and email-Enron names refer to the Stanford Network Analysis Project (SNAP) collections (<https://snap.stanford.edu/data/>). URV is the archived university email network. The snapshots are copied from the author's existing research files; original distributor license notices were not retained in that archive. Verify dataset redistribution terms and obtain any required permissions before publicly redistributing the snapshot. No names, email messages or identifying metadata are included; only indexed graph edges and numerical BC values.

- `.graph`: text with first line `n m`, followed by m undirected edge pairs, one per line.
- `.truth`: little-endian float64 normalized exact BC, indexed by the same vertex ID. Read only for post-run evaluation.
- `metadata.csv`: graph size, offline-known diameter, generation group and seed, or prescribed connector k.
- `real.zip`: 12 input files for six real graphs.
- `synthetic.zip`: 208 input files for 104 synthetic graphs.
- `.cache/`: temporary extracted input files (not tracked).

## Regenerating synthetic graphs

The files below reproduce the original generation jobs and independently recompute exact BC, writing to `datasets/generated/`. This is optional and may be slow; supplied snapshots are the default reproduction inputs.

```bash
python -m datasets.generators.generate_networks
python -m datasets.generators.generate_followup
python -m datasets.generators.generate_holdout
python -m datasets.generators.generate_connector
```

The four scripts generate 40 initial discovery, 16 follow-up discovery, 24 holdout and 24 controlled connector graphs, respectively. Use the preserved seeds in each generator. Floating-point precision and dependency versions can affect exact near-ties. The recorded BC snapshots are supplied for identical evaluation.
