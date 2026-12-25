"""Input snapshot and graph metadata. No experimental outputs are required."""
from pathlib import Path
import csv
import zipfile
import numpy as np
from .graph_loader import Graph

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
CACHE = DATA / ".cache"

def metadata():
    with (DATA / "metadata.csv").open(newline="") as f:
        return {r["graph"]: {**r, "n": int(r["n"]), "m": int(r["m"]),
                            "diameter": int(r["diameter"]),
                            "preset_k": int(r["preset_k"]) if r["preset_k"] else None}
                for r in csv.DictReader(f)}

def dataset_file(name, suffix):
    if suffix not in (".graph", ".truth"):
        raise ValueError("invalid dataset suffix")
    row = metadata()[name]
    group = "real" if row["group"] == "real" else "synthetic"
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}{suffix}"
    if not path.exists():
        with zipfile.ZipFile(DATA / f"{group}.zip") as z:
            raw = z.read(path.name)
        # Atomic write: concurrent random seeds may request the same input.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
            f.write(raw)
            temp = Path(f.name)
        temp.replace(path)
    return path

def load_graph(name):
    row = metadata()[name]
    g = Graph(dataset_file(name, ".graph"))
    if (g.n, g.m) != (row["n"], row["m"]):
        raise ValueError("graph metadata mismatch")
    return g, row

def load_truth(name):
    """Use after the online stopping decision only."""
    x = np.fromfile(dataset_file(name, ".truth"), dtype="<f8")
    if len(x) != metadata()[name]["n"] or not np.isfinite(x).all():
        raise ValueError("invalid ground truth")
    return x
