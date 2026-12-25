"""Connected, unweighted, undirected dense-ID graph loader."""
from pathlib import Path
from .message_counter import brandes_messages

class Graph:
    def __init__(self, file: Path):
        with file.open() as f:
            self.n, self.m = map(int, f.readline().split())
            n = self.n
            adj = [[] for _ in range(n)]
            for line in f:
                u,v = map(int, line.split())
                adj[u].append(v)
                adj[v].append(u)
        self.adj = [sorted(a) for a in adj]
        self.degree = [len(a) for a in self.adj]
        assert sum(self.degree) == 2*self.m
        self.I = (n-1).bit_length()
        self.D = n.bit_length()
        self.depth = depth = [-1]*n
        self.parent = parent = [-1]*n
        self.sub = sub = [1]*n
        self.order = order = [0]
        depth[0]=0
        for u in order:
            for v in self.adj[u]:
                if depth[v] < 0:
                    depth[v] = depth[u]+1
                    order.append(v)
        assert len(order) == n, "graph must be connected"
        for u in range(1,n):
            parent[u] = next(v for v in self.adj[u] if depth[v] == depth[u]-1)
        for u in reversed(order[1:]):
            sub[parent[u]] += sub[u]
        self.brandes = brandes_messages(n, self.m)

