"""Archived balanced bidirectional BFS path-Bag simulator.
All additions to M are modeled link-local 128-bit transmission counts.
"""
import bisect, math
import numpy as np
from .graph_loader import Graph
from .message_counter import pack

class RNG:
    """Same MT19937 uint32 stream/rejection sampler as the prior implementation."""
    def __init__(self, seed: int):
        self.gen = np.random.RandomState(seed)
        self.buf = []
        self.idx = 0

    def uint32(self):
        if self.idx == len(self.buf):
            self.buf = self.gen.randint(0, 2**32, size=8192, dtype=np.uint32).tolist()
            self.idx = 0
        v = self.buf[self.idx]
        self.idx += 1
        return v

    def bounded(self, n: int) -> int:
        assert n > 0
        if n == 1:
            return 0
        mask = (1 << (n-1).bit_length()) - 1
        while True:
            value = (self.uint32() << 32 | self.uint32()) if mask >> 32 else self.uint32()
            value &= mask
            if value < n:
                return value

class Sampler:
    """Balanced bidirectional BFS and uniform shortest-path sampling per bag.

    Stamp arrays avoid whole-graph resetting. S and Q accumulate bag contributions.
    Message costs include source/target selection, announcements, BFS expansions,
    cross-edge aggregation, path assignment and backward path messages.
    """
    def __init__(self, graph: Graph, seed: int):
        self.g=graph
        self.r=RNG(seed)
        n=graph.n
        self.stamp=([0]*n,[0]*n)
        self.dist=([0]*n,[0]*n)
        self.count=([0]*n,[0]*n)
        self.sum=[0.0]*n
        self.sq=[0.0]*n
        self.hit=[0]*n
        self.cross=[0]*n
        self.M=0
        self.step=0
        self.last_nodes=[]
        self.last_values=[]
        self.last_length=0

    def bag(self, signs: int=0):
        g=self.g
        n=g.n
        N=n-1
        self.step+=1
        mark=self.step
        rng=self.r.bounded
        s=rng(n); t=rng(n-1); t += t>=s
        M=self.M+2*(g.depth[s]+g.depth[t])+N*pack(8+2*g.I+64+1+signs)+N*pack(136)
        stamp,dist,cnt=self.stamp,self.dist,self.count
        adj,degree,parent=g.adj,g.degree,g.parent
        frontier=[[s],[t]]
        dep=[0,0]
        vol=[degree[s],degree[t]]
        for k,u in enumerate((s,t)):
            stamp[k][u]=mark
            dist[k][u]=0
            cnt[k][u]=1
        bu=[]; bv=[]; bw=[]
        cross=self.cross
        sig=0
        while not bu:
            k=0 if vol[0]<=vol[1] else 1
            o=1-k
            sk,so=stamp[k],stamp[o]
            dk,do=dist[k],dist[o]
            ck,co=cnt[k],cnt[o]
            next_depth=dep[k]+1
            next_layer=[]
            nextvol=0
            bfs=0
            cross_touched=[]
            for u in frontier[k]:
                cu=ck[u]
                bfs+=degree[u]
                for v in adj[u]:
                    if so[v]==mark:
                        assert do[v]==dep[o]
                        sig+=cu*co[v]
                        bu.append(u); bv.append(v); bw.append(sig)
                        z=v
                        while z:
                            if not cross[z]:
                                cross_touched.append(z)
                            cross[z]+=1
                            z=parent[z]
                    elif sk[v]!=mark:
                        sk[v]=mark; dk[v]=next_depth; ck[v]=cu
                        next_layer.append(v)
                        nextvol+=degree[v]
                    elif dk[v]==next_depth:
                        ck[v]+=cu
            M+=N*pack(8+1+g.D)+bfs*pack(72)+N*pack(136)
            for z in cross_touched:
                M+=pack(136+(2*g.I+128)*cross[z])-pack(136)
                cross[z]=0
            if not bu:
                assert next_layer
                frontier[k]=next_layer
                dep[k]+=1; vol[k]=nextvol
        paths=math.ceil(math.log(10.0)*sig)
        assert paths>0
        M+=N*pack(8+128+2*g.D+2*g.I*paths)
        touched=[]
        link={}
        hit=self.hit
        for _ in range(paths):
            z=bisect.bisect_right(bw,rng(sig))
            for kk,v in ((k,bu[z]),(o,bv[z])):
                sk,dk,ck=stamp[kk],dist[kk],cnt[kk]
                while dk[v]>0:
                    if not hit[v]: touched.append(v)
                    hit[v]+=1
                    target=rng(ck[v])
                    before=v
                    next_depth=dk[v]-1
                    for p in adj[v]:
                        if sk[p]==mark and dk[p]==next_depth:
                            target-=ck[p]
                            if target<0:
                                key=(v,p)
                                link[key]=link.get(key,0)+1
                                v=p
                                break
                    assert before!=v
        M+=sum(pack(73*count) for count in link.values())
        self.last_nodes=touched
        self.last_values=[]
        self.last_length=dep[0]+dep[1]
        for v in touched:
            f=hit[v]/paths
            self.last_values.append(f)
            self.sum[v]+=f
            self.sq[v]+=f*f
            hit[v]=0
        self.M=M

