from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Set
import numpy as np
from .node import Node
from .topology import Topology
from .utils import cosine_sim

@dataclass
class Energy:
    lam: float = 1.0
    mu: float = 0.02
    mem_w: float = 0.6
    eps: float = 1e-12

    def mem_term(self, n: Node) -> float:
        diff = (n.psi - n.mem_long)
        return float(np.dot(diff, diff))

    def pair_term(self, a: Node, b: Node) -> float:
        return float(1.0 - cosine_sim(a.psi, b.psi, self.eps))

    def local(self, nodes: Dict[int, Node], topo: Topology, focus: Set[int]) -> float:
        E = 0.0
        for i in focus:
            E += self.mem_w * self.mem_term(nodes[i])

        edges = 0
        seen = set()
        for i in focus:
            for j, w in topo.neighbors(i).items():
                if j not in focus:
                    continue
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                edges += 1
                E += self.lam * float(w) * self.pair_term(nodes[i], nodes[j])
        E += self.mu * edges
        return E

    def delta_add(self, nodes: Dict[int, Node], topo: Topology, i: int, j: int, w_new: float, focus: Set[int]) -> float:
        before = self.local(nodes, topo, focus)
        old = topo.get_w(i, j)
        topo.add_undirected(i, j, w_new)
        after = self.local(nodes, topo, focus)
        # revert
        if old == 0.0:
            topo.remove_undirected(i, j)
        else:
            topo.add_undirected(i, j, old)
        return after - before

    def delta_remove(self, nodes: Dict[int, Node], topo: Topology, i: int, j: int, focus: Set[int]) -> float:
        before = self.local(nodes, topo, focus)
        old = topo.get_w(i, j)
        topo.remove_undirected(i, j)
        after = self.local(nodes, topo, focus)
        topo.add_undirected(i, j, old)
        return after - before
