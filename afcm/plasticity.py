from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Set
import numpy as np
from .node import Node
from .topology import Topology
from .resonance import Resonance
from .energy import Energy

@dataclass
class Plasticity:
    w_init: float = 0.25
    w_max: float = 2.0
    strengthen: float = 0.10
    weaken: float = 0.03
    prune_w: float = 0.06

    add_trials: int = 14
    add_margin: float = -0.015
    remove_trials: int = 16

    def update_weights(self, nodes: Dict[int, Node], topo: Topology, cluster: Set[int], resonance: Resonance) -> int:
        churn = 0
        cl = list(cluster)

        # strengthen/add within cluster
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                i, j = cl[a], cl[b]
                score = resonance.score(nodes[i], nodes[j])
                if score < resonance.cos_thr:
                    continue
                w = topo.get_w(i, j)
                if w == 0.0:
                    topo.add_undirected(i, j, self.w_init)
                    churn += 1
                    w = self.w_init
                w = min(self.w_max, w + self.strengthen * score)
                topo.add_undirected(i, j, w)

        # decay / prune edges touching outside cluster
        for (i, j, w) in topo.undirected_edges():
            if (i in cluster) and (j in cluster):
                continue
            new_w = max(0.0, w - self.weaken)
            if new_w <= self.prune_w:
                topo.remove_undirected(i, j)
                churn += 1
            else:
                topo.add_undirected(i, j, new_w)

        return churn

    def update_structure(self, nodes: Dict[int, Node], topo: Topology, cluster: Set[int], energy: Energy, rng: np.random.Generator) -> int:
        churn = 0
        cl = list(cluster)
        if len(cl) < 2:
            return churn

        # add candidates
        for _ in range(self.add_trials):
            i, j = rng.choice(cl, size=2, replace=False)
            i, j = int(i), int(j)
            if topo.get_w(i, j) > 0.0:
                continue
            dE = energy.delta_add(nodes, topo, i, j, self.w_init, focus=cluster)
            if dE < self.add_margin:
                topo.add_undirected(i, j, self.w_init)
                churn += 1

        # remove candidates that lower energy
        existing = [(i, j) for (i, j, _w) in topo.undirected_edges() if i in cluster and j in cluster]
        rng.shuffle(existing)
        for (i, j) in existing[: self.remove_trials]:
            dE = energy.delta_remove(nodes, topo, i, j, focus=cluster)
            if dE < 0.0:
                topo.remove_undirected(i, j)
                churn += 1

        return churn
