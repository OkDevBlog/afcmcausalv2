from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Set
import numpy as np
from .node import Node
from .topology import Topology
from .utils import cosine_sim, phase_lock_score

@dataclass
class Resonance:
    cos_thr: float = 0.72
    phase_thr: float = 0.55
    phase_weight: float = 0.25

    def score(self, a: Node, b: Node) -> float:
        sem01 = 0.5 * (cosine_sim(a.psi, b.psi) + 1.0)
        ph = phase_lock_score(a.theta, b.theta)
        return float((1 - self.phase_weight) * sem01 + self.phase_weight * ph)

    def coherent(self, a: Node, b: Node) -> bool:
        sem01 = 0.5 * (cosine_sim(a.psi, b.psi) + 1.0)
        ph = phase_lock_score(a.theta, b.theta)
        return (sem01 >= self.cos_thr) and (ph >= self.phase_thr)

    def detect_cluster(self, nodes: Dict[int, Node], topo: Topology, seeds: List[int], rng: np.random.Generator) -> Set[int]:
        cluster = set(seeds)
        all_ids = list(nodes.keys())
        changed = True

        while changed:
            changed = False
            current = list(cluster)
            for i in current:
                cand = list(topo.neighbors(i).keys())
                if len(all_ids) > 8:
                    cand += list(rng.choice(all_ids, size=3, replace=False))
                for j in cand:
                    if j in cluster or j == i:
                        continue
                    for k in current:
                        if self.coherent(nodes[k], nodes[j]):
                            cluster.add(j)
                            changed = True
                            break
        return cluster
