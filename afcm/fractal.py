from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple
import numpy as np
from .node import Node
from .topology import Topology

@dataclass
class FractalAggregator:
    meta_min_size: int = 3
    meta_hits_required: int = 3
    _hits: Dict[Tuple[int, ...], int] = field(default_factory=dict)

    def maybe_create_meta(
        self,
        nodes: Dict[int, Node],
        topo: Topology,
        cluster: Set[int],
        next_node_id: int,
        rng: np.random.Generator,
    ) -> Optional[int]:
        if len(cluster) < self.meta_min_size:
            return None

        key = tuple(sorted(cluster))
        self._hits[key] = self._hits.get(key, 0) + 1
        if self._hits[key] < self.meta_hits_required:
            return None

        # pooled representation
        members = list(cluster)
        pooled = np.mean(np.stack([nodes[i].psi for i in members], axis=0), axis=0).astype(np.float32)

        meta = Node(node_id=next_node_id, name=f"Meta{next_node_id}", level=1)
        # init memories around pooled state
        meta.psi = pooled.copy()
        meta.mem_short = pooled.copy()
        meta.mem_long = pooled.copy()
        meta.theta = float(rng.uniform(-np.pi, np.pi))
        meta.omega = float(rng.uniform(-0.08, 0.08))

        nodes[next_node_id] = meta

        for i in members:
            topo.add_undirected(next_node_id, i, 1.0)

        self._hits[key] = 0
        return next_node_id
