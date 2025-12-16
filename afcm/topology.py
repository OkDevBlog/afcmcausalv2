from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

@dataclass
class Topology:
    # adjacency: i -> {j: w}
    edges: Dict[int, Dict[int, float]] = field(default_factory=dict)

    def neighbors(self, i: int) -> Dict[int, float]:
        return self.edges.get(i, {})

    def get_w(self, i: int, j: int) -> float:
        return self.edges.get(i, {}).get(j, 0.0)

    def set_w(self, i: int, j: int, w: float) -> None:
        self.edges.setdefault(i, {})[j] = float(w)

    def add_undirected(self, i: int, j: int, w: float) -> None:
        self.set_w(i, j, w)
        self.set_w(j, i, w)

    def remove_undirected(self, i: int, j: int) -> None:
        if i in self.edges and j in self.edges[i]:
            del self.edges[i][j]
            if not self.edges[i]:
                del self.edges[i]
        if j in self.edges and i in self.edges[j]:
            del self.edges[j][i]
            if not self.edges[j]:
                del self.edges[j]

    def undirected_edges(self) -> List[Tuple[int, int, float]]:
        seen = set()
        out = []
        for i, nbrs in self.edges.items():
            for j, w in nbrs.items():
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                out.append((a, b, float(w)))
        return out

    def edge_count(self) -> int:
        return len(self.undirected_edges())

    def enforce_budget(self, budget: int) -> int:
        """Remove weakest edges until <= budget. Returns removed count."""
        removed = 0
        if self.edge_count() <= budget:
            return 0
        edges = sorted(self.undirected_edges(), key=lambda t: t[2])  # by weight
        for (i, j, _w) in edges:
            if self.edge_count() <= budget:
                break
            self.remove_undirected(i, j)
            removed += 1
        return removed
