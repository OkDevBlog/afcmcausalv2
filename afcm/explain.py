from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
from .node import Node
from .topology import Topology

@dataclass
class Explainer:
    """Lightweight explainability hooks."""
    def top_influences_to(self, influence_trace: List[Tuple[int,int,float]], dst: int, k: int = 5):
        infl = [(s,d,c) for (s,d,c) in influence_trace if d == dst]
        return sorted(infl, key=lambda t: -t[2])[:k]
