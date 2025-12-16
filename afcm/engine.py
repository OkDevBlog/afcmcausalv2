from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .config import AFCMConfig
from .node import Node
from .topology import Topology
from .energy import Energy
from .resonance import Resonance
from .plasticity import Plasticity
from .fractal import FractalAggregator
from .explain import Explainer
from .utils import cosine_sim, topk_indices, wrap_pi

@dataclass
class AFCM:
    cfg: AFCMConfig = field(default_factory=AFCMConfig)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42))

    nodes: Dict[int, Node] = field(default_factory=dict)
    topo: Topology = field(default_factory=Topology)

    def __post_init__(self):
        self.energy = Energy(lam=self.cfg.lam, mu=self.cfg.mu, mem_w=self.cfg.mem_w)
        self.resonance = Resonance(cos_thr=self.cfg.cos_thr, phase_thr=self.cfg.phase_thr, phase_weight=self.cfg.phase_weight)
        self.plasticity = Plasticity(
            w_init=self.cfg.w_init, w_max=self.cfg.w_max,
            strengthen=self.cfg.strengthen, weaken=self.cfg.weaken,
            prune_w=self.cfg.prune_w, add_trials=self.cfg.add_trials,
            add_margin=self.cfg.add_margin, remove_trials=self.cfg.remove_trials
        )
        self.fractal = FractalAggregator(meta_min_size=self.cfg.meta_min_size, meta_hits_required=self.cfg.meta_hits_required)
        self.explain = Explainer()

        self._id = 0
        self.influence_trace: List[Tuple[int,int,float]] = []

    def new_node(self, name: str, level: int = 0) -> int:
        nid = self._id
        self._id += 1
        n = Node(node_id=nid, name=name, level=level)
        n.init(self.cfg.d, self.rng)
        self.nodes[nid] = n
        return nid

    def choose_seeds(self, x: np.ndarray) -> List[int]:
        ids = list(self.nodes.keys())
        sims = np.array([cosine_sim(self.nodes[i].psi, x) for i in ids], dtype=np.float32)
        sims01 = 0.5 * (sims + 1.0)
        k = min(self.cfg.seed_k, len(ids))
        top = topk_indices(sims01, k)
        return [ids[i] for i in top]

    def inject(self, seed_ids: List[int], x: np.ndarray, strength: float = 0.7) -> None:
        for nid in seed_ids:
            n = self.nodes[nid]
            n.psi = (n.psi + strength * x).astype(np.float32)
            n.theta = wrap_pi(n.theta + 0.22)

    def dynamics_step(self, x_ref: Optional[np.ndarray] = None) -> None:
        self.influence_trace.clear()
        incoming = {nid: np.zeros((self.cfg.d,), dtype=np.float32) for nid in self.nodes}
        phase_in = {nid: 0.0 for nid in self.nodes}

        for i, nbrs in self.topo.edges.items():
            for j, w in nbrs.items():
                w = float(w)
                contrib = w * self.nodes[i].psi
                incoming[j] += contrib
                phase_in[j] += w * np.sin(self.nodes[i].theta - self.nodes[j].theta)
                self.influence_trace.append((i, j, float(np.linalg.norm(contrib))))

        for nid, n in self.nodes.items():
            noise = self.rng.normal(0.0, self.cfg.noise_std, size=(self.cfg.d,)).astype(np.float32)

            pull_s = (n.mem_short - n.psi)
            pull_l = (n.mem_long - n.psi)

            n.psi = (
                self.cfg.leak * n.psi
                + self.cfg.neighbor_gain * incoming[nid]
                + self.cfg.mem_pull_short * pull_s
                + self.cfg.mem_pull_long * pull_l
                + noise
            ).astype(np.float32)

            n.theta = wrap_pi(n.theta + (n.omega + self.cfg.phase_coupling * phase_in[nid]))

            if x_ref is None:
                n.activity = float(min(1.0, np.linalg.norm(n.psi)))
            else:
                n.activity = 0.5 * (cosine_sim(n.psi, x_ref) + 1.0)

    def run(self, x: np.ndarray, seed_ids: Optional[List[int]] = None) -> Dict[str, object]:
        x = x.astype(np.float32)
        if seed_ids is None:
            seed_ids = self.choose_seeds(x)

        self.inject(seed_ids, x)

        E_hist = []
        churn_total = 0
        stable_steps = 0
        last_cluster: Optional[Set[int]] = None
        created_meta: Optional[int] = None

        for _t in range(self.cfg.steps):
            self.dynamics_step(x_ref=x)

            cluster = self.resonance.detect_cluster(self.nodes, self.topo, seed_ids, self.rng)
            if last_cluster == cluster:
                stable_steps += 1
            else:
                stable_steps = 0
            last_cluster = cluster

            E_hist.append(self.energy.local(self.nodes, self.topo, cluster))

            churn_total += self.plasticity.update_weights(self.nodes, self.topo, cluster, self.resonance)

            # enforce budget before structural updates
            churn_total += self.topo.enforce_budget(self.cfg.edge_budget)

            churn_total += self.plasticity.update_structure(self.nodes, self.topo, cluster, self.energy, self.rng)

            for nid in cluster:
                self.nodes[nid].consolidate(self.cfg.short_rate, self.cfg.long_rate)

            # meta-node creation
            mid = self.fractal.maybe_create_meta(self.nodes, self.topo, cluster, self._id, self.rng)
            if mid is not None:
                created_meta = mid
                self._id += 1

        best = max(self.nodes.values(), key=lambda n: n.activity)
        top_infl = self.explain.top_influences_to(self.influence_trace, best.node_id, k=5)

        return {
            "seeds": seed_ids,
            "final_cluster": sorted(list(last_cluster)) if last_cluster else seed_ids,
            "best": {"id": best.node_id, "name": best.name, "level": best.level, "activity": best.activity},
            "edges": self.topo.edge_count(),
            "created_meta": created_meta,
            "energy_last": E_hist[-1] if E_hist else None,
            "energy_trend": (E_hist[0], E_hist[-1]) if len(E_hist) >= 2 else None,
            "stable_steps_at_end": stable_steps,
            "edge_churn": churn_total,
            "top_influences_to_best": top_infl,
        }
