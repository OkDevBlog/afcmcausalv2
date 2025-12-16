from __future__ import annotations
from dataclasses import dataclass

@dataclass
class AFCMConfig:
    # state dimension
    d: int = 32

    # run loop
    steps: int = 12
    seed_k: int = 4

    # resonance thresholds
    cos_thr: float = 0.72
    phase_thr: float = 0.55
    phase_weight: float = 0.25

    # dynamics
    leak: float = 0.86
    neighbor_gain: float = 0.035
    mem_pull_short: float = 0.10
    mem_pull_long: float = 0.04
    noise_std: float = 0.01
    phase_coupling: float = 0.14

    # plasticity (weights)
    w_init: float = 0.25
    w_max: float = 2.0
    strengthen: float = 0.10
    weaken: float = 0.03
    prune_w: float = 0.06

    # structure control
    edge_budget: int = 120
    add_trials: int = 14
    add_margin: float = -0.015  # ΔE must be < add_margin to add edge
    remove_trials: int = 16

    # energy
    lam: float = 1.0
    mu: float = 0.02
    mem_w: float = 0.6

    # memory consolidation
    short_rate: float = 0.12
    long_rate: float = 0.03

    # fractal aggregation
    meta_min_size: int = 3
    meta_hits_required: int = 3
