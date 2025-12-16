from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Node:
    node_id: int
    name: str = ""
    level: int = 0

    psi: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    mem_short: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    mem_long: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))

    theta: float = 0.0
    omega: float = 0.0
    activity: float = 0.0

    def init(self, d: int, rng: np.random.Generator) -> None:
        self.psi = rng.normal(0.0, 0.15, size=(d,)).astype(np.float32)
        self.mem_short = np.zeros((d,), dtype=np.float32)
        self.mem_long = np.zeros((d,), dtype=np.float32)

        self.theta = float(rng.uniform(-np.pi, np.pi))
        self.omega = float(rng.uniform(-0.08, 0.08))
        self.activity = 0.0

    def consolidate(self, short_rate: float, long_rate: float) -> None:
        self.mem_short = (1 - short_rate) * self.mem_short + short_rate * self.psi
        self.mem_long = (1 - long_rate) * self.mem_long + long_rate * self.mem_short
