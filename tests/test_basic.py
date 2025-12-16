import numpy as np
from afcm.engine import AFCM
from afcm.config import AFCMConfig

def test_runs_and_returns_output():
    afcm = AFCM(cfg=AFCMConfig(d=16, steps=5, seed_k=3))
    a = afcm.new_node("a")
    b = afcm.new_node("b")
    afcm.topo.add_undirected(a, b, 0.1)

    x = np.random.default_rng(0).normal(0, 1.0, size=(16,)).astype(np.float32)
    out = afcm.run(x, seed_ids=None)
    assert "best" in out
    assert "edges" in out
