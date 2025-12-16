from __future__ import annotations
import argparse
import numpy as np

from afcm.engine import AFCM
from afcm.config import AFCMConfig

def make_gaussians(rng, d=32, n_classes=5, n_per=200, spread=0.6):
    centers = rng.normal(0, 2.0, size=(n_classes, d)).astype(np.float32)
    X = []
    y = []
    for c in range(n_classes):
        pts = centers[c] + rng.normal(0, spread, size=(n_per, d)).astype(np.float32)
        X.append(pts); y.append(np.full((n_per,), c))
    return np.vstack(X), np.concatenate(y), centers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    cfg = AFCMConfig(d=args.d, steps=args.steps, seed_k=4)
    afcm = AFCM(cfg=cfg)

    # create a bank of concept nodes (anchors)
    anchors = [afcm.new_node(f"anchor_{i}") for i in range(12)]
    # light random initial graph
    for _ in range(20):
        i, j = rng.choice(anchors, size=2, replace=False)
        afcm.topo.add_undirected(int(i), int(j), float(rng.uniform(0.03, 0.15)))

    X, y, centers = make_gaussians(rng, d=args.d, n_classes=5, n_per=200)

    # One-shot new class
    new_center = rng.normal(0, 2.0, size=(args.d,)).astype(np.float32)
    x_one = new_center + rng.normal(0, 0.6, size=(args.d,)).astype(np.float32)

    # Think/learn on one example (inference-time)
    out_one = afcm.run(x_one, seed_ids=None)

    # Evaluate: classify by nearest "meta/cluster signature" proxy:
    # Here we use a quick proxy: after one-shot, we expect energy decreases + stable cluster emerges.
    # This script logs AFCM internal metrics (not a full classifier).
    print("\n[One-shot binding] internal metrics:")
    for k in ["seeds","edges","created_meta","energy_trend","stable_steps_at_end","edge_churn"]:
        print(k, "=>", out_one.get(k))

    # Now run on a few more samples from new class and check if system stabilizes faster
    print("\n[Generalization] stability on 10 new samples:")
    stable = []
    for t in range(10):
        xq = new_center + rng.normal(0, 0.6, size=(args.d,)).astype(np.float32)
        out = afcm.run(xq, seed_ids=None)
        stable.append(out["stable_steps_at_end"])
    print("stable_steps_at_end:", stable)
    print("avg:", float(np.mean(stable)))

if __name__ == "__main__":
    main()
