from __future__ import annotations
import numpy as np
from .engine import AFCM
from .config import AFCMConfig

def main():
    afcm = AFCM(cfg=AFCMConfig(d=32, steps=12, seed_k=4))

    red = afcm.new_node("red")
    round_ = afcm.new_node("round")
    fruit = afcm.new_node("fruit")
    sweet = afcm.new_node("sweet")
    chair = afcm.new_node("chair")

    afcm.topo.add_undirected(red, round_, 0.12)
    afcm.topo.add_undirected(round_, fruit, 0.12)
    afcm.topo.add_undirected(fruit, sweet, 0.10)
    afcm.topo.add_undirected(chair, red, 0.03)

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    out = afcm.run(x=x, seed_ids=[red, round_, fruit, sweet])
    print("AFCM Demo Output:")
    for k, v in out.items():
        print(k, "=>", v)

if __name__ == "__main__":
    main()
