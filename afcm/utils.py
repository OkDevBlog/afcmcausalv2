from __future__ import annotations
import numpy as np
import math

def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = np.linalg.norm(a) + eps
    nb = np.linalg.norm(b) + eps
    return float(np.dot(a, b) / (na * nb))

def wrap_pi(x: float) -> float:
    return float((x + math.pi) % (2 * math.pi) - math.pi)

def phase_lock_score(theta_i: float, theta_j: float) -> float:
    import math
    d = abs(wrap_pi(theta_i - theta_j))
    return float(max(0.0, 1.0 - d / math.pi))

def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= scores.size:
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])]
