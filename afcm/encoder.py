from __future__ import annotations
from typing import Iterable, Tuple
import numpy as np
import hashlib

def _stable_hash(text: str) -> int:
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=False)

def encode_event_to_vector(*, facts: Iterable[Tuple[str, str]], signals: dict, d: int) -> np.ndarray:
    """AFCM-native encoder (no external embeddings):
    - Hashing trick over (key=value) tokens into an R^d vector
    - Adds confidence/surprise/severity into dedicated indices
    - L2 normalize for stable scale
    """
    x = np.zeros((d,), dtype=np.float32)

    for k, v in facts:
        token = f"{k}={v}"
        idx = _stable_hash(token) % d
        sign = 1.0 if (_stable_hash(token + "|s") & 1) == 0 else -1.0
        x[idx] += sign * 1.0

        idx2 = _stable_hash(k) % d
        x[idx2] += 0.3 * sign

    conf_i = _stable_hash("__confidence__") % d
    surp_i = _stable_hash("__surprise__") % d
    sev_i  = _stable_hash("__severity__") % d

    x[conf_i] += float(signals.get("confidence", 0.5)) * 2.0
    x[surp_i] += float(signals.get("surprise", 0.0)) * 2.0
    x[sev_i]  += float(signals.get("severity", 0.0)) * 2.0

    n = float(np.linalg.norm(x)) + 1e-8
    return (x / n).astype(np.float32)
