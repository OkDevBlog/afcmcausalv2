from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import time

from .engine import AFCM
from .config import AFCMConfig
from .encoder import encode_event_to_vector
from .store import EventStore
from .events import CausalEvent, Fact, EventSignals

def to_py(obj):
    """Recursively convert NumPy types (np.int64/np.float32/ndarray) to plain Python.
    Prevents PydanticSerializationError in FastAPI responses.
    """
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, dict):
        return {to_py(k): to_py(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [to_py(x) for x in obj]

    return obj



class FactIn(BaseModel):
    key: str
    value: str

class SignalsIn(BaseModel):
    confidence: float = 0.5
    surprise: float = 0.0
    severity: float = 0.0

class EventIn(BaseModel):
    event_id: str = Field(..., examples=["e-12091"])
    timestamp: int = Field(default_factory=lambda: int(time.time()))
    context: str = Field(..., examples=["student_session_77"])
    facts: List[FactIn]
    signals: SignalsIn = SignalsIn()
    meta: Optional[Dict[str, Any]] = None

class IngestResponse(BaseModel):
    accepted: bool
    gated: bool
    reason: str
    afcm: Dict[str, Any]

class InferRequest(BaseModel):
    event_id: Optional[str] = None
    event: Optional[EventIn] = None

class Hypothesis(BaseModel):
    cause_chain: List[str]
    confidence: float
    evidence_nodes: List[int]
    explanation: str

class InferResponse(BaseModel):
    hypotheses: List[Hypothesis]
    graph_update: Dict[str, Any]
    afcm: Dict[str, Any]

app = FastAPI(title="AFCM Causal Reasoning Engine", version="0.2.0")

cfg = AFCMConfig(d=64, steps=12, seed_k=5)
engine = AFCM(cfg=cfg)
store = EventStore()

for name in [
    "cause", "effect", "misconception", "definition_gap", "procedure_error",
    "low_confidence", "high_surprise", "high_severity", "intervention", "evidence",
]:
    engine.new_node(name)

def _event_to_vector(e: EventIn) -> np.ndarray:
    facts = [(f.key, f.value) for f in e.facts]
    signals = {"confidence": e.signals.confidence, "surprise": e.signals.surprise, "severity": e.signals.severity}
    return encode_event_to_vector(facts=facts, signals=signals, d=engine.cfg.d)

def _gate_event(e: EventIn) -> Tuple[bool, str]:
    s = float(e.signals.surprise)
    sev = float(e.signals.severity)
    if s >= 0.35 or sev >= 0.65:
        return True, "high_surprise_or_severity"
    return False, "low_surprise_low_severity"

def _make_hypotheses(afcm_out: Dict[str, Any]) -> List[Hypothesis]:
    best = afcm_out.get("best", {})
    cluster_ids = afcm_out.get("final_cluster", [])

    names = []
    for nid in cluster_ids:
        n = engine.nodes.get(int(nid))
        names.append(n.name if n and n.name else f"node_{nid}")

    infl = afcm_out.get("top_influences_to_best", [])
    evidence = [int(src) for (src, _dst, _mag) in infl] if infl else [int(i) for i in cluster_ids[:5]]

    chain = names[:6] if names else ["unknown_cause"]
    explanation = " → ".join(chain)

    conf = float(best.get("activity", 0.5)) * 0.7 + float(afcm_out.get("stable_steps_at_end", 0)) * 0.05
    conf = max(0.05, min(0.95, conf))

    return [Hypothesis(
        cause_chain=chain,
        confidence=conf,
        evidence_nodes=evidence,
        explanation=f"Most coherent causal motif inferred: {explanation}"
    )]

@app.get("/health")
def health():
    return {"ok": True, "nodes": len(engine.nodes), "edges": engine.topo.edge_count()}

@app.post("/ingest_event", response_model=IngestResponse)
def ingest_event(e: EventIn):
    gated, reason = _gate_event(e)

    ce = CausalEvent(
        event_id=e.event_id,
        timestamp=e.timestamp,
        context=e.context,
        facts=[Fact(key=f.key, value=f.value) for f in e.facts],
        signals=EventSignals(confidence=e.signals.confidence, surprise=e.signals.surprise, severity=e.signals.severity),
        meta=e.meta,
    )
    store.add(ce)

    x = _event_to_vector(e)

    if gated:
        out = engine.run(x=x, seed_ids=None)
    else:
        old_steps = engine.cfg.steps
        engine.cfg.steps = max(3, old_steps // 3)
        out = engine.run(x=x, seed_ids=None)
        engine.cfg.steps = old_steps

    return IngestResponse(accepted=True, gated=gated, reason=reason, afcm=to_py(out))

@app.post("/infer_causes", response_model=InferResponse)
def infer_causes(req: InferRequest):
    if req.event is None and req.event_id is None:
        last = store.last(1)
        if not last:
            return InferResponse(hypotheses=[], graph_update={"edges": 0, "meta_nodes_created": 0, "edge_churn": 0}, afcm={})
        e = last[0]
        e_in = EventIn(
            event_id=e.event_id,
            timestamp=e.timestamp,
            context=e.context,
            facts=[FactIn(key=f.key, value=f.value) for f in e.facts],
            signals=SignalsIn(confidence=e.signals.confidence, surprise=e.signals.surprise, severity=e.signals.severity),
            meta=e.meta
        )
    elif req.event is not None:
        e_in = req.event
    else:
        e = store.get(req.event_id)
        if e is None:
            return InferResponse(hypotheses=[], graph_update={"edges": 0, "meta_nodes_created": 0, "edge_churn": 0}, afcm={})
        e_in = EventIn(
            event_id=e.event_id,
            timestamp=e.timestamp,
            context=e.context,
            facts=[FactIn(key=f.key, value=f.value) for f in e.facts],
            signals=SignalsIn(confidence=e.signals.confidence, surprise=e.signals.surprise, severity=e.signals.severity),
            meta=e.meta
        )

    x = _event_to_vector(e_in)
    out = engine.run(x=x, seed_ids=None)

    hyps = _make_hypotheses(out)
    graph_update = {
        "edges": out.get("edges", 0),
        "meta_nodes_created": 1 if out.get("created_meta") is not None else 0,
        "edge_churn": out.get("edge_churn", 0),
    }

    return InferResponse(hypotheses=hyps, graph_update=to_py(graph_update), afcm=to_py(out))
