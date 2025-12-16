from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

@dataclass
class Fact:
    key: str
    value: str

@dataclass
class EventSignals:
    confidence: float = 0.5
    surprise: float = 0.0
    severity: float = 0.0

@dataclass
class CausalEvent:
    event_id: str
    timestamp: int
    context: str
    facts: List[Fact]
    signals: EventSignals
    meta: Optional[Dict[str, Any]] = None
