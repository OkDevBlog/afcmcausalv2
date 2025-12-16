from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from .events import CausalEvent

@dataclass
class EventStore:
    events: Dict[str, CausalEvent] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)

    def add(self, e: CausalEvent) -> None:
        if e.event_id not in self.events:
            self.order.append(e.event_id)
        self.events[e.event_id] = e

    def get(self, event_id: str) -> Optional[CausalEvent]:
        return self.events.get(event_id)

    def last(self, n: int = 20) -> List[CausalEvent]:
        ids = self.order[-n:]
        return [self.events[i] for i in ids]
