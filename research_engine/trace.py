"""Structured trace logging: every plan, tool call, observation,
reflection, and verdict is recorded so a run can be replayed/audited."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass
class TraceEvent:
    kind: str       # plan | tool_call | observation | reflection | critique | final | message
    actor: str      # agent | planner | executor | critic | orchestrator
    detail: str
    ts: float = field(default_factory=time.time)


class TraceLogger:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []
        self._start = time.time()

    def log(self, kind: str, actor: str, detail: str) -> TraceEvent:
        event = TraceEvent(kind, actor, detail)
        self.events.append(event)
        return event

    def render(self) -> str:
        lines = []
        for i, e in enumerate(self.events, 1):
            elapsed = e.ts - self._start
            lines.append(f"{i:>2}. [{elapsed:5.2f}s] {e.actor:<12} "
                         f"{e.kind:<12} {e.detail}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            [{"kind": e.kind, "actor": e.actor, "detail": e.detail,
              "ts": e.ts} for e in self.events], indent=2)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]
