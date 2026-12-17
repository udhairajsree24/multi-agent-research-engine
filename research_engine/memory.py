"""Agent memory: bounded short-term context + persistent episodic store."""
from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Message:
    role: str          # system | user | assistant | tool | reflection
    content: str
    ts: float = field(default_factory=time.time)


class ShortTermMemory:
    """Rolling window of the current run's messages (context budget)."""

    def __init__(self, max_messages: int = 50) -> None:
        self._messages: deque[Message] = deque(maxlen=max_messages)

    def add(self, role: str, content: str) -> Message:
        msg = Message(role, content)
        self._messages.append(msg)
        return msg

    def history(self) -> list[Message]:
        return list(self._messages)

    def render(self) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in self._messages)

    def __len__(self) -> int:
        return len(self._messages)


@dataclass
class Episode:
    task: str
    answer: str
    approved: bool
    steps: int
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"task": self.task, "answer": self.answer,
                "approved": self.approved, "steps": self.steps, "ts": self.ts}


class EpisodicMemory:
    """JSON-file store of past runs; recall by keyword overlap.

    A production system would embed episodes in a vector store; keyword
    overlap keeps this dependency-free while preserving the interface
    (store / recall) an embedding backend would slot into.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._episodes: list[Episode] = []
        if self.path and self.path.exists():
            try:
                raw = json.loads(self.path.read_text())
                self._episodes = [Episode(**e) for e in raw]
            except (json.JSONDecodeError, TypeError):
                self._episodes = []

    def store(self, episode: Episode) -> None:
        self._episodes.append(episode)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                [e.to_dict() for e in self._episodes], indent=2))

    def recall(self, query: str, top_k: int = 3) -> list[Episode]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for ep in self._episodes:
            overlap = len(terms & set(re.findall(r"[a-z0-9]+", ep.task.lower())))
            if overlap:
                scored.append((overlap, ep.ts, ep))
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        return [ep for _, _, ep in scored[:top_k]]

    def __len__(self) -> int:
        return len(self._episodes)
