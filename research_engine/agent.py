"""Single-agent runtime: plan -> act -> observe -> reflect -> answer.

The loop is bounded two ways: max_steps caps total tool executions
(termination guarantee), and max_retries caps critic-driven replans.
Every transition is written to the trace and short-term memory;
finished runs are stored as episodes for later recall.
"""
from __future__ import annotations

from dataclasses import dataclass

from .llm import MockLLM
from .memory import Episode, EpisodicMemory, ShortTermMemory
from .tools import ToolRegistry, default_registry
from .trace import TraceLogger


@dataclass
class RunResult:
    task: str
    answer: str
    approved: bool
    steps_executed: int
    retries: int
    trace: TraceLogger


class Agent:
    def __init__(self, backend=None, registry: ToolRegistry | None = None,
                 episodic: EpisodicMemory | None = None,
                 max_steps: int = 12, max_retries: int = 2) -> None:
        self.backend = backend or MockLLM()
        self.registry = registry or default_registry()
        self.episodic = episodic or EpisodicMemory()
        self.max_steps = max_steps
        self.max_retries = max_retries

    def run(self, task: str, trace: TraceLogger | None = None) -> RunResult:
        trace = trace or TraceLogger()
        memory = ShortTermMemory()
        memory.add("user", task)

        for ep in self.episodic.recall(task, top_k=2):
            trace.log("message", "agent",
                      f"recalled episode: '{ep.task}' -> {ep.answer[:80]}")
            memory.add("system", f"Past similar task: {ep.task} => {ep.answer}")

        feedback: str | None = None
        steps_executed = 0
        answer, approved = "", False

        for attempt in range(self.max_retries + 1):
            plan = self.backend.plan(task, self.registry.names(), feedback)
            trace.log("plan", "agent",
                      f"attempt {attempt + 1}: " +
                      " -> ".join(f"{s.tool}" for s in plan))
            observations: list[str] = []
            for step in plan:
                if steps_executed >= self.max_steps:
                    trace.log("reflection", "agent",
                              f"max_steps={self.max_steps} reached; stopping loop")
                    break
                trace.log("tool_call", "agent",
                          f"{step.tool}({step.args})  # {step.description}")
                result = self.registry.dispatch(step.tool, step.args)
                steps_executed += 1
                obs = result.as_text()
                observations.append(obs)
                memory.add("tool", f"{step.tool}: {obs[:300]}")
                trace.log("observation", "agent", obs.replace("\n", " | ")[:220])

            answer = self.backend.synthesize(task, observations)
            verdict = self.backend.critique(task, answer, observations)
            trace.log("critique", "critic",
                      f"{'APPROVED' if verdict.approved else 'REJECTED'}: {verdict.reason}")
            if verdict.approved:
                approved = True
                break
            # Reflection: record why it failed, feed back into replanning.
            feedback = verdict.reason
            memory.add("reflection", f"Critic rejected answer: {verdict.reason}")
            trace.log("reflection", "agent",
                      f"replanning with feedback: {verdict.reason}")
            if steps_executed >= self.max_steps:
                break

        trace.log("final", "agent",
                  f"{'approved' if approved else 'unapproved'} after "
                  f"{steps_executed} tool steps")
        self.episodic.store(Episode(task=task, answer=answer,
                                    approved=approved, steps=steps_executed))
        return RunResult(task, answer, approved, steps_executed,
                         attempt, trace)
