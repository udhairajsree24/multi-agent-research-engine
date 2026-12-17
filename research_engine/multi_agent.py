"""Multi-agent mode: planner + executor + critic collaborating.

Same backend/tools/memory as the single agent, but responsibilities are
split across three roles that communicate through explicit messages
(all traced). The orchestrator runs rounds until the critic approves
or the round budget is exhausted.
"""
from __future__ import annotations

from dataclasses import dataclass

from .agent import RunResult
from .llm import MockLLM, Step, Verdict
from .memory import Episode, EpisodicMemory
from .tools import ToolRegistry, default_registry
from .trace import TraceLogger


class PlannerAgent:
    def __init__(self, backend) -> None:
        self.backend = backend

    def plan(self, task: str, tool_names: list[str],
             feedback: str | None, trace: TraceLogger) -> list[Step]:
        steps = self.backend.plan(task, tool_names, feedback)
        trace.log("plan", "planner",
                  f"{len(steps)} steps: " +
                  "; ".join(s.description for s in steps))
        return steps


class ExecutorAgent:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, steps: list[Step], trace: TraceLogger,
                budget: int) -> tuple[list[str], int]:
        observations, used = [], 0
        for step in steps:
            if used >= budget:
                trace.log("message", "executor", "step budget exhausted")
                break
            trace.log("tool_call", "executor", f"{step.tool}({step.args})")
            result = self.registry.dispatch(step.tool, step.args)
            used += 1
            observations.append(result.as_text())
            trace.log("observation", "executor",
                      result.as_text().replace("\n", " | ")[:220])
        return observations, used


class CriticAgent:
    def __init__(self, backend) -> None:
        self.backend = backend

    def review(self, task: str, answer: str, observations: list[str],
               trace: TraceLogger) -> Verdict:
        verdict = self.backend.critique(task, answer, observations)
        trace.log("critique", "critic",
                  f"{'APPROVED' if verdict.approved else 'REJECTED'}: {verdict.reason}")
        return verdict


@dataclass
class Orchestrator:
    backend: object = None
    registry: ToolRegistry | None = None
    episodic: EpisodicMemory | None = None
    max_rounds: int = 3
    max_steps: int = 16

    def __post_init__(self) -> None:
        self.backend = self.backend or MockLLM()
        self.registry = self.registry or default_registry()
        self.episodic = self.episodic or EpisodicMemory()
        self.planner = PlannerAgent(self.backend)
        self.executor = ExecutorAgent(self.registry)
        self.critic = CriticAgent(self.backend)

    def run(self, task: str, trace: TraceLogger | None = None) -> RunResult:
        trace = trace or TraceLogger()
        trace.log("message", "orchestrator", f"task received: {task}")
        feedback, steps_used, answer, approved = None, 0, "", False

        for round_no in range(1, self.max_rounds + 1):
            trace.log("message", "orchestrator", f"round {round_no}")
            steps = self.planner.plan(task, self.registry.names(),
                                      feedback, trace)
            observations, used = self.executor.execute(
                steps, trace, budget=self.max_steps - steps_used)
            steps_used += used
            answer = self.backend.synthesize(task, observations)
            trace.log("message", "executor",
                      f"draft answer: {answer.replace(chr(10), ' | ')[:200]}")
            verdict = self.critic.review(task, answer, observations, trace)
            if verdict.approved:
                approved = True
                break
            feedback = verdict.reason
            trace.log("reflection", "orchestrator",
                      f"sending critic feedback to planner: {feedback}")

        trace.log("final", "orchestrator",
                  f"{'approved' if approved else 'unapproved'} after "
                  f"{steps_used} tool steps")
        self.episodic.store(Episode(task, answer, approved, steps_used))
        return RunResult(task, answer, approved, steps_used,
                         round_no - 1, trace)
