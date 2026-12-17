"""Offline demo, no API keys needed.

1. Research mode: planner decomposes the question, researcher agents
   gather evidence in parallel, critic verifies claims, synthesizer
   writes a cited report.
2. Single-agent runtime: multi-step math via the calculator tool.
3. Multi-agent task mode: planner + executor + critic analyze numbers
   with the sandboxed code executor.
"""
from pathlib import Path

from research_engine import (Agent, EpisodicMemory, Orchestrator,
                             ResearchEngine, default_registry)

ROOT = Path(__file__).parent


def show(title: str, result) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(result.trace.render())
    print("\n--- output ---")
    print(result.answer)
    print(f"approved={result.approved} steps={result.steps_executed}")


def main() -> None:
    registry = default_registry(docs_root=ROOT / "sample_docs", files_root=ROOT)
    episodic = EpisodicMemory()  # in-memory for the demo

    engine = ResearchEngine(registry=registry, episodic=episodic)
    show("Demo 1: multi-agent research report",
         engine.run("How do AI agents use memory, how is RAG evaluation "
                    "done, and what makes agent tool calling reliable?"))

    agent = Agent(registry=registry, episodic=episodic)
    show("Demo 2: single-agent math task",
         agent.run("What is 17% of 2,340 plus the square root of 144?"))

    orchestrator = Orchestrator(registry=registry, episodic=episodic)
    show("Demo 3: planner + executor + critic task",
         orchestrator.run(
             "Analyze these response times in code: 120, 95, 210, 88, 340, 150"))


if __name__ == "__main__":
    main()
