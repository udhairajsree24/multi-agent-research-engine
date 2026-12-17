"""CLI: python -m research_engine "your research question" [--agent|--multi]"""
from __future__ import annotations

import argparse
from pathlib import Path

from .agent import Agent
from .llm import default_backend
from .memory import EpisodicMemory
from .multi_agent import Orchestrator
from .research import ResearchEngine
from .tools import default_registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="research-engine",
        description="Multi-agent research engine: planner, parallel "
                    "researchers, critic, synthesizer -> cited report")
    parser.add_argument("question", help="research question (or task)")
    parser.add_argument("--agent", action="store_true",
                        help="single-agent runtime mode instead of research")
    parser.add_argument("--multi", action="store_true",
                        help="planner+executor+critic task mode")
    parser.add_argument("--docs", default="sample_docs",
                        help="folder doc_search reads (default: sample_docs)")
    parser.add_argument("--memory", default=".research_engine_memory.json",
                        help="episodic memory file")
    parser.add_argument("--trace-json", action="store_true",
                        help="print trace as JSON instead of text")
    args = parser.parse_args(argv)

    backend = default_backend()
    registry = default_registry(docs_root=args.docs, files_root=".")
    episodic = EpisodicMemory(Path(args.memory))
    if args.multi:
        runner, mode = Orchestrator(backend, registry, episodic), "multi-agent task"
    elif args.agent:
        runner, mode = Agent(backend, registry, episodic), "single-agent"
    else:
        runner, mode = ResearchEngine(backend, registry, episodic), "research"

    print(f"backend: {backend.name} | mode: {mode}")
    result = runner.run(args.question)
    print("\n--- trace ---")
    print(result.trace.to_json() if args.trace_json else result.trace.render())
    print("\n--- report ---" if mode == "research" else "\n--- answer ---")
    print(result.answer)
    print(f"\napproved={result.approved} steps={result.steps_executed} "
          f"retries={result.retries}")
    return 0 if result.approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
