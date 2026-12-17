"""multi-agent-research-engine: planner + parallel researchers + critic
+ synthesizer producing cited research reports, on a from-scratch agent
runtime (tools, memory, trace)."""
from .agent import Agent, RunResult
from .llm import MockLLM, OpenAIBackend, Step, Verdict, default_backend
from .memory import Episode, EpisodicMemory, ShortTermMemory
from .multi_agent import CriticAgent, ExecutorAgent, Orchestrator, PlannerAgent
from .research import (ClaimCritic, Evidence, ResearchEngine, ResearchPlanner,
                       ResearchReport, ResearcherAgent, Synthesizer)
from .tools import Tool, ToolRegistry, ToolResult, default_registry
from .trace import TraceLogger

__version__ = "0.1.0"
__all__ = [
    "ResearchEngine", "ResearchReport", "ResearchPlanner", "ResearcherAgent",
    "ClaimCritic", "Synthesizer", "Evidence",
    "Agent", "RunResult", "Orchestrator", "PlannerAgent", "ExecutorAgent",
    "CriticAgent", "MockLLM", "OpenAIBackend", "default_backend", "Step",
    "Verdict", "Tool", "ToolRegistry", "ToolResult", "default_registry",
    "ShortTermMemory", "EpisodicMemory", "Episode", "TraceLogger",
]
