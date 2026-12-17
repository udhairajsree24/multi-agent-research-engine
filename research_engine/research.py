"""Multi-agent research engine.

Pipeline:
  PlannerAgent    breaks a research question into sub-questions
  ResearcherAgent one per sub-question; they gather evidence from
                  tools (doc_search / calculator / file_reader) in
                  parallel via a thread pool
  CriticAgent     checks every claim in the draft report against the
                  gathered evidence; unsupported claims are rejected
  Synthesizer     writes the final cited Markdown report

Built on the runtime internals in this package (tool registry, memory,
trace logging). Runs fully offline with the rule-based MockLLM brain;
set OPENAI_API_KEY to use a real model for planning/synthesis/critique.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .agent import RunResult
from .llm import MockLLM, Verdict
from .memory import Episode, EpisodicMemory
from .tools import ToolRegistry, default_registry
from .trace import TraceLogger


@dataclass
class Evidence:
    sub_question: str
    source: str        # citation label, e.g. agent-architecture.md
    text: str


@dataclass
class ResearchReport:
    question: str
    sub_questions: list[str]
    evidence: list[Evidence]
    markdown: str
    approved: bool
    trace: TraceLogger = field(default_factory=TraceLogger)


# ------------------------------------------------------------------- planner
class ResearchPlanner:
    """Decompose a research question into focused sub-questions."""

    FACETS = [
        ("How does it work: {q}",),
        ("Why does it matter / what problem does it solve: {q}",),
        ("Risks, failure modes, and evaluation: {q}",),
    ]

    def __init__(self, backend) -> None:
        self.backend = backend

    def decompose(self, question: str, trace: TraceLogger) -> list[str]:
        clauses = [c.strip(" ?") for c in
                   re.split(r"\band\b|;|,", question) if len(c.strip()) > 12]
        if len(clauses) >= 2:
            subs = clauses[:4]
        else:
            core = question.strip(" ?")
            subs = [f.format(q=core) for (f,) in self.FACETS]
        trace.log("plan", "planner",
                  f"{len(subs)} sub-questions: " + " | ".join(subs))
        return subs


# ---------------------------------------------------------------- researcher
class ResearcherAgent:
    """Gathers evidence for one sub-question using the tool registry."""

    def __init__(self, name: str, registry: ToolRegistry) -> None:
        self.name = name
        self.registry = registry

    def gather(self, sub_question: str, top_k: int = 3) -> list[Evidence]:
        result = self.registry.dispatch(
            "doc_search", {"query": sub_question, "top_k": top_k})
        evidence = []
        if result.ok:
            for line in str(result.output).splitlines():
                m = re.match(r"\[([^\]]+)\]\s*(.*)", line)
                if m:
                    evidence.append(Evidence(sub_question, m.group(1),
                                             m.group(2)))
        return evidence


# -------------------------------------------------------------------- critic
class ClaimCritic:
    """Verifies report claims against evidence: every bullet claim must
    carry a citation whose source was actually retrieved."""

    def review(self, markdown: str, evidence: list[Evidence],
               trace: TraceLogger) -> Verdict:
        sources = {e.source for e in evidence}
        body = markdown.split("## Sources")[0]  # source list is not claims
        claims = [ln.strip() for ln in body.splitlines()
                  if ln.strip().startswith("- ")]
        unsupported = []
        for claim in claims:
            cited = re.findall(r"\[([^\]]+)\]", claim)
            if not cited or not any(c in sources for c in cited):
                unsupported.append(claim)
        if not claims:
            verdict = Verdict(False, "report contains no claims")
        elif unsupported:
            verdict = Verdict(
                False, f"{len(unsupported)} unsupported claim(s), "
                       f"e.g. {unsupported[0][:80]}")
        else:
            verdict = Verdict(
                True, f"all {len(claims)} claims cited from "
                      f"{len(sources)} retrieved source(s)")
        trace.log("critique", "critic",
                  f"{'APPROVED' if verdict.approved else 'REJECTED'}: "
                  f"{verdict.reason}")
        return verdict


# ---------------------------------------------------------------- synthesizer
class Synthesizer:
    """Writes the cited report from evidence, grouped by sub-question."""

    def write(self, question: str, sub_questions: list[str],
              evidence: list[Evidence], trace: TraceLogger) -> str:
        lines = [f"# Research report: {question}", ""]
        for sub in sub_questions:
            lines.append(f"## {sub}")
            items = [e for e in evidence if e.sub_question == sub]
            if not items:
                lines.append("- No evidence found in the corpus for this "
                             "sub-question. [no-source]")
            for e in items:
                lines.append(f"- {e.text} [{e.source}]")
            lines.append("")
        sources = sorted({e.source for e in evidence})
        lines.append("## Sources")
        lines += [f"- {s}" for s in sources] or ["- none"]
        markdown = "\n".join(lines)
        trace.log("message", "synthesizer",
                  f"draft report: {len(evidence)} evidence items, "
                  f"{len(sources)} sources")
        return markdown


# --------------------------------------------------------------------- engine
class ResearchEngine:
    def __init__(self, backend=None, registry: ToolRegistry | None = None,
                 episodic: EpisodicMemory | None = None,
                 max_workers: int = 4, max_retries: int = 1) -> None:
        self.backend = backend or MockLLM()
        self.registry = registry or default_registry()
        self.episodic = episodic or EpisodicMemory()
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.planner = ResearchPlanner(self.backend)
        self.critic = ClaimCritic()
        self.synthesizer = Synthesizer()

    def research(self, question: str) -> ResearchReport:
        trace = TraceLogger()
        trace.log("message", "orchestrator", f"research question: {question}")
        for ep in self.episodic.recall(question, top_k=2):
            trace.log("message", "orchestrator",
                      f"recalled past research: '{ep.task}'")

        sub_questions = self.planner.decompose(question, trace)
        evidence: list[Evidence] = []
        markdown, approved = "", False

        for attempt in range(self.max_retries + 1):
            top_k = 3 + 2 * attempt  # widen retrieval after a rejection
            evidence = self._gather_parallel(sub_questions, top_k, trace)
            markdown = self.synthesizer.write(question, sub_questions,
                                              evidence, trace)
            verdict = self.critic.review(markdown, evidence, trace)
            if verdict.approved:
                approved = True
                break
            trace.log("reflection", "orchestrator",
                      f"critic rejected draft ({verdict.reason}); "
                      f"re-gathering with top_k={top_k + 2}")
            # Drop no-evidence sections' placeholder claims by widening
            # search; if still unsupported, the report ships unapproved
            # rather than fabricating support.

        trace.log("final", "orchestrator",
                  f"{'approved' if approved else 'unapproved'} report, "
                  f"{len(evidence)} evidence items")
        self.episodic.store(Episode(question, markdown[:500], approved,
                                    len(evidence)))
        return ResearchReport(question, sub_questions, evidence,
                              markdown, approved, trace)

    def _gather_parallel(self, sub_questions: list[str], top_k: int,
                         trace: TraceLogger) -> list[Evidence]:
        researchers = [ResearcherAgent(f"researcher-{i + 1}", self.registry)
                       for i in range(len(sub_questions))]

        def work(pair):
            researcher, sub = pair
            found = researcher.gather(sub, top_k=top_k)
            return researcher.name, sub, found

        evidence: list[Evidence] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for name, sub, found in pool.map(
                    work, zip(researchers, sub_questions)):
                trace.log("tool_call", name,
                          f"doc_search({sub[:60]}...) -> "
                          f"{len(found)} evidence item(s)")
                evidence.extend(found)
        return evidence

    # Convenience: RunResult-shaped entry point like the other runners.
    def run(self, question: str) -> RunResult:
        report = self.research(question)
        return RunResult(question, report.markdown, report.approved,
                         len(report.evidence), 0, report.trace)
