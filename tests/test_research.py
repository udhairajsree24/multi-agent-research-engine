from research_engine import EpisodicMemory, ResearchEngine, default_registry
from research_engine.research import ClaimCritic, Evidence
from research_engine.trace import TraceLogger


def make_engine(tmp_path):
    (tmp_path / "agents.md").write_text(
        "# Agents\nThe observe step checks tool results before answering.\n"
        "Episodic memory stores past runs for recall.\n"
        "Faithfulness evaluation checks claims against retrieved context.\n")
    registry = default_registry(docs_root=tmp_path, files_root=tmp_path)
    return ResearchEngine(registry=registry, episodic=EpisodicMemory())


def test_research_report_is_cited_and_approved(tmp_path):
    report = make_engine(tmp_path).research(
        "How do agents use memory and evaluation?")
    assert report.approved
    assert len(report.sub_questions) >= 2
    assert report.evidence
    assert "[agents.md]" in report.markdown
    actors = {e.actor for e in report.trace.events}
    assert "planner" in actors and "critic" in actors
    assert any(a.startswith("researcher-") for a in actors)


def test_critic_rejects_unsupported_claims():
    critic = ClaimCritic()
    evidence = [Evidence("q", "real.md", "supported fact")]
    bad = "# Report\n- Invented claim with fake source. [fake.md]\n"
    verdict = critic.review(bad, evidence, TraceLogger())
    assert not verdict.approved
    good = "# Report\n- Supported fact. [real.md]\n"
    assert critic.review(good, evidence, TraceLogger()).approved


def test_research_on_empty_corpus_does_not_fabricate(tmp_path):
    registry = default_registry(docs_root=tmp_path, files_root=tmp_path)
    engine = ResearchEngine(registry=registry, episodic=EpisodicMemory())
    report = engine.research("What is quantum chromodynamics?")
    assert not report.approved  # honest failure, no invented evidence
    assert "No evidence found" in report.markdown
