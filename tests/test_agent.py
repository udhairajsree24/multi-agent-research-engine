from research_engine import Agent, EpisodicMemory, Orchestrator, default_registry
from research_engine.llm import MockLLM, Step, Verdict


def make_registry(tmp_path):
    (tmp_path / "doc.md").write_text(
        "# Agents\nThe observe step checks tool results before answering.\n")
    return default_registry(docs_root=tmp_path, files_root=tmp_path)


def test_agent_math_task_approved(tmp_path):
    agent = Agent(registry=make_registry(tmp_path), episodic=EpisodicMemory())
    result = agent.run("What is 17% of 2,340 plus the square root of 144?")
    assert result.approved
    assert "409.8" in result.answer
    assert "tool_call" in result.trace.kinds()


def test_agent_doc_task_has_citation(tmp_path):
    agent = Agent(registry=make_registry(tmp_path), episodic=EpisodicMemory())
    result = agent.run("Why does the observe step matter?")
    assert result.approved
    assert "[doc.md]" in result.answer


class LoopingBackend(MockLLM):
    """Plans forever; the runtime must still terminate via max_steps."""

    def plan(self, task, tool_names, feedback=None):
        return [Step("calc", "calculator", {"expression": "1+1"})] * 50

    def critique(self, task, answer, observations):
        return Verdict(False, "never good enough")


def test_loop_terminates_at_max_steps(tmp_path):
    agent = Agent(backend=LoopingBackend(), registry=make_registry(tmp_path),
                  episodic=EpisodicMemory(), max_steps=5, max_retries=10)
    result = agent.run("loop forever")
    assert result.steps_executed == 5
    assert not result.approved


class RejectFirstBackend(MockLLM):
    def __init__(self):
        self.critiques = 0

    def critique(self, task, answer, observations):
        self.critiques += 1
        if self.critiques == 1:
            return Verdict(False, "needs stronger evidence")
        return Verdict(True, "evidence now sufficient")


def test_critic_rejection_triggers_reflection_and_replan(tmp_path):
    backend = RejectFirstBackend()
    agent = Agent(backend=backend, registry=make_registry(tmp_path),
                  episodic=EpisodicMemory())
    result = agent.run("Why does the observe step matter?")
    assert result.approved
    assert result.retries == 1
    kinds = result.trace.kinds()
    assert kinds.count("critique") == 2
    assert "reflection" in kinds


def test_multi_agent_collaboration(tmp_path):
    orch = Orchestrator(registry=make_registry(tmp_path),
                        episodic=EpisodicMemory())
    result = orch.run("Analyze these values in code: 10, 20, 30, 40")
    assert result.approved
    actors = {e.actor for e in result.trace.events}
    assert {"planner", "executor", "critic", "orchestrator"} <= actors
    assert "25" in result.answer  # mean of 10,20,30,40
