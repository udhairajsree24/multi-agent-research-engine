# multi-agent-research-engine

A multi-agent research engine built from scratch in Python — no
LangChain, no framework dependencies. A planner agent breaks a research
question into sub-questions, researcher agents gather evidence from
tools in parallel, a critic agent checks every claim against the
evidence, and a synthesizer writes a cited Markdown report.

It runs **fully offline** with a deterministic rule-based brain
(`MockLLM`), so the demo and tests need zero API keys. Set
`OPENAI_API_KEY` to swap in a real chat model (OpenAI or Azure OpenAI
via `OPENAI_BASE_URL`) for planning, synthesis, and critique.

By Sree Udhai Raj, AI/ML Engineer — portfolio project.

## Architecture

```mermaid
flowchart TD
    Q[Research question] --> P[Planner agent<br/>decompose into sub-questions]
    P --> R1[Researcher 1]
    P --> R2[Researcher 2]
    P --> R3[Researcher 3]
    R1 --> T[(Tool registry<br/>doc_search · calculator<br/>file_reader · code_exec)]
    R2 --> T
    R3 --> T
    T --> E[Evidence with citations]
    E --> S[Synthesizer<br/>cited Markdown report]
    S --> C{Critic agent<br/>every claim cited<br/>from retrieved evidence?}
    C -- rejected --> P
    C -- approved --> Report[Final report]
    M[(Episodic memory)] -. recall / store .-> P
    TR[Trace logger] -. every step .-> Report
```

Under the research pipeline sits a small agent runtime, also usable
directly:

- **Agent loop** — plan → tool call → observe → reflect → answer, with
  `max_steps` termination and critic-driven replanning (`agent.py`)
- **Multi-agent task mode** — planner + executor + critic collaborating
  through traced messages (`multi_agent.py`)
- **Tool registry** — schema-described tools with safe dispatch; tool
  failures become observations, not crashes (`tools.py`)
  - `calculator` — whitelisted-AST arithmetic (no `eval`)
  - `doc_search` — keyword search over local docs with citations
    (offline stand-in for web search / RAG retrieval)
  - `file_reader` — sandboxed to a root directory
  - `code_exec` — sandbox-lite Python: AST whitelist, no imports or
    dunder access, tiny builtin set, timeout, capped output
- **Memory** — bounded short-term context window + persistent episodic
  store with recall (`memory.py`)
- **Trace logging** — every plan, tool call, observation, reflection,
  and verdict, renderable as text or JSON (`trace.py`)
- **Backends** — `MockLLM` (rule-based, offline, transparent) or
  `OpenAIBackend` (`llm.py`); the loop only sees plan / synthesize /
  critique verbs

## Quickstart

```bash
python3 demo.py            # research report + agent + multi-agent demos
python3 -m pytest -q       # 18 tests

# Research mode (default)
python3 -m research_engine "How do agents use memory, and how is faithfulness evaluated?"

# Single-agent and multi-agent task modes
python3 -m research_engine --agent "What is 17% of 2,340 plus the square root of 144?"
python3 -m research_engine --multi "Analyze these values in code: 10, 20, 30, 40"

# Point doc_search at your own corpus
python3 -m research_engine --docs ./my_docs "your research question"

# Real model instead of the offline brain
OPENAI_API_KEY=... python3 -m research_engine "your research question"
# Azure OpenAI: also set OPENAI_BASE_URL to your Azure endpoint
```

No dependencies for the core (Python 3.10+ standard library only);
`pytest` is only needed for tests.

## Example trace (research mode)

```text
 1. [ 0.00s] orchestrator message      research question: How do AI agents use memory, how is RAG evaluation done, and what makes agent tool calling reliable?
 2. [ 0.00s] planner      plan         3 sub-questions: How do AI agents use memory | how is RAG evaluation done | what makes agent tool calling reliable
 3. [ 0.00s] researcher-1 tool_call    doc_search(How do AI agents use memory...) -> 1 evidence item(s)
 4. [ 0.00s] researcher-2 tool_call    doc_search(how is RAG evaluation done...) -> 1 evidence item(s)
 5. [ 0.00s] researcher-3 tool_call    doc_search(what makes agent tool calling reliable...) -> 2 evidence item(s)
 6. [ 0.00s] synthesizer  message      draft report: 4 evidence items, 3 sources
 7. [ 0.00s] critic       critique     APPROVED: all 4 claims cited from 3 retrieved source(s)
 8. [ 0.00s] orchestrator final        approved report, 4 evidence items
```

Report excerpt:

```markdown
# Research report: How do AI agents use memory, how is RAG evaluation done, ...

## How do AI agents use memory
- Short-term memory is the rolling context window of the current run: [memory-systems.md]

## how is RAG evaluation done
- Faithfulness measures whether every claim in an answer is supported by [rag-evaluation.md]

## Sources
- agent-architecture.md
- memory-systems.md
- rag-evaluation.md
```

If the corpus has no evidence, the engine says so and ships the report
**unapproved** rather than fabricating support — the critic rejects
claims whose citations were never retrieved, and the orchestrator
re-gathers with wider retrieval before giving up.

## Project layout

```text
research_engine/
  research.py     planner / researchers / critic / synthesizer pipeline
  agent.py        single-agent loop with reflection + termination caps
  multi_agent.py  planner + executor + critic task collaboration
  tools.py        registry + calculator, doc_search, file_reader, code_exec
  memory.py       short-term window + episodic store
  llm.py          MockLLM (offline) + OpenAI/Azure backend
  trace.py        structured trace logging
  cli.py          command-line interface
sample_docs/      small corpus the demo researches over
tests/            tool dispatch, memory, loop termination, critic
                  rejection, research pipeline, no-fabrication path
demo.py           three offline demos
```

## Notes / honest limits

- `MockLLM` is a transparent rule-based stand-in, not a model — it makes
  the system runnable and testable offline. Real reasoning quality
  comes from the OpenAI/Azure backend.
- `code_exec` is a demo-grade sandbox (AST whitelist + timeout), not a
  security boundary for hostile code. Use a container/VM for that.
- Episodic recall uses keyword overlap; the interface is the same one
  an embedding/vector-store backend would implement.
