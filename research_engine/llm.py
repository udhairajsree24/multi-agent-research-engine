"""LLM backends.

The runtime talks to a backend through three verbs -- plan, synthesize,
critique -- so the agent loop never cares whether decisions come from a
hosted model or the offline rule-based brain.

MockLLM is a deterministic, rule-based stand-in that makes the whole
system runnable (and testable) with zero API keys. It is deliberately
transparent: keyword/regex heuristics, no pretending to be a model.
OpenAIBackend swaps in a real chat model via env vars.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass


@dataclass
class Step:
    description: str
    tool: str
    args: dict


@dataclass
class Verdict:
    approved: bool
    reason: str


class MockLLM:
    """Rule-based offline brain: plan / synthesize / critique heuristics."""

    name = "mock (rule-based, offline)"

    # ------------------------------------------------------------ planning
    def plan(self, task: str, tool_names: list[str],
             feedback: str | None = None) -> list[Step]:
        clauses = [c.strip() for c in
                   re.split(r"\bthen\b|;|\band also\b", task, flags=re.I)
                   if c.strip()]
        steps: list[Step] = []
        for clause in clauses:
            steps.extend(self._steps_for(clause, tool_names))
        if not steps:
            steps.append(Step(f"Search documents for: {task}",
                              "doc_search", {"query": task}))
        if feedback:
            # Reflection-driven replan: add a verification step the critic
            # asked for (re-check evidence before answering again).
            steps.append(Step(f"Verify evidence (critic feedback: {feedback})",
                              "doc_search", {"query": task, "top_k": 5}))
        return steps

    def _steps_for(self, clause: str, tool_names: list[str]) -> list[Step]:
        low = clause.lower()
        # explicit code / analysis request with a number list
        numbers = re.findall(r"-?\d+(?:\.\d+)?", clause)
        if ("code" in low or "analy" in low or "compute the" in low) \
                and len(numbers) >= 3 and "code_exec" in tool_names:
            data = ", ".join(numbers)
            code = (f"data = [{data}]\n"
                    "result = {'count': len(data), 'mean': round(sum(data)/len(data), 4), "
                    "'min': min(data), 'max': max(data)}")
            return [Step(f"Analyze numbers with code: {numbers}",
                         "code_exec", {"code": code})]
        # file read
        m = re.search(r"([\w./-]+\.(?:md|txt|py|json|csv))", clause)
        if m and ("read" in low or "open" in low or "file" in low) \
                and "file_reader" in tool_names:
            return [Step(f"Read file {m.group(1)}", "file_reader",
                         {"path": m.group(1)})]
        # math
        expr = self._math_expression(clause)
        if expr and "calculator" in tool_names:
            return [Step(f"Calculate {expr}", "calculator",
                         {"expression": expr})]
        # default: document search
        if "doc_search" in tool_names:
            return [Step(f"Search documents: {clause}", "doc_search",
                         {"query": clause})]
        return []

    @staticmethod
    def _math_expression(clause: str) -> str | None:
        text = clause.lower().replace(",", "")
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
                      r"(\1/100)*\2", text)
        text = re.sub(r"square root of\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", text)
        text = re.sub(r"\bplus\b", "+", text)
        text = re.sub(r"\bminus\b", "-", text)
        text = re.sub(r"\btimes\b|\bmultiplied by\b", "*", text)
        text = re.sub(r"\bdivided by\b", "/", text)
        m = re.search(r"[\d(][\d\s.+\-*/()a-z]*\d\)?", text)
        if not m:
            return None
        expr = m.group(0).strip()
        # must contain an operator or function to count as math
        if not re.search(r"[+\-*/]|sqrt", expr):
            return None
        expr = re.sub(r"[^0-9.+\-*/()a-z ]", "", expr).strip()
        # drop leftover English words, keep math identifiers
        expr = re.sub(r"\b(?!sqrt\b|pi\b|e\b)[a-z]+\b", "", expr)
        expr = re.sub(r"\s+", " ", expr).strip(" +")
        return expr or None

    # ---------------------------------------------------------- synthesize
    def synthesize(self, task: str, observations: list[str]) -> str:
        parts = []
        for obs in observations:
            if obs.startswith("ERROR"):
                parts.append(f"(tool error noted: {obs})")
            elif re.fullmatch(r"-?\d+(?:\.\d+)?", obs.strip()):
                parts.append(f"The result is {obs.strip()}.")
            elif "[" in obs and "]" in obs:  # doc_search citations
                parts.append("Based on the documents:\n" + obs)
            else:
                parts.append(obs)
        return "\n".join(parts) if parts else "I could not find an answer."

    # ------------------------------------------------------------ critique
    def critique(self, task: str, answer: str,
                 observations: list[str]) -> Verdict:
        if not answer.strip() or "could not find" in answer:
            return Verdict(False, "answer is empty or admits failure")
        used_docs = any("[" in o and "]" in o for o in observations)
        if used_docs and "[" not in answer:
            return Verdict(False, "document evidence used but answer has no citations")
        if observations and all(o.startswith("ERROR") for o in observations):
            return Verdict(False, "every tool call failed; no evidence for an answer")
        if any(o.startswith("ERROR") for o in observations) \
                and "error" not in answer.lower():
            return Verdict(False, "a tool failed and the answer ignores it")
        return Verdict(True, "answer is grounded in tool observations")


class OpenAIBackend:
    """Real chat-model backend (OpenAI or Azure OpenAI via base URL).

    Env: OPENAI_API_KEY (required), OPENAI_MODEL (default gpt-4o-mini),
    OPENAI_BASE_URL (default https://api.openai.com/v1; point at an
    Azure OpenAI endpoint to use Azure). Untested in CI -- no keys there.
    """

    name = "openai-compatible"

    def __init__(self) -> None:
        self.api_key = os.environ["OPENAI_API_KEY"]
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base = os.environ.get("OPENAI_BASE_URL",
                                   "https://api.openai.com/v1").rstrip("/")

    def _chat(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            f"{self.base}/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read())
        return payload["choices"][0]["message"]["content"]

    def plan(self, task: str, tool_names: list[str],
             feedback: str | None = None) -> list[Step]:
        prompt = (f"Task: {task}\nAvailable tools: {tool_names}\n"
                  + (f"Critic feedback to address: {feedback}\n" if feedback else "")
                  + 'Reply with ONLY a JSON list of steps: '
                    '[{"description": str, "tool": str, "args": {}}]')
        raw = self._chat("You are a planning agent. Output JSON only.", prompt)
        steps = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        return [Step(s["description"], s["tool"], s.get("args", {}))
                for s in steps]

    def synthesize(self, task: str, observations: list[str]) -> str:
        return self._chat(
            "Answer using ONLY the observations; keep citations like [file].",
            f"Task: {task}\nObservations:\n" + "\n---\n".join(observations))

    def critique(self, task: str, answer: str,
                 observations: list[str]) -> Verdict:
        raw = self._chat(
            'You are a strict critic. Reply ONLY JSON: '
            '{"approved": bool, "reason": str}',
            f"Task: {task}\nAnswer: {answer}\nObservations:\n"
            + "\n---\n".join(observations))
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        return Verdict(bool(data["approved"]), str(data["reason"]))


def default_backend():
    """Real model if a key is configured, else the offline mock brain."""
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIBackend()
    return MockLLM()
