import pytest

from research_engine.tools import (DocSearch, FileReader, ToolRegistry,
                              calculator, code_exec, default_registry)


def test_calculator_arithmetic():
    assert calculator("0.17*2340+sqrt(144)") == pytest.approx(409.8)
    assert calculator("(2+3)*4") == 20


def test_calculator_rejects_code():
    with pytest.raises(Exception):
        calculator("__import__('os').system('echo hi')")
    with pytest.raises(Exception):
        calculator("open('/etc/passwd').read()")


def test_registry_dispatch_unknown_tool_is_observation():
    registry = default_registry()
    result = registry.dispatch("nope", {})
    assert not result.ok
    assert "unknown tool" in result.error


def test_registry_dispatch_tool_error_is_observation():
    registry = default_registry()
    result = registry.dispatch("calculator", {"expression": "1/0"})
    assert not result.ok
    assert "ZeroDivision" in result.error


def test_doc_search_returns_citations(tmp_path):
    (tmp_path / "notes.md").write_text(
        "# Notes\nThe observe step checks retrieval results.\nOther line.\n")
    out = DocSearch(tmp_path)("observe step retrieval")
    assert "[notes.md]" in out
    assert "observe step" in out


def test_file_reader_sandbox(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    reader = FileReader(tmp_path)
    assert reader("a.txt") == "hello"
    with pytest.raises(PermissionError):
        reader("../secret.txt")


def test_code_exec_runs_and_captures_result():
    out = code_exec("data=[1,2,3]\nresult=sum(data)")
    assert "result = 6" in out


def test_code_exec_blocks_imports_and_dunder():
    with pytest.raises(PermissionError):
        code_exec("import os\nprint(os.getcwd())")
    with pytest.raises(PermissionError):
        code_exec("x = ().__class__")
    with pytest.raises(PermissionError):
        code_exec("open('/etc/passwd')")
