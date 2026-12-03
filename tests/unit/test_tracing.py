import os

from app import config, tracing
from app.quiz.graph import _run_config


def test_trace_config_adds_name_tags_and_metadata():
    result = tracing.trace_config("chat-agent", {"callbacks": ["x"], "tags": ["a"]}, thread_id="t1")
    assert result["run_name"] == "chat-agent"
    assert result["tags"] == ["a", "chat-agent", config.APP_ENV]
    assert result["metadata"]["thread_id"] == "t1"
    assert result["callbacks"] == ["x"]


def test_trace_config_keeps_the_metadata_of_the_caller():
    result = tracing.trace_config("quiz-run", {"metadata": {"run_id": 5}}, thread_id="t")
    assert result["metadata"]["run_id"] == 5 and result["metadata"]["thread_id"] == "t"


def test_quiz_run_config_is_traced_and_keeps_the_thread():
    result = _run_config("quiz-7", {"callbacks": []})
    assert result["configurable"] == {"thread_id": "quiz-7"}
    assert result["run_name"] == "quiz-run" and result["metadata"]["thread_id"] == "quiz-7"


def clean_environment(monkeypatch, key: str | None):
    for name in ("LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS", "LANGSMITH_TRACING", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    if key is not None:
        monkeypatch.setenv("LANGSMITH_API_KEY", key)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")


def test_tracing_is_switched_off_without_a_real_key(monkeypatch):
    for key in (None, "", "  ", tracing.PLACEHOLDER_KEY):
        clean_environment(monkeypatch, key)
        tracing.configure_tracing()
        assert os.environ["LANGSMITH_TRACING"] == "false", key


def test_tracing_stays_on_with_a_real_key(monkeypatch):
    clean_environment(monkeypatch, "lsv2_pt_example")
    tracing.configure_tracing()
    assert os.environ["LANGSMITH_TRACING"] == "true"


def test_content_is_hidden_by_default(monkeypatch):
    clean_environment(monkeypatch, "lsv2_pt_example")
    monkeypatch.setattr(config, "TRACE_CONTENT", False)
    tracing.configure_tracing()
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true" and os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_content_is_not_hidden_with_the_flag(monkeypatch):
    clean_environment(monkeypatch, "lsv2_pt_example")
    monkeypatch.setattr(config, "TRACE_CONTENT", True)
    tracing.configure_tracing()
    assert "LANGSMITH_HIDE_INPUTS" not in os.environ
