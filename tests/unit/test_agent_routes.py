import json

import pytest

from app.rag.agent.graph import MAX_ATTEMPTS, after_analyze, after_grade
from app.rag.agent.steps import MAX_HISTORY_MESSAGES, MAX_HISTORY_TEXT, clean_query, format_history

DOCUMENTS = ["something"]


def state(**values):
    return {"enough": False, "documents": DOCUMENTS, "attempts": 1, "clarification": ""} | values


def test_after_analyze():
    assert after_analyze(state(clarification="Про що саме?")) == "clarify"
    assert after_analyze(state(clarification="")) == "search"


@pytest.mark.parametrize(
    ("values", "max_attempts", "expected"),
    [
        ({"enough": True}, 2, "answer"),
        ({"enough": False, "attempts": 1}, 2, "rewrite"),
        ({"enough": False, "attempts": 2}, 2, "answer"),  # the limit: the model answers with what there is
        ({"enough": False, "attempts": 1}, 1, "answer"),
        ({"enough": False, "documents": []}, 2, "answer"),  # nothing readable: another phrase cannot help
        ({"enough": True, "documents": [], "attempts": 5}, 2, "answer"),
    ],
)
def test_after_grade(values, max_attempts, expected):
    assert after_grade(state(**values), max_attempts) == expected


def test_the_loop_cannot_go_on_forever():
    # whatever the grade says, some attempt number ends the loop
    assert after_grade(state(attempts=MAX_ATTEMPTS), MAX_ATTEMPTS) == "answer"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  index price  ", "index price"),
        ("", "the question"),
        ("  ab ", "the question"),  # too short for the search
        ("x" * 2000, "x" * 1000),
    ],
)
def test_clean_query(text, expected):
    assert clean_query(text, "the question") == expected


def test_only_the_last_messages_go_to_the_model_and_they_are_cut():
    history = [{"role": "student", "text": f"{number}" + "x" * 2000} for number in range(10)]

    sent = json.loads(format_history(history))

    assert len(sent) == MAX_HISTORY_MESSAGES
    assert [message["text"][:1] for message in sent] == ["4", "5", "6", "7", "8", "9"]
    assert all(len(message["text"]) == MAX_HISTORY_TEXT for message in sent)


def test_no_history():
    assert json.loads(format_history([])) == []
