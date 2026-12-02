"""The graph of the quiz agents with the real prompts and the real client, a scripted model and a memory checkpointer."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.quiz import checks, graph, steps
from app.quiz.chunks import Chunk
from app.quiz.graph import MAX_REWRITES, MAX_ROUNDS, QuizError, build_quiz_graph, run_quiz
from app.rag.answer import AnswerError
from tests.integration.test_answer import FakeOpenAI

CHUNKS = [
    Chunk(11, "Indexes", "An index lets the database find rows without reading the whole table. It slows writes."),
    Chunk(12, "Transactions", "A transaction groups statements so that they succeed or fail together, as one."),
    Chunk(13, "Joins", "A join combines the rows of two tables by the value of a matching column in both."),
]
QUOTES = {
    1: "find rows without reading the whole table",
    2: "succeed or fail together, as one",
    3: "by the value of a matching column in both",
}
PLAN = {
    "topics": [{"title": "Indexes", "chunk": 1}, {"title": "Transactions", "chunk": 2}, {"title": "Joins", "chunk": 3}]
}
OK = {"reason": "The source proves it.", "ok": True}
NOT_OK = {"reason": "Two options are correct.", "ok": False}
PROMPTS = {steps.PLAN_PROMPT: "plan", steps.WRITE_PROMPT: "write", steps.CRITIC_PROMPT: "critic"}


def written(number: int, text: str | None = None, quote: str | None = None) -> dict:
    return {
        "text": text or f"Question {number}?",
        "options": [
            {"text": "Right", "is_correct": True},
            {"text": "Wrong", "is_correct": False},
            {"text": "Also wrong", "is_correct": False},
        ],
        "explanation": "Because the source says so.",
        "quote": quote or QUOTES[number],
    }


def bad_quote(number: int) -> dict:
    return written(number, quote="this sentence is nowhere in the source")


class Script:
    """Plays the model: which reply it gives to which step, and writes down what was asked in which order."""

    def __init__(self, llm: FakeOpenAI, **replies):
        self.llm = llm
        self.replies = {step: reply if isinstance(reply, list) else [reply] for step, reply in replies.items()}
        self.called: list[str] = []
        llm.on_request = self._on_request

    def _on_request(self):
        step = PROMPTS[self.llm.requests[-1]["input"][0]["content"]]
        self.called.append(step)
        queue = self.replies[step]
        self.llm.reply = queue.pop(0) if len(queue) > 1 else queue[0]

    def user_messages(self, step: str) -> list[str]:
        return [r["input"][1]["content"] for r in self.llm.requests if PROMPTS[r["input"][0]["content"]] == step]


@pytest.fixture
def llm() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def saver() -> InMemorySaver:
    return InMemorySaver()


@pytest.fixture
def quiz(llm, saver):
    return build_quiz_graph(llm.model(), lambda: CHUNKS, saver)


def test_the_graph_stops_for_the_teacher_and_publishes_what_she_approves(llm, quiz):
    script = Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)

    progress = run_quiz(quiz, "t1")

    assert progress.status == "awaiting_review"
    assert progress.trace == ["plan", "write", "check"]
    assert script.called == ["plan", "write", "write", "write", "critic", "critic", "critic"]
    assert progress.review["round"] == 1 and progress.review["last_round"] is False
    assert progress.review["approved_count"] == 0
    assert [(q["index"], q["topic"], q["section"]) for q in progress.review["questions"]] == [
        (0, "Indexes", "Indexes"),
        (1, "Transactions", "Transactions"),
        (2, "Joins", "Joins"),
    ]

    done = run_quiz(quiz, "t1", {"approved": [0, 1, 2]})

    assert done.status == "published"
    assert done.trace[-2:] == ["review", "publish"]
    assert len(script.called) == 7  # nothing more was asked of the model
    assert [(q["topic"], q["chunk_id"], q["question_type"]) for q in done.final] == [
        ("Indexes", 11, "single_choice"),
        ("Transactions", 12, "single_choice"),
        ("Joins", 13, "single_choice"),
    ]
    assert done.final[0]["quote"] == QUOTES[1] and done.final[0]["options"][0] == {"text": "Right", "is_correct": True}


def test_the_material_goes_to_the_user_message_only(llm, quiz):
    script = Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)

    run_quiz(quiz, "t1")

    for request in llm.requests:
        system = request["input"][0]["content"]
        assert system in PROMPTS and not any(chunk.text in system for chunk in CHUNKS)
    assert all(chunk.text in script.user_messages("plan")[0] for chunk in CHUNKS)
    assert [CHUNKS[number].text in message for number, message in enumerate(script.user_messages("write"))] == [
        True
    ] * 3
    assert script.user_messages("plan")[0].startswith("Number of topics: up to 5\n\nChunks (JSON):\n")


def test_a_quote_that_is_not_in_the_chunk_goes_back_to_the_writer_without_a_call_to_the_critic(llm, quiz):
    script = Script(llm, plan={"topics": [PLAN["topics"][0]]}, write=[bad_quote(1), written(1)], critic=OK)

    progress = run_quiz(quiz, "t1")

    assert progress.status == "awaiting_review"
    assert script.called == ["plan", "write", "write", "critic"]  # the critic saw only the second version
    second = script.user_messages("write")[1]
    assert "the quote is not in the source text" in second and "this sentence is nowhere" in second
    assert progress.trace == ["plan", "write", "check", "write", "check"]


def test_the_critic_can_send_a_question_back_with_a_reason(llm, quiz):
    script = Script(
        llm, plan={"topics": [PLAN["topics"][0]]}, write=[written(1), written(1, "Better?")], critic=[NOT_OK, OK]
    )

    progress = run_quiz(quiz, "t1")

    assert progress.review["questions"][0]["text"] == "Better?"
    assert "Two options are correct." in script.user_messages("write")[1]
    assert script.called == ["plan", "write", "critic", "write", "critic"]


def test_a_question_that_never_passes_is_dropped_after_two_rewrites(llm, quiz):
    topics = {"topics": PLAN["topics"][:2]}
    script = Script(llm, plan=topics, write=[bad_quote(1), written(2), bad_quote(1), bad_quote(1)], critic=OK)

    progress = run_quiz(quiz, "t1")

    assert script.called.count("write") == 2 + MAX_REWRITES  # 1 + 2 versions of the first, 1 of the second
    assert [q["index"] for q in progress.review["questions"]] == [1]  # the first one is not shown


def test_when_nothing_passes_the_run_fails(llm, quiz):
    script = Script(llm, plan={"topics": [PLAN["topics"][0]]}, write=bad_quote(1), critic=OK)

    progress = run_quiz(quiz, "t1")

    assert (progress.status, progress.reason) == ("failed", "no question passed the checks")
    assert script.called == ["plan", "write", "write", "write"]
    assert progress.trace[-1] == "fail"


def test_the_planner_cannot_make_up_chunks_or_repeat_a_topic(llm, quiz):
    plan = {
        "topics": [{"title": "Indexes", "chunk": 1}, {"title": " indexes ", "chunk": 2}, {"title": "Ghost", "chunk": 9}]
    }
    script = Script(llm, plan=plan, write=written(1), critic=OK)

    progress = run_quiz(quiz, "t1")

    assert script.called == ["plan", "write", "critic"]
    assert [q["topic"] for q in progress.review["questions"]] == ["Indexes"]


def test_a_plan_without_a_usable_topic_stops_before_any_writing(llm, quiz):
    script = Script(llm, plan={"topics": [{"title": "Ghost", "chunk": 0}]})

    progress = run_quiz(quiz, "t1")

    assert (progress.status, progress.reason) == ("failed", "the planner chose no usable topic")
    assert script.called == ["plan"]


def test_a_material_without_chunks_costs_no_call(llm, saver):
    script = Script(llm, plan=PLAN)

    progress = run_quiz(build_quiz_graph(llm.model(), lambda: [], saver), "t1")

    assert (progress.status, progress.reason) == ("failed", "the material has no chunks")
    assert script.called == []


def test_a_remark_of_the_teacher_rewrites_only_that_question(llm, quiz):
    script = Script(
        llm, plan=PLAN, write=[written(1), written(2), written(3), written(2, "Harder question?")], critic=OK
    )
    run_quiz(quiz, "t1")

    second = run_quiz(quiz, "t1", {"approved": [0, 2], "comments": {"1": "too easy"}})

    assert second.status == "awaiting_review"
    assert second.review["round"] == 2 and second.review["approved_count"] == 2
    assert [(q["index"], q["text"]) for q in second.review["questions"]] == [(1, "Harder question?")]
    assert script.called.count("write") == 4
    assert "too easy" in script.user_messages("write")[3] and "Question 2?" in script.user_messages("write")[3]

    done = run_quiz(quiz, "t1", {"approved": [1]})

    assert done.status == "published"
    assert [q["text"] for q in done.final] == ["Question 1?", "Harder question?", "Question 3?"]


def test_a_remark_gets_the_full_number_of_rewrites_again(llm, quiz):
    script = Script(
        llm,
        plan={"topics": [PLAN["topics"][0]]},
        write=[written(1), bad_quote(1), bad_quote(1), written(1, "Third?")],
        critic=OK,
    )
    run_quiz(quiz, "t1")

    second = run_quiz(quiz, "t1", {"comments": {"0": "change it"}})

    assert second.review["questions"][0]["text"] == "Third?"
    assert script.called.count("write") == 4  # the first, then the remark and two more tries


def test_in_the_last_round_the_remarks_are_not_carried_out(llm, quiz):
    plan = {"topics": PLAN["topics"][:2]}
    Script(
        llm, plan=plan, write=[written(1), written(2)] + [written(1, f"Version {n}?") for n in range(2, 5)], critic=OK
    )
    run_quiz(quiz, "t1")
    run_quiz(quiz, "t1", {"approved": [1], "comments": {"0": "first remark"}})
    third = run_quiz(quiz, "t1", {"comments": {"0": "second remark"}})
    assert MAX_ROUNDS == 3 and third.review["round"] == 3 and third.review["last_round"] is True

    done = run_quiz(quiz, "t1", {"comments": {"0": "third remark"}})

    assert done.status == "published"
    assert [q["topic"] for q in done.final] == ["Transactions"]  # the only approved one


def test_the_teacher_can_reject_everything(llm, quiz):
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    run_quiz(quiz, "t1")

    done = run_quiz(quiz, "t1", {"reject": True, "approved": [0]})

    assert (done.status, done.final) == ("rejected", [])


def test_an_answer_that_keeps_nothing_is_a_rejection(llm, quiz):
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    run_quiz(quiz, "t1")

    assert run_quiz(quiz, "t1", {}).status == "rejected"


@pytest.mark.parametrize(
    "decision",
    [{"approved": [7]}, {"approved": [0], "comments": {"0": "x"}}, {"approved": [0, 0]}, {"approved": "all"}],
)
def test_a_wrong_decision_is_refused(llm, quiz, decision):
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    run_quiz(quiz, "t1")

    with pytest.raises(QuizError):
        run_quiz(quiz, "t1", decision)


def test_another_process_can_go_on_with_the_saved_state(llm, saver):
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    run_quiz(build_quiz_graph(llm.model(), lambda: CHUNKS, saver), "t1")

    later = FakeOpenAI()  # a new process: a new graph, a new client, the same saved state
    after = Script(later, plan=PLAN)
    done = run_quiz(build_quiz_graph(later.model(), lambda: CHUNKS, saver), "t1", {"approved": [0]})

    assert done.status == "published" and len(done.final) == 1
    assert after.called == []


def test_the_threads_do_not_mix(llm, quiz):
    Script(llm, plan={"topics": [PLAN["topics"][0]]}, write=written(1), critic=OK)
    run_quiz(quiz, "a")
    run_quiz(quiz, "b")

    assert run_quiz(quiz, "a", {"approved": [0]}).status == "published"
    assert run_quiz(quiz, "b", {"reject": True}).status == "rejected"


def test_the_saved_state_holds_ids_of_chunks_not_their_text(llm, quiz):
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    run_quiz(quiz, "t1")

    values = quiz.get_state({"configurable": {"thread_id": "t1"}}).values

    assert all(chunk.text not in json.dumps(values) for chunk in CHUNKS)
    assert [question["chunk_id"] for question in values["questions"]] == [11, 12, 13]


def test_a_failing_model_is_an_error_that_does_not_repeat_the_message_of_the_provider(llm, quiz):
    Script(llm, plan=PLAN)
    llm.status = 500

    with pytest.raises(AnswerError) as error:
        run_quiz(quiz, "t1")

    assert "SECRET" not in str(error.value)


def test_the_limit_of_steps_is_enough_for_the_longest_honest_run():
    # plan, three times write and check, review: 8 steps; the limit is far above and still finite
    assert 8 <= graph.RECURSION_LIMIT <= 30


def test_what_the_code_checks_in_a_question():
    source = "An index lets the database\n find rows   without reading the whole table."
    question = {**written(1), "quote": "FIND ROWS without reading the whole table"}
    assert checks.problems(question, source) == []  # spaces and case do not matter

    assert any(
        "not in the source" in p
        for p in checks.problems({**question, "quote": "a different sentence entirely"}, source)
    )
    assert any("quote must be" in p for p in checks.problems({**question, "quote": "short"}, source))
    two_right = [
        {"text": "A", "is_correct": True},
        {"text": "B", "is_correct": True},
        {"text": "C", "is_correct": False},
    ]
    assert checks.problems({**question, "options": two_right}, source) == ["Exactly one option must be correct"]
    assert any("options" in p for p in checks.problems({**question, "options": two_right[:2]}, source))
    same = [{"text": "A", "is_correct": True}, {"text": "a", "is_correct": False}, {"text": "C", "is_correct": False}]
    assert checks.problems({**question, "options": same}, source) == ["Option texts must be unique"]
