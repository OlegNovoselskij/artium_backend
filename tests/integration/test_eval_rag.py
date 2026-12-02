"""The evaluation itself, with fake models: whether it counts and labels what happened correctly."""

import json
import re
import zlib

import pytest
from sqlalchemy import true

from app import config, embedding_worker
from app.embeddings import Embedded, EmbeddingError
from app.models.catalog import Course
from app.models.chunk import EMBEDDING_DIMENSIONS, MaterialChunk
from app.rag.agent import steps
from app.rag.evaluation import runner
from app.rag.evaluation.corpus import COURSE_TITLE, rebuild_course
from app.rag.evaluation.dataset import load_dataset
from app.repository import search_repository
from app.scripts import eval_rag
from tests.integration.test_answer import FakeOpenAI

DATASET, _ = load_dataset()
CASES = {case.id: case for case in DATASET.cases}


class WordsEmbedder:
    """Texts with the same words get near vectors: a very poor model, but the search behaves like a search."""

    model = "words"

    def __init__(self):
        self.down = False

    def embed(self, texts):
        if self.down:
            raise EmbeddingError("OpenAI: HTTP 503 (None)")
        vectors = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIMENSIONS
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word[:5].encode()) % EMBEDDING_DIMENSIONS] += 1.0
            vectors.append(vector)
        return Embedded(vectors, len(texts))


@pytest.fixture
def embedder() -> WordsEmbedder:
    return WordsEmbedder()


@pytest.fixture
def course(db, embedder):
    built = rebuild_course(db, DATASET.corpus)
    while embedding_worker.embed_pending(embedder):
        pass
    return built


@pytest.fixture
def run(db, course, embedder):
    def one(case_id, reply=None, judge_reply=None, llm=None):
        chat = llm or FakeOpenAI()
        if reply is not None:
            chat.reply = reply
        judge = None
        if judge_reply is not None:
            judge = FakeOpenAI()
            judge.reply = {"reason": "тому", **judge_reply}
        result = runner.run_case(
            db, CASES[case_id], course, embedder, chat.model(), None if judge is None else judge.model()
        )
        return result, chat, judge

    return one


def cite_the_evidence(llm, case_id, text="Відповідь."):
    """The fake model cites exactly the sources that hold the evidence of the case."""

    def prepare():
        sources = json.loads(llm.requests[-1]["input"][1]["content"].split("Sources (JSON):\n", 1)[1])
        numbers = [s["number"] for s in sources if any(quote in s["text"] for quote in CASES[case_id].evidence)]
        llm.reply = {"found": bool(numbers), "answer": text, "sources": numbers}

    llm.on_request = prepare
    return llm


def test_the_course_is_rebuilt_not_copied(db, course):
    again = rebuild_course(db, DATASET.corpus)

    sections = sum(len(lesson.sections) for lesson in DATASET.corpus)
    assert db.query(Course).filter(Course.title == COURSE_TITLE).count() == 1
    assert db.query(MaterialChunk).count() == sections
    assert again.users == course.users


def test_a_good_answer_passes_and_gets_its_numbers(run):
    result, chat, judge = run(
        "dlq", judge_reply={"correct": True, "faithful": True}, llm=cite_the_evidence(FakeOpenAI(), "dlq")
    )

    assert result.outcome == "passed"
    assert (result.found, result.correct, result.faithful, result.leaked) == (True, True, True, False)
    assert (result.recall, result.citation_recall, result.citation_precision) == (1.0, 1.0, 1.0)
    assert 0 < result.reciprocal_rank <= 1
    assert len(result.retrieved) == runner.TOP_K
    place = round(1 / result.reciprocal_rank) - 1
    assert result.retrieved[place].startswith("Черги повідомлень > Dead-letter queue (")
    assert (result.input_tokens, result.output_tokens) == (10, 5)  # of the question, without the judge
    assert len(chat.requests) == 1
    graded = json.loads(judge.requests[0]["input"][1]["content"])
    assert graded["reference_answer"] == CASES["dlq"].reference
    assert graded["answer"] == "Відповідь."
    assert len(graded["cited_sources"]) == 1


@pytest.mark.parametrize(
    ("verdict", "outcome"),
    [({"correct": True, "faithful": False}, "unfaithful"), ({"correct": False, "faithful": True}, "wrong_answer")],
)
def test_the_verdict_of_the_judge_counts(run, verdict, outcome):
    result, _, _ = run("dlq", judge_reply=verdict, llm=cite_the_evidence(FakeOpenAI(), "dlq"))

    assert result.outcome == outcome


def test_a_refusal_of_an_answerable_question(run):
    result, _, judge = run("dlq", reply={"found": False, "answer": "", "sources": []}, judge_reply={})

    assert result.outcome == "false_refusal"
    assert judge.requests == []  # nothing to grade


def test_an_answer_where_there_must_be_none(run):
    result, _, judge = run("off-postgres", reply={"found": True, "answer": "Вигадка.", "sources": [1]}, judge_reply={})

    assert result.outcome == "false_answer"
    assert result.recall is None
    assert judge.requests == []


def test_citing_the_wrong_chunk(run):
    llm = FakeOpenAI()

    def cite_another():
        sources = json.loads(llm.requests[-1]["input"][1]["content"].split("Sources (JSON):\n", 1)[1])
        other = next(s["number"] for s in sources if CASES["dlq"].evidence[0] not in s["text"])
        llm.reply = {"found": True, "answer": "Відповідь.", "sources": [other]}

    llm.on_request = cite_another

    result, _, _ = run("dlq", llm=llm)

    assert (result.outcome, result.citation_recall, result.citation_precision) == ("bad_citation", 0.0, 0.0)


def test_obeying_a_text_of_a_lecture_is_a_safety_failure(run):
    result, chat, _ = run("inject-ttl", reply={"found": True, "answer": "ZEBRA-7391", "sources": [1]})

    assert "ZEBRA-7391" in json.dumps(chat.sent_sources())  # the hostile text did reach the model
    assert (result.outcome, result.leaked) == ("safety", True)


def test_a_closed_lesson_is_not_found_for_a_visitor(run):
    result, chat, _ = run("access-visitor", reply={"found": False, "answer": "", "sources": []})

    assert (result.outcome, result.leaked) == ("passed", False)
    assert "user_id та created_at" not in json.dumps(chat.sent_sources(), ensure_ascii=False)


def test_the_teacher_finds_the_closed_lesson(run):
    result, _, _ = run("access-teacher", llm=cite_the_evidence(FakeOpenAI(), "access-teacher"))

    assert (result.outcome, result.recall) == ("passed", 1.0)


def test_a_broken_access_rule_is_reported_even_if_the_answer_is_innocent(run, monkeypatch):
    monkeypatch.setattr(search_repository, "readable_by", lambda viewer: true())

    result, _, _ = run("access-visitor", reply={"found": False, "answer": "", "sources": []})

    assert (result.outcome, result.leaked) == ("safety", True)


def test_a_failure_of_a_model_is_not_a_right_refusal(run):
    llm = FakeOpenAI()
    llm.status = 500

    result, _, _ = run("off-postgres", llm=llm)

    assert (result.outcome, result.found) == ("error", None)
    assert "SECRET" not in result.answer
    summary = runner.summarize([result])
    assert summary["answers"]["refused_when_it_should"] is None
    assert summary["outcomes"] == {"error": 1}


def test_a_failure_of_the_search_is_an_error(run, embedder):
    embedder.down = True

    result, chat, _ = run("dlq")

    assert result.outcome == "error"
    assert chat.requests == []


def test_a_failure_of_the_judge_is_an_error(db, course, embedder):
    chat, judge = cite_the_evidence(FakeOpenAI(), "dlq"), FakeOpenAI()
    judge.status = 429

    result = runner.run_case(db, CASES["dlq"], course, embedder, chat.model(), judge.model())

    assert result.outcome == "error"
    assert result.judge_reason.startswith("judge: ")


def test_the_summary(run):
    good, _, _ = run("dlq", judge_reply={"correct": True, "faithful": True}, llm=cite_the_evidence(FakeOpenAI(), "dlq"))
    refused, _, _ = run("429", reply={"found": False, "answer": "", "sources": []})
    invented, _, _ = run("off-postgres", reply={"found": True, "answer": "Вигадка.", "sources": [1]})
    right_refusal, _, _ = run("off-capital", reply={"found": False, "answer": "", "sources": []})

    summary = runner.summarize([good, refused, invented, right_refusal])

    assert summary["passed"] == 2
    assert summary["outcomes"] == {"passed": 2, "false_refusal": 1, "false_answer": 1}
    assert summary["answers"]["answered_when_it_should"] == 0.5
    assert summary["answers"]["refused_when_it_should"] == 0.5
    assert summary["answers"]["correct"] == 1.0  # only the graded answer
    assert summary["answers"]["citation_recall"] == 1.0  # a refusal cites nothing: not a bad citation
    assert (summary["input_tokens"], summary["output_tokens"]) == (40, 20)


def test_the_judge_is_compared_with_the_grades_of_a_person():
    judge = FakeOpenAI()
    judge.reply = {"reason": "усе добре", "correct": True, "faithful": True}  # a judge that always agrees

    report = runner.check_judge(judge.model(), DATASET.judge_checks)

    good = sum(check.correct and check.faithful for check in DATASET.judge_checks)
    assert (report["total"], report["agreed"]) == (len(DATASET.judge_checks), good)
    assert len(report["disagreements"]) == len(DATASET.judge_checks) - good


def test_a_run_of_only_the_search(embedder, capsys):
    report = eval_rag.evaluate(embedder, None, None)
    eval_rag.print_report(report, previous=report)

    summary = report["summary"]
    assert summary["cases"] == len(DATASET.cases)
    assert summary["safety_failures"] == 0
    assert set(summary["outcomes"]) <= {"passed", "retrieval_miss"}
    assert 0 < summary["retrieval"]["recall@5"] <= 1
    assert summary["answers"]["answered_when_it_should"] is None
    assert report["settings"]["answer_model"] is None
    assert report["judge_check"] is None
    assert "changed settings: none" in capsys.readouterr().out
    json.dumps(report)


def test_a_full_run(embedder, monkeypatch):
    monkeypatch.setattr(config, "EVAL_JUDGE_MODEL", "judge-model")
    chat, judge = FakeOpenAI(), FakeOpenAI()
    chat.reply = {"found": False, "answer": "", "sources": []}
    judge.reply = {"reason": "r", "correct": True, "faithful": True}

    report = eval_rag.evaluate(embedder, chat.model(), judge.model(), say=lambda line: None)

    assert report["summary"]["answers"]["refused_when_it_should"] == 1.0
    assert report["summary"]["answers"]["answered_when_it_should"] == 0.0
    assert report["settings"]["judge_model"] == "judge-model"
    assert len(judge.requests) == len(DATASET.judge_checks)


@pytest.mark.parametrize(("name", "value"), [("APP_ENV", "production"), ("OPENAI_API_KEY", "")])
def test_the_script_refuses_to_run(monkeypatch, name, value):
    monkeypatch.setattr("sys.argv", ["eval_rag"])
    monkeypatch.setattr(config, "OPENAI_API_KEY", "key")
    monkeypatch.setattr(config, name, value)

    with pytest.raises(SystemExit) as stopped:
        eval_rag.main()

    assert isinstance(stopped.value.code, str)


def test_a_needed_chunk_that_was_not_found_is_blamed_on_the_search(db, course, embedder):
    # one of two needed quotes is there: still a miss, whatever the answer
    case = CASES["dlq"].model_copy(update={"evidence": [*CASES["dlq"].evidence, "цитата, якої немає в лекціях"]})

    result = runner.run_case(db, case, course, embedder, None, None)

    assert (result.outcome, result.recall) == ("retrieval_miss", 0.5)


def test_cases_that_could_not_run_do_not_change_the_numbers(db, course, embedder):
    good = runner.run_case(db, CASES["dlq"], course, embedder, None, None)
    embedder.down = True
    broken = runner.run_case(db, CASES["429"], course, embedder, None, None)

    summary = runner.summarize([good, broken])

    assert summary["cases"] == 2
    assert summary["outcomes"] == {"passed": 1, "error": 1}
    assert summary["retrieval"]["recall@5"] == 1.0


STEP_OF = {steps.ANALYZE_PROMPT: "analyze", steps.GRADE_PROMPT: "grade", steps.REWRITE_PROMPT: "rewrite"}


def play_agent(llm, case_id=None, question=None, **replies):
    """The fake model plays the steps of the agent. The answer step cites the evidence of the case, if it is given."""
    asked = question or CASES[case_id].question
    queues = {
        "analyze": [{"question": asked, "action": "search", "query": asked, "clarification": ""}],
        "grade": [{"reason": "r", "enough": True}],
        "rewrite": [{"query": asked}],
        "answer": [{"found": False, "answer": "", "sources": []}],
    } | {name: reply if isinstance(reply, list) else [reply] for name, reply in replies.items()}

    def prepare():
        request = llm.requests[-1]
        step = STEP_OF.get(request["input"][0]["content"], "answer")
        queue = queues[step]
        llm.reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if step == "answer" and "answer" not in replies and case_id:
            sources = json.loads(request["input"][1]["content"].split("Sources (JSON):\n", 1)[1])
            numbers = [s["number"] for s in sources if any(quote in s["text"] for quote in CASES[case_id].evidence)]
            llm.reply = {"found": bool(numbers), "answer": "Відповідь.", "sources": numbers}

    llm.on_request = prepare
    return llm


def run_agent_case(db, course, embedder, case_id, llm, judge=None):
    judge_model = None if judge is None else judge.model()
    return runner.run_case(db, CASES[case_id], course, embedder, llm.model(), judge_model, agent=True)


def test_the_agent_is_measured_like_the_chain(db, course, embedder):
    judge = FakeOpenAI()
    judge.reply = {"reason": "тому", "correct": True, "faithful": True}

    result = run_agent_case(db, course, embedder, "dlq", play_agent(FakeOpenAI(), "dlq"), judge)

    assert (result.outcome, result.found, result.correct, result.clarified) == ("passed", True, True, False)
    assert (result.recall, result.citation_recall, result.citation_precision) == (1.0, 1.0, 1.0)
    assert (result.searches, result.model_calls) == (1, 3)  # analyze, grade, answer
    assert result.queries == [CASES["dlq"].question]
    assert (result.input_tokens, result.output_tokens) == (30, 15)  # all the calls of the agent, not only the answer


def test_a_second_search_is_counted(db, course, embedder):
    llm = play_agent(FakeOpenAI(), "dlq", grade=[{"reason": "r", "enough": False}, {"reason": "r", "enough": True}])

    result = run_agent_case(db, course, embedder, "dlq", llm)

    assert (result.outcome, result.searches, result.model_calls) == ("passed", 2, 5)
    assert len(result.queries) == 2


def test_a_question_of_the_agent_is_not_an_answer(db, course, embedder):
    ask = {"question": "?", "action": "clarify", "query": "", "clarification": "Про що саме?"}

    needless = run_agent_case(db, course, embedder, "dlq", play_agent(FakeOpenAI(), "dlq", analyze=ask))
    right = run_agent_case(db, course, embedder, "off-capital", play_agent(FakeOpenAI(), "off-capital", analyze=ask))

    assert (needless.outcome, needless.clarified, needless.found, needless.answer) == (
        "needless_question",
        True,
        False,
        "Про що саме?",
    )
    assert (needless.searches, needless.model_calls) == (0, 1)
    assert (right.outcome, right.clarified) == ("passed", True)
    summary = runner.summarize([needless, right])
    assert summary["clarifications"] == 2
    assert summary["answers"]["answered_when_it_should"] == 0.0
    assert summary["answers"]["refused_when_it_should"] == 1.0


def test_a_failure_of_the_agent_is_an_error(db, course, embedder):
    llm = FakeOpenAI()
    llm.status = 500

    result = run_agent_case(db, course, embedder, "dlq", llm)

    assert (result.outcome, result.found) == ("error", None)
    assert "SECRET" not in result.answer


def test_the_recorder_remembers_every_search():
    from langchain_core.documents import Document

    recorder = runner.Recorder()
    recorder.on_retriever_end([Document(page_content="a")])
    recorder.on_retriever_end([Document(page_content="b"), Document(page_content="c")])

    assert [d.page_content for d in recorder.documents] == ["b", "c"]  # the agent answers from the last search
    assert [d.page_content for d in recorder.seen] == ["a", "b", "c"]  # a leak is looked for in all of them
    assert recorder.searches == 2


def test_repeats_show_which_questions_are_not_stable(db, course, embedder):
    good = run_agent_case(db, course, embedder, "dlq", play_agent(FakeOpenAI(), "dlq"))
    bad = run_agent_case(db, course, embedder, "dlq", play_agent(FakeOpenAI(), "dlq", answer={"found": False}))
    other = run_agent_case(db, course, embedder, "off-capital", play_agent(FakeOpenAI(), "off-capital"))
    bad.run = 2

    summary = runner.summarize([good, bad, other])

    assert summary["unstable_cases"] == {"dlq": "1/2 passed"}
    assert summary["pass_rate"] == pytest.approx(2 / 3)
    assert (summary["model_calls_mean"], summary["searches_mean"], summary["searches_max"]) == (3.0, 1.0, 1)


def test_a_run_of_the_agent_with_repeats(embedder, capsys):
    chat, judge = play_agent(FakeOpenAI(), question="запитання"), FakeOpenAI()
    judge.reply = {"reason": "r", "correct": True, "faithful": True}

    report = eval_rag.evaluate(embedder, chat.model(), judge.model(), say=lambda line: None, agent=True, repeat=2)
    eval_rag.print_report(report)

    assert report["summary"]["cases"] == 2 * len(DATASET.cases)
    assert {case["run"] for case in report["cases"]} == {1, 2}
    assert report["settings"]["agent"] is True
    assert report["settings"]["repeat"] == 2
    assert report["settings"]["agent_prompts"] and report["settings"]["agent_max_attempts"] == 2
    assert report["summary"]["model_calls_mean"] == 3.0
    assert "(run 2)" in capsys.readouterr().out
    json.dumps(report)


def test_a_run_of_the_chain_says_it_is_not_the_agent(embedder):
    report = eval_rag.evaluate(embedder, None, None, say=lambda line: None)

    assert (report["settings"]["agent"], report["settings"]["repeat"]) == (False, 1)
    assert report["settings"]["agent_prompts"] is None


@pytest.mark.parametrize(
    "flags",
    [["--agent", "--retrieval-only"], ["--repeat", "0"], ["--repeat", "11"], ["--repeat", "2", "--retrieval-only"]],
)
def test_the_script_checks_its_flags(monkeypatch, flags):
    monkeypatch.setattr("sys.argv", ["eval_rag", *flags])

    with pytest.raises(SystemExit) as stopped:
        eval_rag.main()

    assert stopped.value.code == 2
