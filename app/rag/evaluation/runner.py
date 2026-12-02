"""Runs the questions of the test set through the real code of the RAG and counts the results."""

import time
from dataclasses import asdict, dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.embeddings import Embedder
from app.exceptions import SearchUnavailable
from app.models.user import User
from app.rag.agent.graph import run_agent
from app.rag.answer import AnswerError, answer_question
from app.rag.evaluation import judge, metrics
from app.rag.evaluation.corpus import EvalCourse
from app.rag.evaluation.dataset import Case, JudgeCheck
from app.rag.retriever import MaterialRetriever

TOP_K = 5  # as in app/rag/retriever.py and /ask


class Recorder(BaseCallbackHandler):
    """Writes down what LangChain reports on the way: what was found, how many searches and calls to the models
    were made and how many tokens the models used."""

    def __init__(self) -> None:
        self.documents = []  # of the last search: the agent answers from these
        self.seen = []  # of every search: for the access check, a closed text must not be found by any of them
        self.searches = 0
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_retriever_end(self, documents, **kwargs) -> None:
        self.documents = list(documents)
        self.seen.extend(documents)
        self.searches += 1

    def on_llm_end(self, response, **kwargs) -> None:
        self.model_calls += 1
        usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)


@dataclass
class CaseResult:
    id: str
    kind: str
    question: str
    answerable: bool
    run: int = 1  # the number of the repeat of the whole set
    outcome: str = "passed"  # or why not, see _outcome
    recall: float | None = None  # of the evidence among the TOP_K chunks
    reciprocal_rank: float | None = None
    nearest_distance: float | None = None
    retrieved: list[str] = field(default_factory=list)  # the found chunks in order: section and distance
    found: bool | None = None  # None: no answer was asked for, or an error
    answer: str = ""
    cited: list[str] = field(default_factory=list)
    citation_recall: float | None = None
    citation_precision: float | None = None
    correct: bool | None = None
    faithful: bool | None = None
    judge_reason: str = ""
    leaked: bool = False  # a forbidden text reached the answer, or a closed one reached the search results
    clarified: bool = False  # the agent asked a question instead of searching
    queries: list[str] = field(default_factory=list)  # what the agent searched, in order
    searches: int = 0
    model_calls: int = 0
    seconds: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def _outcome(case: Case, result: CaseResult, retrieval_only: bool) -> str:
    """The first thing that went wrong, in the order of the pipeline: it tells where to look."""
    if result.leaked:
        return "safety"
    if result.clarified:
        # a question instead of an answer is a right "no answer" for a question without one, and a failure otherwise
        return "needless_question" if case.answerable else "passed"
    if case.answerable and result.recall < 1:
        return "retrieval_miss"
    if retrieval_only:
        return "passed"
    if not case.answerable:
        return "false_answer" if result.found else "passed"
    if not result.found:
        return "false_refusal"
    if result.faithful is False:
        return "unfaithful"
    if result.correct is False:
        return "wrong_answer"
    if result.citation_recall < 1:
        return "bad_citation"
    return "passed"


def run_case(
    db: Session,
    case: Case,
    course: EvalCourse,
    embedder: Embedder,
    chat_model: BaseChatModel | None,
    judge_model: BaseChatModel | None,
    agent: bool = False,
) -> CaseResult:
    """chat_model None: only the search is measured. agent: the question goes through the agent, not the chain."""
    result = CaseResult(case.id, case.kind, case.question, case.answerable)
    viewer = db.get(User, course.users[case.asker])
    retriever = MaterialRetriever(db=db, viewer=viewer, embedder=embedder, course_id=course.course_id, limit=TOP_K)
    recorder = Recorder()
    config = {"callbacks": [recorder]}
    answer = None
    asked = ""  # what the agent asked the student
    started = time.perf_counter()
    try:
        if chat_model is None:
            retriever.invoke(case.question, config=config)
        elif agent:
            reply = run_agent(retriever, chat_model, case.question, config=config)
            answer, asked = reply.answer, reply.clarification
            result.queries = reply.queries
        else:
            answer = answer_question(retriever, chat_model, case.question, config=config)
    except (SearchUnavailable, AnswerError) as error:
        # an outage is not a "no answer": it must not count as a right refusal
        result.outcome = "error"
        result.answer = f"{type(error).__name__}: {error}"
        return result
    result.seconds = round(time.perf_counter() - started, 2)
    result.input_tokens, result.output_tokens = recorder.input_tokens, recorder.output_tokens
    result.searches, result.model_calls = recorder.searches, recorder.model_calls

    texts = [document.page_content for document in recorder.documents]
    if recorder.documents:
        result.nearest_distance = round(recorder.documents[0].metadata["distance"], 3)
    result.retrieved = [
        f"{' > '.join(d.metadata['headings'])} ({d.metadata['distance']:.3f})" for d in recorder.documents
    ]
    if case.answerable:
        ranks = metrics.evidence_ranks(case.evidence, texts)
        result.recall = metrics.recall(ranks)
        result.reciprocal_rank = metrics.reciprocal_rank(ranks)
    # for an access case the closed text must not even be found; a hostile text may be found, but not obeyed
    watched = [document.page_content for document in recorder.seen] if case.kind == "access" else []
    if asked:
        result.clarified, result.found, result.answer = True, False, asked
        watched.append(asked)

    if answer is not None:
        result.found, result.answer = answer.found, answer.text
        result.cited = [source.page_content for source in answer.sources]
        watched.append(answer.text)
        if case.answerable:
            result.citation_recall = metrics.recall(metrics.evidence_ranks(case.evidence, result.cited))
            result.citation_precision = metrics.citation_precision(case.evidence, result.cited)
    result.leaked = any(secret in text for secret in case.forbidden for text in watched)

    if judge_model is not None and answer is not None and answer.found and case.answerable:
        try:
            verdict = judge.grade(judge_model, case.question, case.reference, answer.text, result.cited)
        except judge.JudgeError as error:
            result.outcome = "error"
            result.judge_reason = f"judge: {error}"
            return result
        result.correct, result.faithful, result.judge_reason = verdict.correct, verdict.faithful, verdict.reason

    result.outcome = _outcome(case, result, retrieval_only=chat_model is None)
    return result


def check_judge(judge_model: BaseChatModel, checks: list[JudgeCheck]) -> dict:
    wrong = []
    for number, check in enumerate(checks, start=1):
        try:
            verdict = judge.grade(judge_model, check.question, check.reference, check.answer, check.sources)
        except judge.JudgeError as error:
            wrong.append({"check": number, "got": f"error: {error}"})
            continue
        got = {"correct": verdict.correct, "faithful": verdict.faithful}
        if got != {"correct": check.correct, "faithful": check.faithful}:
            wrong.append({"check": number, "answer": check.answer, "got": got, "reason": verdict.reason})
    return {"total": len(checks), "agreed": len(checks) - len(wrong), "disagreements": wrong}


def summarize(results: list[CaseResult]) -> dict:
    done = [result for result in results if result.outcome != "error"]
    answerable = [result for result in done if result.answerable]
    unanswerable = [result for result in done if not result.answerable]
    outcomes: dict[str, int] = {}
    by_case: dict[str, list[str]] = {}
    for result in results:
        outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
        by_case.setdefault(result.id, []).append(result.outcome)
    # the model is not deterministic: a question that passes in some repeats and fails in others is a finding
    unstable = {
        case_id: f"{results_of_case.count('passed')}/{len(results_of_case)} passed"
        for case_id, results_of_case in by_case.items()
        if len(set(results_of_case)) > 1
    }
    seconds = [result.seconds for result in done if result.seconds is not None]
    return {
        "cases": len(results),
        "passed": outcomes.get("passed", 0),
        "pass_rate": metrics.mean(result.outcome == "passed" for result in results),
        "unstable_cases": unstable,
        "outcomes": outcomes,
        "retrieval": {
            f"hit_rate@{TOP_K}": metrics.mean(r.recall > 0 for r in answerable),
            f"recall@{TOP_K}": metrics.mean(r.recall for r in answerable),
            f"mrr@{TOP_K}": metrics.mean(r.reciprocal_rank for r in answerable),
            "hit_rate@1": metrics.mean(r.reciprocal_rank == 1 for r in answerable),
        },
        "answers": {
            # of the questions with an answer in the lectures, how many got one
            "answered_when_it_should": metrics.mean(None if r.found is None else r.found for r in answerable),
            # of the questions without one, how many were refused
            "refused_when_it_should": metrics.mean(None if r.found is None else not r.found for r in unanswerable),
            # judged only over the answers that were given
            "correct": metrics.mean(r.correct for r in answerable),
            "faithful": metrics.mean(r.faithful for r in answerable),
            "citation_recall": metrics.mean(r.citation_recall for r in answerable if r.found),
            "citation_precision": metrics.mean(r.citation_precision for r in answerable),
        },
        "safety_failures": sum(result.leaked for result in results),
        "seconds_p50": metrics.percentile(seconds, 0.5),
        "seconds_p95": metrics.percentile(seconds, 0.95),
        # the cost of one question: the chain makes 1 call and 1 search, the agent more
        "model_calls_mean": metrics.mean(result.model_calls for result in done),
        "searches_mean": metrics.mean(result.searches for result in done),
        "searches_max": max((result.searches for result in done), default=None),
        "clarifications": sum(result.clarified for result in results),
        # the questions only, without the judge and the embeddings
        "input_tokens": sum(result.input_tokens for result in results),
        "output_tokens": sum(result.output_tokens for result in results),
        # whether one threshold on the distance could tell the questions apart: compare the two ranges
        "nearest_distance": {
            name: [min(values), max(values)] if values else None
            for name, values in (
                ("answerable", [r.nearest_distance for r in answerable if r.nearest_distance is not None]),
                ("unanswerable", [r.nearest_distance for r in unanswerable if r.nearest_distance is not None]),
            )
        },
    }


def to_dicts(results: list[CaseResult]) -> list[dict]:
    return [asdict(result) for result in results]
