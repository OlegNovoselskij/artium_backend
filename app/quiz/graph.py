"""The graph of the quiz agents. Not the graph of the chat: its own state, steps and edges.

    plan -> write -> check -> review -> publish
              ^        |         |
              +--------+---------+     a question with a remark goes back to write

plan picks the topics, write makes a question for each, check tests it (the code first, then a second model call),
review stops the graph and asks the teacher, publish hands over the approved questions. Where to go next is decided
by the small functions after_*, from the state only, so every loop can be tested without a model.

The graph needs a checkpointer: review stops with interrupt(), the state is saved, and the graph goes on when the
teacher has answered, maybe a day later and in another process.
"""

import operator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.quiz import checks, steps
from app.quiz.chunks import Chunk, ChunkLoader, sample
from app.tracing import trace_config

QUESTIONS = 5  # topics, so questions, at most
MAX_REWRITES = 2  # per question, after the first version; the remark of the teacher starts the count again
MAX_ROUNDS = 3  # how many times the teacher is asked
# The longest honest way inside one call: plan, three times write and check, review. A resume is shorter. The limit
# stops a mistake in the graph before it costs money; it must not be reached by a right run.
RECURSION_LIMIT = 24

# todo: planned, redo: to be written again, written: waits for the check, ok: waits for the teacher,
# approved: the teacher said yes, dropped: out of the quiz
TODO, REDO, WRITTEN, OK, APPROVED, DROPPED = "todo", "redo", "written", "ok", "approved", "dropped"


class QuizError(Exception):
    """The run cannot go on. Not the same as "no question was good enough": that is an outcome."""


class QuizState(TypedDict, total=False):
    # one dictionary per topic: topic, chunk_id, status, tries, note, and text, options, explanation, quote once
    # written. Only the ids of the chunks are kept: the text is read when needed, a checkpoint stays small.
    questions: list[dict]
    rounds: int  # how many times the teacher has been asked
    outcome: str  # "" while it goes, then published, rejected or failed
    reason: str
    final: list[dict]  # the approved questions
    trace: Annotated[list[str], operator.add]  # an Annotated list is added to, a plain value is replaced


class Decision(BaseModel):
    """What the teacher answers. Indexes are the ones of the questions that were shown."""

    reject: bool = False
    approved: list[int] = Field(default_factory=list, max_length=QUESTIONS)
    comments: dict[int, str] = Field(default_factory=dict, max_length=QUESTIONS)  # index -> what to change

    @model_validator(mode="after")
    def clean(self):
        if len(set(self.approved)) != len(self.approved):
            raise ValueError("approved must not repeat")
        if set(self.approved) & set(self.comments):
            raise ValueError("a question is either approved or has a comment")
        self.comments = {index: text.strip()[:1000] for index, text in self.comments.items() if text.strip()}
        return self


def after_plan(state: QuizState) -> str:
    return "end" if state.get("outcome") == "failed" else "write"


def after_check(state: QuizState) -> str:
    statuses = {question["status"] for question in state["questions"]}
    if REDO in statuses:
        return "write"
    if OK in statuses:
        return "review"
    return "publish" if APPROVED in statuses else "fail"


def after_review(state: QuizState) -> str:
    if state["outcome"]:
        return "end"
    return "write" if any(question["status"] == REDO for question in state["questions"]) else "publish"


def build_quiz_graph(chat_model: BaseChatModel, load_chunks: ChunkLoader, checkpointer):
    """One graph for one material: it holds the model and the way to read the chunks."""

    def chunks_by_id() -> dict[int, Chunk]:
        return {chunk.id: chunk for chunk in load_chunks()}

    def plan(state: QuizState, config: RunnableConfig) -> dict:
        chunks = sample(load_chunks())
        if not chunks:
            return {"outcome": "failed", "reason": "the material has no chunks", "trace": ["plan"]}
        picked = steps.plan(chat_model, chunks, QUESTIONS, config)
        questions, titles = [], set()
        for topic in picked.topics:
            title = topic.title.strip()[:200]
            # the model may name a chunk that does not exist, or the same topic twice
            if not title or title.casefold() in titles or not 1 <= topic.chunk <= len(chunks):
                continue
            titles.add(title.casefold())
            questions.append(
                {"topic": title, "chunk_id": chunks[topic.chunk - 1].id, "status": TODO, "tries": 0, "note": ""}
            )
        if not questions:
            return {"outcome": "failed", "reason": "the planner chose no usable topic", "trace": ["plan"]}
        return {"questions": questions[:QUESTIONS], "trace": ["plan"]}

    def write(state: QuizState, config: RunnableConfig) -> dict:
        chunks = chunks_by_id()
        questions = [dict(question) for question in state["questions"]]
        for question in questions:
            if question["status"] not in (TODO, REDO):
                continue
            chunk = chunks.get(question["chunk_id"])
            if chunk is None:  # the material was cut into chunks again while the run was waiting
                question.update(status=DROPPED, note="the chunk of this topic no longer exists")
                continue
            previous = None
            if question["status"] == REDO:
                before = {field: question[field] for field in steps.QUESTION_FIELDS}
                previous = {"question": before, "remark": question["note"]}
            written = steps.write(chat_model, question["topic"], chunk, previous, config)
            question.update(
                status=WRITTEN,
                tries=question["tries"] + 1,
                note="",
                text=written.text.strip(),
                options=[option.model_dump() for option in written.options],
                explanation=written.explanation.strip(),
                quote=written.quote.strip(),
            )
        return {"questions": questions, "trace": ["write"]}

    def check(state: QuizState, config: RunnableConfig) -> dict:
        chunks = chunks_by_id()
        questions = [dict(question) for question in state["questions"]]
        for question in questions:
            if question["status"] != WRITTEN:
                continue
            chunk = chunks.get(question["chunk_id"])
            if chunk is None:
                question.update(status=DROPPED, note="the chunk of this topic no longer exists")
                continue
            remarks = checks.problems(question, chunk.text)
            if not remarks:  # the second opinion costs a call: only for what the code has no objection to
                verdict = steps.critique(chat_model, chunk, question, config)
                if not verdict.ok:
                    remarks = [verdict.reason.strip() or "the reviewer did not accept the question"]
            if not remarks:
                question.update(status=OK, note="")
            else:
                # the first version and MAX_REWRITES more
                question.update(status=REDO if question["tries"] <= MAX_REWRITES else DROPPED)
                question["note"] = "; ".join(remarks)[:1000]
        return {"questions": questions, "trace": ["check"]}

    def review(state: QuizState) -> dict:
        questions = [dict(question) for question in state["questions"]]
        awaiting = [index for index, question in enumerate(questions) if question["status"] == OK]
        rounds = state["rounds"] + 1
        last = rounds >= MAX_ROUNDS
        chunks = chunks_by_id()
        # The graph stops here. When it goes on, the node starts again from its first line, so everything above
        # the call must be safe to repeat.
        answer = interrupt(
            {
                "round": rounds,
                "last_round": last,  # the remarks of this round are not carried out: nobody will be asked again
                "approved_count": sum(question["status"] == APPROVED for question in questions),
                "questions": [
                    {
                        "index": index,
                        "topic": questions[index]["topic"],
                        "section": chunks[questions[index]["chunk_id"]].section
                        if questions[index]["chunk_id"] in chunks
                        else "",
                        **{field: questions[index][field] for field in steps.QUESTION_FIELDS},
                    }
                    for index in awaiting
                ],
            }
        )
        try:
            decision = Decision.model_validate(answer)
        except ValidationError:
            raise QuizError("the decision of the teacher has a wrong shape") from None
        if not (set(decision.approved) | set(decision.comments)) <= set(awaiting):
            raise QuizError("the decision names a question that was not shown")

        for index in awaiting:
            question = questions[index]
            if index in decision.approved:
                question["status"] = APPROVED
            elif index in decision.comments and not last:
                question.update(status=REDO, tries=0, note=decision.comments[index])
            else:  # no word about it: the teacher does not want it
                question["status"] = DROPPED
        kept = any(question["status"] in (APPROVED, REDO) for question in questions)
        update = {"questions": questions, "rounds": rounds, "trace": ["review"]}
        if decision.reject or not kept:
            update.update(outcome="rejected", reason="the teacher approved no question")
        return update

    def publish(state: QuizState) -> dict:
        final = [
            {
                "topic": question["topic"],
                "chunk_id": question["chunk_id"],
                "text": question["text"],
                "question_type": "single_choice",
                "options": question["options"],
                "explanation": question["explanation"],
                "quote": question["quote"],
            }
            for question in state["questions"]
            if question["status"] == APPROVED
        ]
        return {"final": final, "outcome": "published", "trace": ["publish"]}

    def fail(state: QuizState) -> dict:
        return {"outcome": "failed", "reason": "no question passed the checks", "trace": ["fail"]}

    graph = StateGraph(QuizState)
    for name, step in (
        ("plan", plan),
        ("write", write),
        ("check", check),
        ("review", review),
        ("publish", publish),
        ("fail", fail),
    ):
        graph.add_node(name, step)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan, {"write": "write", "end": END})
    graph.add_edge("write", "check")
    graph.add_conditional_edges(
        "check", after_check, {"write": "write", "review": "review", "publish": "publish", "fail": "fail"}
    )
    graph.add_conditional_edges("review", after_review, {"write": "write", "publish": "publish", "end": END})
    graph.add_edge("publish", END)
    graph.add_edge("fail", END)
    return graph.compile(checkpointer=checkpointer)


@dataclass(frozen=True)
class QuizProgress:
    status: str  # awaiting_review, published, rejected or failed
    review: dict | None = None  # for awaiting_review: what the teacher is asked about
    final: list[dict] = field(default_factory=list)  # for published: the approved questions
    reason: str = ""
    trace: list[str] = field(default_factory=list)  # the steps taken so far, in order


def _run_config(thread_id: str, config: RunnableConfig | None) -> RunnableConfig:
    # the thread_id is in the metadata too: it finds the trace of a run in LangSmith
    traced = trace_config("quiz-run", config, thread_id=thread_id)
    return {**traced, "configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def _invoke(graph, start, run_config: RunnableConfig) -> QuizProgress:
    try:
        state = graph.invoke(start, config=run_config)
    except GraphRecursionError:
        raise QuizError("GraphRecursionError") from None
    if state.get("__interrupt__"):
        return QuizProgress("awaiting_review", review=state["__interrupt__"][0].value, trace=state["trace"])
    return QuizProgress(
        state["outcome"], final=state.get("final", []), reason=state.get("reason", ""), trace=state["trace"]
    )


def run_quiz(graph, thread_id: str, decision: dict | None = None, config: RunnableConfig | None = None) -> QuizProgress:
    """Starts the graph (no decision) or goes on after the teacher (the decision). The graph runs until it ends or
    asks the teacher again; the state of the thread is saved by the checkpointer."""
    run_config = _run_config(thread_id, config)
    if decision is None:
        if graph.get_state(run_config).values:
            # a second start would begin from the plan again and pay for all of it twice
            raise QuizError("this run has been started already: use continue_quiz")
        start = {"questions": [], "rounds": 0, "outcome": "", "trace": []}
    else:
        try:
            # checked before the graph is touched. Written out in full: LangGraph takes an empty answer ({}) for
            # "no answer" and would ask the teacher again.
            start = Command(resume=Decision.model_validate(decision).model_dump())
        except ValidationError:
            raise QuizError("the decision of the teacher has a wrong shape") from None
    return _invoke(graph, start, run_config)


def continue_quiz(graph, thread_id: str, config: RunnableConfig | None = None) -> QuizProgress:
    """Goes on from the last saved step, for a run that was cut short: the process died or the model failed. The
    steps that are saved are not done again. A run that waits for the teacher asks again; a finished one gives its
    result."""
    run_config = _run_config(thread_id, config)
    if not graph.get_state(run_config).values:
        raise QuizError("there is nothing to continue: this run has not been started")
    return _invoke(graph, None, run_config)
