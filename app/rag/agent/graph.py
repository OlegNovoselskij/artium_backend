"""The graph of the agent.

    analyze -> search -> grade -> answer -> check
                 ^         |
                 +-rewrite-+        analyze -> clarify (the question is too vague to search)

The state is one dictionary that every step reads and adds to. A step is a function; where to go next is decided
by the small functions after_analyze and after_grade, from the state only, so the loop can be tested without a model.
"""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from app.rag import answer as answers
from app.rag.agent import steps
from app.rag.answer import Answer, AnswerError, ModelAnswer
from app.rag.retriever import MaterialRetriever
from app.schemas.search import SearchRequest
from app.tracing import trace_config

MAX_ATTEMPTS = 2  # searches per question
# The longest honest way is analyze, then twice search and grade with a rewrite between, then answer and check: 8
# steps. The limit stops a mistake in the graph before it costs money; it must not be reached by a right run.
RECURSION_LIMIT = 12


class AgentState(TypedDict, total=False):
    question: str  # the last message of the student, as it was written
    history: list[dict[str, str]]  # the conversation before it
    standalone: str  # the same question understandable without the history: this one is searched and answered
    query: str  # what is searched now
    tried: Annotated[list[str], operator.add]  # an Annotated list is added to, a plain value is replaced
    attempts: int
    documents: list[Document]  # of the last search
    enough: bool
    clarification: str
    draft: ModelAnswer  # what the model said, before the check
    answer: Answer
    trace: Annotated[list[str], operator.add]  # the steps taken, in order
    found: Annotated[list[list[str]], operator.add]  # for every search: the sections found, nearest first
    verdicts: Annotated[list[str], operator.add]  # for every grade: what it decided and why


def after_analyze(state: AgentState) -> str:
    return "clarify" if state["clarification"] else "search"


def after_grade(state: AgentState, max_attempts: int) -> str:
    # Nothing was found at all: there is nothing the user may read, another phrase cannot change that. At the limit
    # the model answers anyway: it has its own rule to say "not found", and the grade is only a hint to try again.
    if state["enough"] or not state["documents"] or state["attempts"] >= max_attempts:
        return "answer"
    return "rewrite"


def build_agent(
    retriever: MaterialRetriever, chat_model: BaseChatModel, max_attempts: int = MAX_ATTEMPTS, checkpointer=None
):
    """One graph for one request: it holds the retriever, which knows who asks."""

    def release() -> None:
        """The model takes seconds: no transaction and no connection may be held meanwhile. Two places need it: the
        start (the caller may have an open transaction) and the search, the only step that reads the database."""
        retriever.db.rollback()

    def analyze(state: AgentState, config: RunnableConfig) -> dict:
        release()
        decision = steps.analyze(chat_model, state["question"], state["history"], config)
        clarification = decision.clarification.strip()[: steps.MAX_CLARIFICATION_LENGTH]
        if decision.action != "clarify":
            clarification = ""  # a model that wants to search and asks a question: search
        standalone = steps.clean_query(decision.question, state["question"])
        return {
            "standalone": standalone,
            "query": steps.clean_query(decision.query, standalone),
            "clarification": clarification,
            "trace": ["analyze"],
        }

    def clarify(state: AgentState) -> dict:
        return {"trace": ["clarify"]}  # the question for the student is already in the state

    def search(state: AgentState, config: RunnableConfig) -> dict:
        documents = retriever.invoke(state["query"], config=config)
        release()
        return {
            "documents": documents,
            "attempts": state["attempts"] + 1,
            "tried": [state["query"]],
            "found": [[f"{steps.section_label(d)} ({d.metadata['distance']:.3f})" for d in documents]],
            "trace": ["search"],
        }

    def grade(state: AgentState, config: RunnableConfig) -> dict:
        if not state["documents"]:
            # nothing to read: no reason to pay for a call
            return {"enough": False, "verdicts": ["nothing was found"], "trace": ["grade"]}
        verdict = steps.grade(chat_model, state["standalone"], state["documents"], config)
        label = "enough" if verdict.enough else "not enough"
        return {"enough": verdict.enough, "verdicts": [f"{label}: {verdict.reason}"], "trace": ["grade"]}

    def rewrite(state: AgentState, config: RunnableConfig) -> dict:
        new = steps.rewrite(chat_model, state["standalone"], state["tried"], state["documents"], config)
        return {"query": steps.clean_query(new.query, state["standalone"]), "trace": ["rewrite"]}

    def answer(state: AgentState, config: RunnableConfig) -> dict:
        if not state["documents"]:
            return {"draft": ModelAnswer(found=False, answer="", sources=[]), "trace": ["answer"]}
        draft = answers.ask_model(state["documents"], chat_model, state["standalone"], config)
        return {"draft": draft, "trace": ["answer"]}

    def check(state: AgentState) -> dict:
        return {"answer": answers.verify_answer(state["draft"], state["documents"]), "trace": ["check"]}

    graph = StateGraph(AgentState)
    for name, step in (
        ("analyze", analyze),
        ("clarify", clarify),
        ("search", search),
        ("grade", grade),
        ("rewrite", rewrite),
        ("answer", answer),
        ("check", check),
    ):
        graph.add_node(name, step)
    graph.add_edge(START, "analyze")
    graph.add_conditional_edges("analyze", after_analyze, {"clarify": "clarify", "search": "search"})
    graph.add_edge("clarify", END)
    graph.add_edge("search", "grade")
    graph.add_conditional_edges(
        "grade", lambda state: after_grade(state, max_attempts), {"answer": "answer", "rewrite": "rewrite"}
    )
    graph.add_edge("rewrite", "search")
    graph.add_edge("answer", "check")
    graph.add_edge("check", END)
    return graph.compile(checkpointer=checkpointer)


@dataclass(frozen=True)
class AgentResult:
    answer: Answer | None  # None: the agent asked a question instead
    clarification: str
    trace: list[str]
    queries: list[str]  # what was searched, in order
    found: list[list[str]]  # for every search: the sections it found
    verdicts: list[str]  # for every grade: the decision and the reason


def run_agent(
    retriever: MaterialRetriever,
    chat_model: BaseChatModel,
    question: str,
    config: RunnableConfig | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    history: list[dict[str, str]] | None = None,
) -> AgentResult:
    question = SearchRequest(query=question).query  # the same limits and trimming as for the search
    start = {
        "question": question,
        "history": history or [],
        "attempts": 0,
        "tried": [],
        "documents": [],
        "trace": [],
        "found": [],
        "verdicts": [],
    }
    agent = build_agent(retriever, chat_model, max_attempts)
    try:
        state = agent.invoke(start, config={**trace_config("chat-agent", config), "recursion_limit": RECURSION_LIMIT})
    except GraphRecursionError:
        raise AnswerError("GraphRecursionError") from None
    if state["clarification"]:
        return AgentResult(None, state["clarification"], state["trace"], state["tried"], [], [])
    return AgentResult(state["answer"], "", state["trace"], state["tried"], state["found"], state["verdicts"])
