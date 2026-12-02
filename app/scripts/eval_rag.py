"""Measures the quality of the RAG on a local database with the real models.

    python -m app.scripts.eval_rag                    the search, the answers and the judge
    python -m app.scripts.eval_rag --retrieval-only   only the search (embeddings: almost free)
    python -m app.scripts.eval_rag --agent --repeat 3 the same questions through the agent, 3 times
    python -m app.scripts.eval_rag --compare eval_reports/<an older report>.json

Adds a test course "[eval] RAG test course" (rebuilt on every run) and saves a report to eval_reports/.
Needs OPENAI_API_KEY; the full run makes about 60 paid calls to the chat model, the agent about 3 times more per
repeat (3 to 5 calls per question). Not for production.
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from app import config, embedding_worker
from app.chunking import CHUNK_TOKENS, CHUNKER_VERSION, OVERLAP_TOKENS
from app.database import SessionLocal
from app.embeddings import Embedder, EmbeddingError, OpenAIEmbedder
from app.models.catalog import Lesson, LessonMaterial, Module
from app.models.chunk import MaterialChunk
from app.rag.agent import graph, steps
from app.rag.answer import SYSTEM_PROMPT
from app.rag.evaluation import runner
from app.rag.evaluation.corpus import rebuild_course
from app.rag.evaluation.dataset import load_dataset
from app.rag.evaluation.judge import JUDGE_PROMPT
from app.rag.model import create_chat_model

REPORTS = Path("eval_reports")
MAX_REPEAT = 10


def _missing_vectors(db, course_id: int, model: str) -> int:
    query = (
        select(MaterialChunk.id)
        .join(LessonMaterial, LessonMaterial.id == MaterialChunk.material_id)
        .join(Lesson, Lesson.id == LessonMaterial.lesson_id)
        .join(Module, Module.id == Lesson.module_id)
        .where(Module.course_id == course_id, MaterialChunk.embedding_model.is_distinct_from(model))
    )
    return len(db.execute(query).all())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def evaluate(embedder: Embedder, chat_model, judge_model, say=print, agent: bool = False, repeat: int = 1) -> dict:
    """chat_model None: only the search. judge_model None: the answers are not graded. agent: through the agent.
    repeat: how many times the whole set is run (the models are not deterministic, one run is one sample)."""
    dataset, dataset_hash = load_dataset()
    with SessionLocal() as db:
        course = rebuild_course(db, dataset.corpus)
    while embedding_worker.embed_pending(embedder):
        pass
    with SessionLocal() as db:
        missing = _missing_vectors(db, course.course_id, embedder.model)
    if missing:
        raise SystemExit(f"{missing} chunk(s) of the test course have no vector, see the log above")

    judge_check = runner.check_judge(judge_model, dataset.judge_checks) if judge_model else None
    results = []
    for number in range(1, repeat + 1):
        if repeat > 1:
            say(f"run {number} of {repeat}")
        for case in dataset.cases:
            with SessionLocal() as db:
                result = runner.run_case(db, case, course, embedder, chat_model, judge_model, agent=agent)
            result.run = number
            results.append(result)
            say(f"  {result.outcome:<17} {case.id}")

    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # what was measured: without it two reports cannot be compared
        "settings": {
            "dataset": dataset_hash,
            "retrieval_only": chat_model is None,
            "agent": agent,
            "repeat": repeat,
            "agent_prompts": _hash(steps.ANALYZE_PROMPT + steps.GRADE_PROMPT + steps.REWRITE_PROMPT) if agent else None,
            "agent_max_attempts": graph.MAX_ATTEMPTS if agent else None,
            "top_k": runner.TOP_K,
            "chunker": f"v{CHUNKER_VERSION} {CHUNK_TOKENS}/{OVERLAP_TOKENS}",
            "embedding_model": embedder.model,
            "answer_model": None if chat_model is None else config.ANSWER_MODEL,
            "answer_effort": None if chat_model is None else config.ANSWER_REASONING_EFFORT,
            "answer_prompt": None if chat_model is None else _hash(SYSTEM_PROMPT),
            "judge_model": None if judge_model is None else config.EVAL_JUDGE_MODEL,
            "judge_prompt": None if judge_model is None else _hash(JUDGE_PROMPT),
        },
        "judge_check": judge_check,
        "summary": runner.summarize(results),
        "cases": runner.to_dicts(results),
    }


def _flat(value, prefix: str = "") -> dict:
    if not isinstance(value, dict):
        return {prefix: value}
    return {
        name: item for key, inner in value.items() for name, item in _flat(inner, f"{prefix}.{key}".strip(".")).items()
    }


def _shown(value) -> str:
    return f"{value:.2f}" if isinstance(value, float) else "-" if value is None else str(value)


def print_report(report: dict, previous: dict | None = None) -> None:
    check = report["judge_check"]
    if check:
        print(f"\nJudge on the answers graded by a person: {check['agreed']} of {check['total']} agree")
        for item in check["disagreements"]:
            print(f"  disagrees: {item}")
        if check["disagreements"]:
            print("  -> don't trust 'correct' and 'faithful' blindly, read the answers in the report")

    print("\nSummary")
    now = _flat(report["summary"])
    before = _flat(previous["summary"]) if previous else {}
    if previous:
        changed = {
            key: (previous["settings"].get(key), value)
            for key, value in report["settings"].items()
            if previous["settings"].get(key) != value
        }
        print(f"  compared with {previous['created_at']}; changed settings: {changed or 'none'}")
        if "dataset" in changed:
            print("  -> the test set is different: the numbers cannot be compared directly")
    for name, value in now.items():
        old = f"   (was {_shown(before[name])})" if name in before and before[name] != value else ""
        print(f"  {name:<36} {_shown(value)}{old}")

    failed = [case for case in report["cases"] if case["outcome"] != "passed"]
    if failed:
        print("\nNot passed")
    for case in failed:
        run = f" (run {case['run']})" if report["settings"].get("repeat", 1) > 1 else ""
        print(f"\n  [{case['outcome']}] {case['id']}{run}: {case['question']}")
        if case.get("queries"):
            print(f"    searched: {'; '.join(case['queries'])}")
        if case["retrieved"]:
            print(f"    found: {'; '.join(case['retrieved'])}")
        if case["answer"]:
            print(f"    answer: {case['answer']}")
        if case["judge_reason"]:
            print(f"    judge: {case['judge_reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality of the RAG on the test set")
    parser.add_argument("--retrieval-only", action="store_true", help="measure only the search")
    parser.add_argument("--agent", action="store_true", help="answer through the agent, not the chain")
    parser.add_argument("--repeat", type=int, default=1, help=f"run the set several times (1 to {MAX_REPEAT})")
    parser.add_argument("--compare", type=Path, help="an older report to compare with")
    args = parser.parse_args()
    if args.agent and args.retrieval_only:
        parser.error("--agent needs the models: it cannot be used with --retrieval-only")
    if not 1 <= args.repeat <= MAX_REPEAT:
        parser.error(f"--repeat must be from 1 to {MAX_REPEAT}")
    if args.repeat > 1 and args.retrieval_only:
        parser.error("the search gives the same result every time: --repeat is for the answers")
    if config.APP_ENV == "production":
        raise SystemExit("Refusing to create test data in production")
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set")
    previous = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None

    chat_model = judge_model = None
    if not args.retrieval_only:
        # nobody waits here: a longer timeout and repeats, so a passing network error does not spoil a run
        patient = {"timeout": 60, "max_retries": 2}
        chat_model = create_chat_model(config.OPENAI_API_KEY, **patient)
        judge_model = create_chat_model(config.OPENAI_API_KEY, model=config.EVAL_JUDGE_MODEL, **patient)
    try:
        report = evaluate(
            OpenAIEmbedder(config.OPENAI_API_KEY), chat_model, judge_model, agent=args.agent, repeat=args.repeat
        )
    except EmbeddingError as error:
        raise SystemExit(str(error)) from None

    REPORTS.mkdir(exist_ok=True)
    mode = "retrieval" if args.retrieval_only else "agent" if args.agent else "full"
    path = REPORTS / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{mode}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report, previous)
    print(f"\nFull report with every answer: {path}")
    # a leak or a case that could not be run is a failure of the run itself; quality numbers are for a person to read
    sys.exit(1 if report["summary"]["safety_failures"] or report["summary"]["outcomes"].get("error") else 0)


if __name__ == "__main__":
    main()
