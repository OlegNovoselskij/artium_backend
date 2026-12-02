"""The table of the quiz agent runs: what the database guarantees before there is any code that uses it."""

import pytest
from sqlalchemy.exc import IntegrityError

from app.models.catalog import LessonMaterial
from app.models.quiz_run import OPEN_STATUSES, WORKER_STATUSES, QuizRun
from app.repository import quiz_run_repository
from tests.helpers import build_course, create_user


@pytest.fixture
def teacher(db):
    return create_user(db, role="teacher")


@pytest.fixture
def materials(client, db, teacher, category) -> list[LessonMaterial]:
    course = build_course(client, teacher, category.id)
    items = [
        LessonMaterial(
            lesson_id=course["lesson_ids"][0],
            title=f"Notes {number}",
            file_key=f"courses/1/lessons/1/material/{number}.pdf",
            original_filename=f"{number}.pdf",
            processing_status="done",
        )
        for number in range(2)
    ]
    db.add_all(items)
    db.commit()
    return items


def make_run(db, material: LessonMaterial, number: int, status: str = "queued") -> QuizRun:
    run = QuizRun(material_id=material.id, thread_id=f"thread{number:026d}", status=status)
    quiz_run_repository.add(db, run)
    db.commit()
    return run


def test_a_new_run_starts_with_zeros_and_no_draft(db, materials):
    run = make_run(db, materials[0], 1)
    db.refresh(run)
    assert (run.rounds, run.input_tokens, run.output_tokens) == (0, 0, 0)
    assert run.draft is None and run.decision is None
    assert run.created_at is not None and run.status_updated_at is not None


@pytest.mark.parametrize("status", OPEN_STATUSES)
def test_a_material_has_one_open_run(db, materials, status):
    make_run(db, materials[0], 1, status)
    with pytest.raises(IntegrityError):
        make_run(db, materials[0], 2, "queued")
    db.rollback()


@pytest.mark.parametrize("status", ["approved", "rejected", "failed"])
def test_a_finished_run_does_not_block_a_new_one(db, materials, status):
    make_run(db, materials[0], 1, status)
    make_run(db, materials[0], 2, "queued")
    assert len(quiz_run_repository.list_for_material(db, materials[0].id)) == 2


def test_another_material_is_not_blocked(db, materials):
    make_run(db, materials[0], 1)
    make_run(db, materials[1], 2)


def test_the_thread_id_is_unique(db, materials):
    make_run(db, materials[0], 1, "approved")
    with pytest.raises(IntegrityError):
        make_run(db, materials[1], 1)
    db.rollback()


def test_the_worker_takes_the_oldest_run_it_has_work_for(db, materials):
    waiting = make_run(db, materials[0], 1, "awaiting_review")
    assert quiz_run_repository.claim_next(db) is None  # a person has to answer first
    make_run(db, materials[1], 2, "resuming")
    claimed = quiz_run_repository.claim_next(db)
    assert claimed is not None and claimed.status in WORKER_STATUSES and claimed.id != waiting.id
    db.rollback()


def test_a_locked_run_is_skipped_by_another_worker(db, materials):
    first = make_run(db, materials[0], 1)
    second = make_run(db, materials[1], 2)
    assert quiz_run_repository.claim_next(db).id == first.id
    from app.database import SessionLocal

    with SessionLocal() as other:
        assert quiz_run_repository.claim_next(other).id == second.id
    db.rollback()


def test_the_run_goes_away_with_its_material(db, materials):
    make_run(db, materials[0], 1)
    db.delete(materials[0])
    db.commit()
    assert db.query(QuizRun).count() == 0
