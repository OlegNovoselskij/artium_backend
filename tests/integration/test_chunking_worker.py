import json

import pytest

from app import chunking_worker, document_worker
from app.chunking import CHUNKER_VERSION
from app.exceptions import StorageUnavailable
from app.models.catalog import Lesson, LessonMaterial, Module
from app.models.chunk import MaterialChunk
from app.repository import chunk_repository
from app.schemas.document_messages import ProcessingResult
from tests.helpers import API, auth, build_course


@pytest.fixture
def course(client, teacher, category):
    # a draft: lessons of a published course cannot be deleted
    return build_course(client, teacher, category.id, publish=False)


@pytest.fixture
def lesson(db, course) -> Lesson:
    return db.get(Lesson, course["lesson_ids"][0])


def add_material(db, lesson, name="a", status="done") -> LessonMaterial:
    file_key = f"courses/1/lessons/{lesson.id}/material/{name}.pdf"
    material = LessonMaterial(
        lesson_id=lesson.id,
        title=name,
        file_key=file_key,
        original_filename=f"{name}.pdf",
        processing_status=status,
        text_key=f"ocr-results/{file_key}.extracted.txt" if status == "done" else None,
    )
    db.add(material)
    db.commit()
    return material


def put_text(storage, material, *pages, **changes) -> str:
    key = f"ocr-results/{material.file_key}.extracted.json"
    document = {
        "version": 1,
        "format": "pdf",
        "sections": [{"page": number, "headings": [], "text": text} for number, text in enumerate(pages, start=1)],
        **changes,
    }
    storage.put(key, 1, "application/json")
    storage.objects[key]["body"] = json.dumps(document).encode()
    return key


def saved(db, material):
    db.expire_all()
    return [(c.chunk_index, c.page, c.content) for c in chunk_repository.list_chunks(db, material.id)]


def state(db, material):
    db.expire_all()
    row = db.get(LessonMaterial, material.id)
    return row.chunks_version, row.chunks_error


def test_a_done_material_is_split_once(db, storage, lesson):
    material = add_material(db, lesson)
    source = put_text(storage, material, "Перша сторінка.", "Друга\x00 сторінка.")

    assert chunking_worker.chunk_pending(storage) == 1
    assert chunking_worker.chunk_pending(storage) == 0

    assert saved(db, material) == [(0, 1, "Перша сторінка."), (1, 2, "Друга сторінка.")]
    assert state(db, material) == (CHUNKER_VERSION, None)
    chunk = chunk_repository.list_chunks(db, material.id)[0]
    assert (chunk.source_key, chunk.headings) == (source, [])
    assert chunk.token_count > 0


@pytest.mark.parametrize("status", ["pending", "queued", "failed", "needs_ocr", None])
def test_materials_without_text_are_left_alone(db, storage, lesson, status):
    add_material(db, lesson, status=status)
    assert chunking_worker.chunk_pending(storage) == 0


def test_a_new_chunker_version_replaces_the_chunks(db, storage, lesson, monkeypatch):
    material = add_material(db, lesson)
    put_text(storage, material, "Старий поділ.", "Ще сторінка.")
    chunking_worker.chunk_pending(storage)
    put_text(storage, material, "Новий поділ.")
    monkeypatch.setattr(chunking_worker, "CHUNKER_VERSION", CHUNKER_VERSION + 1)
    monkeypatch.setattr(chunking_worker.config, "CHUNK_RETRY_SECONDS", 0)

    assert chunking_worker.chunk_pending(storage) == 1
    assert saved(db, material) == [(0, 1, "Новий поділ.")]
    assert state(db, material) == (CHUNKER_VERSION + 1, None)


class BrokenFor:
    """The storage fails for one object."""

    def __init__(self, storage, name):
        self.storage, self.name = storage, name

    def read_object(self, key, max_bytes):
        if f"/{self.name}.pdf" in key:
            raise StorageUnavailable()
        return self.storage.read_object(key, max_bytes)


def test_a_storage_failure_is_retried_later_and_does_not_block_others(db, storage, lesson, monkeypatch):
    broken, fine = add_material(db, lesson, "broken"), add_material(db, lesson, "fine")
    put_text(storage, broken, "Текст.")
    put_text(storage, fine, "Інший текст.")
    flaky = BrokenFor(storage, "broken")

    with pytest.raises(StorageUnavailable):
        chunking_worker.chunk_pending(flaky)
    assert state(db, broken) == (None, None)
    # the next pass: the broken one waits, the other one is handled
    assert chunking_worker.chunk_pending(flaky) == 1
    assert saved(db, fine) and not saved(db, broken)

    monkeypatch.setattr(chunking_worker.config, "CHUNK_RETRY_SECONDS", 0)
    assert chunking_worker.chunk_pending(storage) == 1
    assert saved(db, broken) == [(0, 1, "Текст.")]


@pytest.mark.parametrize(
    ("prepare", "error"),
    [
        (lambda storage, material: None, "no .extracted.json"),
        (lambda storage, material: put_text(storage, material, "x", version=2), "ValidationError"),
    ],
)
def test_a_text_that_can_never_be_split_is_not_retried(db, storage, lesson, monkeypatch, prepare, error):
    material = add_material(db, lesson)
    prepare(storage, material)
    monkeypatch.setattr(chunking_worker.config, "CHUNK_RETRY_SECONDS", 0)

    assert chunking_worker.chunk_pending(storage) == 1
    version, saved_error = state(db, material)
    assert version == CHUNKER_VERSION and error in saved_error
    assert chunking_worker.chunk_pending(storage) == 0


def test_a_key_of_another_file_is_never_read(db, storage, lesson):
    material = add_material(db, lesson)
    material.text_key = "ocr-results/courses/9/lessons/9/material/other.pdf.extracted.txt"
    db.commit()

    class Untouchable:
        def read_object(self, key, max_bytes):
            raise AssertionError("must not be read")

    chunking_worker.chunk_pending(Untouchable())
    assert "unexpected text key" in state(db, material)[1]


def test_a_material_deleted_during_the_work_gets_no_chunks(db, storage, lesson):
    material = add_material(db, lesson)
    put_text(storage, material, "Текст.")

    class DeletesWhileReading:
        def read_object(self, key, max_bytes):
            data = storage.read_object(key, max_bytes)
            db.delete(db.get(LessonMaterial, material.id))
            db.commit()
            return data

    assert chunking_worker.chunk_pending(DeletesWhileReading()) == 1
    assert db.query(MaterialChunk).count() == 0


def result_for(material, text_key):
    return ProcessingResult(
        type="material.processed",
        version=1,
        material_id=material.id,
        key=material.file_key,
        status="done" if text_key else "failed",
        text_key=text_key,
        reason=None if text_key else "broken",
    )


def test_a_repeated_result_keeps_the_chunks_and_a_changed_one_drops_them(db, storage, lesson):
    material = add_material(db, lesson)
    put_text(storage, material, "Текст.")
    chunking_worker.chunk_pending(storage)
    ids = [c.id for c in chunk_repository.list_chunks(db, material.id)]

    document_worker.apply_result(result_for(material, material.text_key))
    db.expire_all()
    assert [c.id for c in chunk_repository.list_chunks(db, material.id)] == ids
    assert state(db, material) == (CHUNKER_VERSION, None)

    document_worker.apply_result(result_for(material, None))
    assert saved(db, material) == []
    assert state(db, material) == (None, None)


def test_deleting_a_material_removes_chunks_and_every_file_with_its_text(client, db, storage, lesson, teacher):
    material = add_material(db, lesson, "a")
    other = add_material(db, lesson, "ab")
    put_text(storage, material, "Текст.")
    put_text(storage, other, "Інший.")
    chunking_worker.chunk_pending(storage)

    def files(item):
        return [
            item.file_key,
            f"ocr-results/{item.file_key}.extracted.txt",
            f"ocr-results/{item.file_key}.extracted.json",
            f"ocr-status/{item.file_key}.json",
            f"llm-results/{item.file_key}.extracted.txt/etag-p2-m-low-0.json",
        ]

    for key in files(material) + files(other):
        storage.put(key, 1, "text/plain")
    kept = files(other)

    assert client.delete(f"{API}/materials/{material.id}", headers=auth(teacher)).status_code == 204
    assert sorted(storage.objects) == sorted(kept)
    assert {c.material_id for c in db.query(MaterialChunk)} == {other.id}


@pytest.mark.parametrize("target", ["lessons", "modules", "courses"])
def test_every_kind_of_deletion_removes_the_extracted_texts(client, db, storage, lesson, teacher, target):
    material = add_material(db, lesson)
    storage.put(material.file_key, 1, "application/pdf")
    put_text(storage, material, "Текст.")
    chunking_worker.chunk_pending(storage)
    module = db.get(Module, lesson.module_id)
    ids = {"lessons": lesson.id, "modules": module.id, "courses": module.course_id}

    assert client.delete(f"{API}/{target}/{ids[target]}", headers=auth(teacher)).status_code == 204
    assert storage.objects == {}
    assert db.query(MaterialChunk).count() == 0


def test_the_loop_splits_texts_and_survives_a_failure(db, storage, lesson):
    class Queue:
        def receive_results(self, *args, **kwargs):
            return []

    add_material(db, lesson, "broken")
    fine = add_material(db, lesson, "fine")
    put_text(storage, fine, "Текст.")
    flaky = BrokenFor(storage, "broken")

    assert not document_worker.run_once(Queue(), Queue(), storage=flaky)
    assert document_worker.run_once(Queue(), Queue(), storage=flaky)
    assert saved(db, fine)
