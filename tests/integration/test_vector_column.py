"""The database side of vector search: the column, the cosine distance and the HNSW index."""

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError

from app.models.catalog import LessonMaterial
from app.models.chunk import EMBEDDING_DIMENSIONS, MaterialChunk
from tests.helpers import build_course


def vector(*first: float) -> list[float]:
    """A vector of the right length that is zero after the given numbers."""
    return [*first, *[0.0] * (EMBEDDING_DIMENSIONS - len(first))]


@pytest.fixture
def add_chunk(client, db, teacher, category):
    course = build_course(client, teacher, category.id)
    material = LessonMaterial(lesson_id=course["lesson_ids"][0], title="m", file_key="k", original_filename="m.pdf")
    db.add(material)
    db.commit()
    position = iter(range(100))

    def add(content: str, embedding: list[float] | None) -> None:
        db.add(
            MaterialChunk(
                material_id=material.id,
                chunk_index=next(position),
                content=content,
                token_count=1,
                headings=[],
                source_key="s",
                embedding=embedding,
            )
        )
        db.commit()

    return add


def nearest(query: list[float], limit: int = 5):
    distance = MaterialChunk.embedding.cosine_distance(query).label("distance")
    return (
        select(MaterialChunk.content, distance)
        .where(MaterialChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(limit)
    )


def test_the_nearest_vectors_come_first_and_length_does_not_matter(db, add_chunk):
    add_chunk("opposite", vector(-1.0))
    add_chunk("same direction, longer", vector(10.0))
    add_chunk("close", vector(1.0, 0.5))
    add_chunk("unrelated", vector(0.0, 1.0))
    add_chunk("not embedded yet", None)

    rows = db.execute(nearest(vector(1.0))).all()

    assert [row.content for row in rows] == ["same direction, longer", "close", "unrelated", "opposite"]
    assert rows[0].distance == pytest.approx(0.0, abs=1e-6)
    assert rows[-1].distance == pytest.approx(2.0)
    assert [row.content for row in db.execute(nearest(vector(1.0), limit=2))] == [row.content for row in rows[:2]]


def test_a_stored_vector_is_read_back(db, add_chunk):
    add_chunk("a", vector(0.25, -0.5))
    saved = db.query(MaterialChunk.embedding).scalar()
    assert list(saved[:3]) == [0.25, -0.5, 0.0]
    assert len(saved) == EMBEDDING_DIMENSIONS


def test_a_vector_of_another_length_is_rejected(add_chunk):
    with pytest.raises(DBAPIError, match="expected 1536 dimensions"):
        add_chunk("short", [1.0, 2.0])


def test_the_search_can_use_the_hnsw_index(db, add_chunk):
    add_chunk("a", vector(1.0))
    # on a tiny table the planner prefers to read every row: forbid it to see that the index fits the query
    db.execute(text("SET LOCAL enable_seqscan = off"))
    query = nearest(vector(1.0)).compile(db.get_bind(), compile_kwargs={"literal_binds": True})

    plan = "\n".join(row[0] for row in db.execute(text(f"EXPLAIN {query}")))

    assert "ix_material_chunks_embedding" in plan
