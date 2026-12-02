"""How the agents read the text of a material from the database."""

from app.database import SessionLocal
from app.models.chunk import MaterialChunk
from app.quiz.chunks import MAX_CHUNKS, Chunk, database_chunks, sample
from tests.integration.test_quiz_runs import materials, teacher  # noqa: F401  (fixtures)


def add_chunk(db, material, index: int, text: str, headings=(), page=None) -> MaterialChunk:
    chunk = MaterialChunk(
        material_id=material.id,
        chunk_index=index,
        content=text,
        token_count=10,
        page=page,
        headings=list(headings),
        source_key="k",
    )
    db.add(chunk)
    db.commit()
    return chunk


def test_the_chunks_come_in_the_order_of_the_text_with_where_they_are_from(db, materials):  # noqa: F811
    add_chunk(db, materials[0], 2, "third", page=4)
    add_chunk(db, materials[0], 0, "first", headings=["Part", "Indexes"])
    add_chunk(db, materials[0], 1, "second")
    add_chunk(db, materials[1], 0, "another material")

    loaded = database_chunks(materials[0].id)()

    assert [(chunk.text, chunk.section) for chunk in loaded] == [
        ("first", "Part > Indexes"),
        ("second", ""),
        ("third", "page 4"),
    ]


def test_it_reads_in_its_own_session_and_keeps_none_open(db, materials):  # noqa: F811
    add_chunk(db, materials[0], 0, "text")
    sessions = []

    def factory():
        sessions.append(SessionLocal())
        return sessions[-1]

    database_chunks(materials[0].id, factory)()

    assert len(sessions) == 1 and not sessions[0].in_transaction()


def test_a_material_without_chunks_gives_an_empty_list(materials):  # noqa: F811
    assert database_chunks(materials[0].id)() == []


def test_a_long_material_is_sampled_evenly_and_a_short_one_is_not_touched():
    chunks = [Chunk(number, "", str(number)) for number in range(100)]

    picked = sample(chunks)

    assert len(picked) == MAX_CHUNKS
    assert picked[0].id == 0 and picked[-1].id > 90  # from the whole material, not only its beginning
    assert [chunk.id for chunk in picked] == sorted({chunk.id for chunk in picked})
    assert sample(chunks[:10]) == chunks[:10]
