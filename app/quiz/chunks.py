"""The text of a material as the agents read it: its chunks, in the order of the text."""

from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.chunk import MaterialChunk

# The planner reads the whole material in one call. A longer material is sampled evenly: the topics still come from
# all of it, and the price of the call has a limit.
MAX_CHUNKS = 40


@dataclass(frozen=True)
class Chunk:
    id: int
    section: str  # where it is in the material, to show to the model and to the teacher
    text: str


ChunkLoader = Callable[[], list[Chunk]]


def section_of(chunk: MaterialChunk) -> str:
    headings = " > ".join(chunk.headings or [])
    if headings:
        return headings
    return f"page {chunk.page}" if chunk.page else ""


def database_chunks(material_id: int, session_factory: Callable[[], Session] = SessionLocal) -> ChunkLoader:
    """Reads the chunks when asked, in a short session of its own: the graph keeps no connection while a model works.

    The caller has checked that the teacher may use this material."""

    def load() -> list[Chunk]:
        with session_factory() as db:
            rows = (
                db.query(MaterialChunk)
                .filter(MaterialChunk.material_id == material_id)
                .order_by(MaterialChunk.chunk_index)
                .all()
            )
            return [Chunk(id=row.id, section=section_of(row), text=row.content) for row in rows]

    return load


def sample(chunks: list[Chunk], limit: int = MAX_CHUNKS) -> list[Chunk]:
    if len(chunks) <= limit:
        return chunks
    step = len(chunks) / limit
    return [chunks[int(number * step)] for number in range(limit)]
