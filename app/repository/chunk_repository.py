from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import or_
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from app.chunking import Chunk
from app.models.catalog import LessonMaterial
from app.models.chunk import MaterialChunk


def claim_for_chunking(db: Session, version: int, attempted_before: datetime) -> LessonMaterial | None:
    """A material whose text has no chunks of this version yet, locked until commit. Other workers skip it."""
    return (
        db.query(LessonMaterial)
        .filter(
            LessonMaterial.processing_status == "done",
            or_(LessonMaterial.chunks_version.is_(None), LessonMaterial.chunks_version < version),
            or_(LessonMaterial.chunks_attempted_at.is_(None), LessonMaterial.chunks_attempted_at < attempted_before),
        )
        # never tried first: one that keeps failing does not hold back the others
        .order_by(LessonMaterial.chunks_attempted_at.asc().nulls_first(), LessonMaterial.id)
        .with_for_update(skip_locked=True)
        .first()
    )


def delete_chunks(db: Session, material_id: int) -> None:
    db.query(MaterialChunk).filter(MaterialChunk.material_id == material_id).delete(synchronize_session=False)


def replace_chunks(db: Session, material_id: int, source_key: str, chunks: Iterable[Chunk]) -> None:
    delete_chunks(db, material_id)
    db.add_all(
        MaterialChunk(
            material_id=material_id,
            chunk_index=chunk.index,
            content=chunk.content,
            token_count=chunk.token_count,
            page=chunk.page,
            headings=list(chunk.headings),
            source_key=source_key,
        )
        for chunk in chunks
    )
    db.flush()


def mark_handled(material: LessonMaterial, version: int, error: str | None = None) -> None:
    material.chunks_version = version
    material.chunks_error = error[:500] if error else None
    material.chunks_attempted_at = func.now()


def reset(db: Session, material: LessonMaterial) -> None:
    delete_chunks(db, material.id)
    material.chunks_version = None
    material.chunks_error = None
    material.chunks_attempted_at = None


def claim_for_embedding(db: Session, model: str, attempted_before: datetime, limit: int) -> list[MaterialChunk]:
    """Chunks without a vector of this model, marked as attempted. Locked until commit, other workers skip them."""
    chunks = (
        db.query(MaterialChunk)
        .filter(
            or_(MaterialChunk.embedding_model.is_(None), MaterialChunk.embedding_model != model),
            or_(
                MaterialChunk.embedding_attempted_at.is_(None),
                MaterialChunk.embedding_attempted_at < attempted_before,
            ),
        )
        # never tried first: the ones that keep failing do not hold back the others
        .order_by(MaterialChunk.embedding_attempted_at.asc().nulls_first(), MaterialChunk.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
        .all()
    )
    for chunk in chunks:
        chunk.embedding_attempted_at = func.now()
    return chunks


def save_embeddings(db: Session, model: str, vectors: dict[int, list[float]]) -> None:
    for chunk_id, vector in vectors.items():
        db.query(MaterialChunk).filter(MaterialChunk.id == chunk_id).update(
            {"embedding": vector, "embedding_model": model, "embedding_error": None}, synchronize_session=False
        )


def save_embedding_error(db: Session, chunk_id: int, error: str) -> None:
    db.query(MaterialChunk).filter(MaterialChunk.id == chunk_id).update(
        {"embedding_error": error[:500]}, synchronize_session=False
    )


def list_chunks(db: Session, material_id: int) -> list[MaterialChunk]:
    return (
        db.query(MaterialChunk)
        .filter(MaterialChunk.material_id == material_id)
        .order_by(MaterialChunk.chunk_index)
        .all()
    )


def has_chunks(db: Session, material_id: int) -> bool:
    return db.query(MaterialChunk.id).filter(MaterialChunk.material_id == material_id).first() is not None
