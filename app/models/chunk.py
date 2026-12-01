from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB

from app.database import Base

# The length of every vector. OpenAI text-embedding-3-small returns 1536 numbers;
# a model with another length needs a migration of the column and of its index.
EMBEDDING_DIMENSIONS = 1536


class MaterialChunk(Base):
    """A part of the text of a lesson material (app/chunking.py): the unit of search."""

    __tablename__ = "material_chunks"
    __table_args__ = (
        # also the index for "all chunks of a material in order"
        UniqueConstraint("material_id", "chunk_index", name="uq_material_chunks_position"),
        # finds the nearest vectors without comparing the question with every chunk. The operator class must
        # match the operator of the search: vector_cosine_ops serves only the cosine distance (<=>).
        Index(
            "ix_material_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},  # the defaults of pgvector, written down
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id = Column(Integer, primary_key=True)
    # the database deletes the chunks together with the material, also when a whole course is deleted
    material_id = Column(Integer, ForeignKey("lesson_materials.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)
    page = Column(Integer)  # PDF only
    headings = Column(JSONB, nullable=False)  # the path of headings, DOCX only
    source_key = Column(String, nullable=False)  # the .extracted.json the chunk was made from
    # empty until the chunk is sent to the embedding model; such rows are not in the index
    embedding = Column(Vector(EMBEDDING_DIMENSIONS))
    embedding_model = Column(String)  # vectors of different models cannot be compared
    embedding_attempted_at = Column(DateTime(timezone=True))
    embedding_error = Column(String)  # why the model rejected this very chunk
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
