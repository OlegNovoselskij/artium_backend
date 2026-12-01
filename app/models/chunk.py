from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB

from app.database import Base


class MaterialChunk(Base):
    """A part of the text of a lesson material (app/chunking.py): the unit of search."""

    __tablename__ = "material_chunks"
    # also the index for "all chunks of a material in order"
    __table_args__ = (UniqueConstraint("material_id", "chunk_index", name="uq_material_chunks_position"),)

    id = Column(Integer, primary_key=True)
    # the database deletes the chunks together with the material, also when a whole course is deleted
    material_id = Column(Integer, ForeignKey("lesson_materials.id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)
    page = Column(Integer)  # PDF only
    headings = Column(JSONB, nullable=False)  # the path of headings, DOCX only
    source_key = Column(String, nullable=False)  # the .extracted.json the chunk was made from
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
