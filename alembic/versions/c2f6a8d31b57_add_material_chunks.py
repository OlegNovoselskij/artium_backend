"""add material chunks

Revision ID: c2f6a8d31b57
Revises: b7d4e2a9c615
Create Date: 2026-12-01 15:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "c2f6a8d31b57"
down_revision: str | Sequence[str] | None = "b7d4e2a9c615"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "material_chunks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("material_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("headings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("source_key", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["material_id"], ["lesson_materials.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("material_id", "chunk_index", name="uq_material_chunks_position"),
    )
    op.add_column("lesson_materials", sa.Column("chunks_version", sa.Integer(), nullable=True))
    op.add_column("lesson_materials", sa.Column("chunks_error", sa.String(), nullable=True))
    op.add_column("lesson_materials", sa.Column("chunks_attempted_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("lesson_materials", "chunks_attempted_at")
    op.drop_column("lesson_materials", "chunks_error")
    op.drop_column("lesson_materials", "chunks_version")
    op.drop_table("material_chunks")
