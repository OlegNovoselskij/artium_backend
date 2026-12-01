"""add chunk embeddings

Revision ID: d9a3c5e71f04
Revises: c2f6a8d31b57
Create Date: 2026-12-01 15:30:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

from alembic import op

revision: str = "d9a3c5e71f04"
down_revision: str | Sequence[str] | None = "c2f6a8d31b57"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # pgvector is installed on the database server (Amazon RDS has it, locally the pgvector/pgvector image);
    # this switches it on in this database
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("material_chunks", sa.Column("embedding", Vector(1536), nullable=True))
    op.add_column("material_chunks", sa.Column("embedding_model", sa.String(), nullable=True))
    op.create_index(
        "ix_material_chunks_embedding",
        "material_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_material_chunks_embedding", table_name="material_chunks")
    op.drop_column("material_chunks", "embedding_model")
    op.drop_column("material_chunks", "embedding")
    # the extension stays: it costs nothing and other objects may use it
