"""add embedding attempts

Revision ID: e5b1f7c29a60
Revises: d9a3c5e71f04
Create Date: 2026-12-01 16:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "e5b1f7c29a60"
down_revision: str | Sequence[str] | None = "d9a3c5e71f04"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("material_chunks", sa.Column("embedding_attempted_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("material_chunks", sa.Column("embedding_error", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("material_chunks", "embedding_error")
    op.drop_column("material_chunks", "embedding_attempted_at")
