"""add material processing fields

Revision ID: a3c91f7d5e20
Revises: 4f49fef6cd27
Create Date: 2026-11-30 13:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a3c91f7d5e20'
down_revision: Union[str, Sequence[str], None] = '4f49fef6cd27'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # all nullable, no defaults: existing rows stay NULL and the old code keeps working during a deploy
    op.add_column('lesson_materials', sa.Column('processing_status', sa.String(), nullable=True))
    op.add_column('lesson_materials', sa.Column('processing_error', sa.String(), nullable=True))
    op.add_column('lesson_materials', sa.Column('text_key', sa.String(), nullable=True))
    op.add_column('lesson_materials', sa.Column('processing_updated_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('ix_lesson_materials_processing_status', 'lesson_materials', ['processing_status'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_lesson_materials_processing_status', table_name='lesson_materials')
    op.drop_column('lesson_materials', 'processing_updated_at')
    op.drop_column('lesson_materials', 'processing_error')
    op.drop_column('lesson_materials', 'text_key')
    op.drop_column('lesson_materials', 'processing_status')
