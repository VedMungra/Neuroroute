"""trace session: each visitor sees only their own traces

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("traces", sa.Column("session_id", sa.String(64), nullable=True))
    op.create_index("ix_traces_session_id", "traces", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_traces_session_id", table_name="traces")
    op.drop_column("traces", "session_id")
