"""twin progress for the stepped clock

Revision ID: a7c3d2e9f1b4
Revises: 4716bc9e15cb
Create Date: 2026-12-22

"""

import sqlalchemy as sa
from alembic import op

revision = "a7c3d2e9f1b4"
down_revision = "4716bc9e15cb"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("twin_runs", sa.Column("next_hour", sa.DateTime(timezone=True), nullable=True))
    op.add_column("twin_runs", sa.Column("seen", sa.DateTime(timezone=True), nullable=True))
    op.add_column("twin_runs", sa.Column("blocked", sa.Boolean(), nullable=True))
    op.add_column("twin_runs", sa.Column("daily_done", sa.Date(), nullable=True))


def downgrade() -> None:
    for col in ("daily_done", "blocked", "seen", "next_hour"):
        op.drop_column("twin_runs", col)
