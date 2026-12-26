"""plant event cause up to 80 characters

Revision ID: b8d4e1f2a3c5
Revises: a7c3d2e9f1b4
Create Date: 2026-12-24

"""

import sqlalchemy as sa
from alembic import op

revision = "b8d4e1f2a3c5"
down_revision = "a7c3d2e9f1b4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("plant_events", "cause", type_=sa.String(80), existing_type=sa.String(40))


def downgrade() -> None:
    op.alter_column("plant_events", "cause", type_=sa.String(40), existing_type=sa.String(80))
