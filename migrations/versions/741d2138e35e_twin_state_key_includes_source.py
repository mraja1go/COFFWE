"""twin_state key includes source

Revision ID: 741d2138e35e
Revises: 0b9d3fb92a29
Create Date: 2026-12-06 20:45:38.996898

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "741d2138e35e"
down_revision: str | Sequence[str] | None = "0b9d3fb92a29"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """The observed twin and the estimators both write e.g. block:B3 / soil_moisture for
    the same hour; with source outside the key, one of the two was silently dropped."""
    # TimescaleDB keeps a copy of the key on every chunk and doesn't swap those: empty the
    # table first (its chunks go with it) -- twin_state is the twin's derived belief, and
    # the twin rebuilds it -- so new chunks copy the new key.
    op.execute("TRUNCATE twin_state")
    op.drop_constraint("pk_twin_state", "twin_state", type_="primary")
    op.create_primary_key("pk_twin_state", "twin_state", ["time", "entity", "attribute", "source"])


def downgrade() -> None:
    op.execute("TRUNCATE twin_state")
    op.drop_constraint("pk_twin_state", "twin_state", type_="primary")
    op.create_primary_key("pk_twin_state", "twin_state", ["time", "entity", "attribute"])
