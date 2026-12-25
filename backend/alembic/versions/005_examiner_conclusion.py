"""The conclusion an examiner signs, next to the app's own verdict.

Revision ID: 005_examiner_conclusion
Revises: 004_failed_pipelines
Create Date: 2026-12-26
"""

from typing import Sequence, Union

from alembic import op

revision: str = "005_examiner_conclusion"
down_revision: Union[str, None] = "004_failed_pipelines"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

COLUMNS = {
    "conclusion": "VARCHAR(20)",
    "conclusion_note": "TEXT",
    "concluded_by": "VARCHAR(255)",
    "concluded_at": "TIMESTAMP WITH TIME ZONE",
}


def upgrade() -> None:
    # A database first started with DEBUG=true may already have the columns
    for name, kind in COLUMNS.items():
        op.execute(f"ALTER TABLE analyses ADD COLUMN IF NOT EXISTS {name} {kind}")


def downgrade() -> None:
    for name in COLUMNS:
        op.drop_column("analyses", name)
