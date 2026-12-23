"""Remember which detectors could not run, so the results screen can say so.

Revision ID: 004_failed_pipelines
Revises: 003_match_models
Create Date: 2026-12-23
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "004_failed_pipelines"
down_revision: Union[str, None] = "003_match_models"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # A database first started with DEBUG=true may already have the column
    op.execute("ALTER TABLE analyses ADD COLUMN IF NOT EXISTS failed_pipelines JSON")


def downgrade() -> None:
    op.drop_column("analyses", "failed_pipelines")
