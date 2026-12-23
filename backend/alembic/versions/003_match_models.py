"""Match the schema to the app's models: required columns, and drop a table nothing ever used.

Revision ID: 003_match_models
Revises: 002_indexes
Create Date: 2026-12-23
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "003_match_models"
down_revision: Union[str, None] = "002_indexes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The app and the server defaults always fill these. If a NULL is found the migration stops
# and changes nothing, rather than inventing a value for a forensic record.
_REQUIRED = {
    "users": ["full_name", "role", "is_active", "created_at"],
    "cases": ["reference", "description", "status", "priority", "classification", "created_at", "updated_at"],
    "case_evidence": ["added_at"],
    "case_notes": ["created_at"],
    "case_assignments": ["role", "assigned_at"],
    "analyses": ["status", "storage_path", "created_at"],
    "pipeline_results": ["confidence", "execution_ms"],
    "custody_logs": ["ip_address", "details", "file_hash", "timestamp"],
    "audit_logs": ["user_email", "status_code", "ip_address", "user_agent", "timestamp"],
}


def _set_nullable(nullable: bool) -> None:
    for table, columns in _REQUIRED.items():
        for column in columns:
            op.alter_column(table, column, nullable=nullable)


def upgrade() -> None:
    _set_nullable(False)
    op.drop_table("forensic_artifacts", if_exists=True)


def downgrade() -> None:
    op.create_table(
        "forensic_artifacts",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("analysis_id", sa.Integer(), sa.ForeignKey("analyses.id"), nullable=False),
        sa.Column("artifact_type", sa.String(30), nullable=False),
        sa.Column("storage_path", sa.String(500), nullable=False),
        sa.Column("meta_info", sa.JSON(), nullable=True),
    )
    _set_nullable(True)
