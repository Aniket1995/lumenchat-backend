"""performance_indexes

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-02 18:40:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create missing PostgreSQL query performance indexes and pg_trgm extension."""
    # WHY: Enables trigram GIN indexing so sidebar ILIKE '%query%' substring searches
    # do not degrade into full sequential scans.
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_index(
        "ix_users_email_lower",
        "users",
        [sa.literal_column("lower(email)")],
        unique=True,
    )
    op.create_index(
        "ix_conversations_user_updated",
        "conversations",
        ["user_id", sa.literal_column("updated_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_index(
        "ix_conversations_title_trgm",
        "conversations",
        ["title"],
        unique=False,
        postgresql_using="gin",
        postgresql_ops={"title": "gin_trgm_ops"},
    )
    op.create_index(
        "ix_messages_conv_visible_seq",
        "messages",
        ["conversation_id", "sequence"],
        unique=False,
        postgresql_where=sa.text("role IN ('user', 'assistant')"),
    )
    op.create_index(
        "ix_messages_conv_role_seq",
        "messages",
        ["conversation_id", "role", "sequence"],
        unique=False,
    )
    op.create_index(
        "ix_attachments_conv_user_storage",
        "attachments",
        ["conversation_id", "user_id", "storage_key"],
        unique=False,
    )
    op.create_index(
        "ix_attachments_user_unlinked_created",
        "attachments",
        ["user_id", "created_at"],
        unique=False,
        postgresql_where=sa.text("message_id IS NULL"),
    )


def downgrade() -> None:
    """Drop PostgreSQL query performance indexes."""
    op.drop_index("ix_attachments_user_unlinked_created", table_name="attachments")
    op.drop_index("ix_attachments_conv_user_storage", table_name="attachments")
    op.drop_index("ix_messages_conv_role_seq", table_name="messages")
    op.drop_index("ix_messages_conv_visible_seq", table_name="messages")
    op.drop_index("ix_conversations_title_trgm", table_name="conversations")
    op.drop_index("ix_conversations_user_updated", table_name="conversations")
    op.drop_index("ix_users_email_lower", table_name="users")
