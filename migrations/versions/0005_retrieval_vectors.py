"""retrieval_vectors table (pgvector), only where the `vector` extension is available

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-17

Hybrid retrieval (ADA-353/354/355) stores embeddings here. The table needs pgvector; on a server
without the extension (plain `postgres` images) the migration does nothing, so the rest of the
schema keeps working and `PgVectorIndex.available()` reports False.
"""

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DIM = 1536  # text-embedding-3-small


def upgrade() -> None:
    conn = op.get_bind()
    available = conn.execute(
        text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
    ).first()
    if available is None:
        return
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        f"""
        CREATE TABLE app.retrieval_vectors (
            workspace_id varchar(64) NOT NULL,
            namespace varchar(32) NOT NULL,
            item_id varchar(160) NOT NULL,
            fingerprint varchar(64) NOT NULL,
            embedding vector({DIM}) NOT NULL,
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (workspace_id, namespace, item_id)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_retrieval_vectors_hnsw ON app.retrieval_vectors"
        " USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS app.retrieval_vectors")
