from pathlib import Path

import psycopg

from glossator.errors import ConfigError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
# Arbitrary constant key for pg_advisory_xact_lock: serializes concurrent migrate() calls.
_MIGRATION_LOCK = 0x6B697769  # "glossator"


def migrate(conn: psycopg.Connection, embed_dim: int) -> None:
    """Apply pending NNNN_*.sql migrations in order (idempotent).

    Runs in one transaction behind a transaction-level advisory lock, so processes that
    start at the same time apply each migration exactly once.
    """
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        applied = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql")):
            if path.name in applied:
                continue
            sql = path.read_text().replace("{embed_dim}", str(int(embed_dim)))
            conn.execute(sql)
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
    conn.commit()


def check_embed_dim(conn: psycopg.Connection, embed_dim: int) -> None:
    """Raise ConfigError if embed_dim differs from the one the schema was created with."""
    row = conn.execute("SELECT value FROM glossator_meta WHERE key = 'embed_dim'").fetchone()
    if row is None or int(row[0]) != embed_dim:
        stored = row[0] if row else "unset"
        raise ConfigError(
            f"EMBED_DIM={embed_dim} does not match the schema (created with {stored}); "
            "the embedding dimension is fixed at schema creation"
        )
