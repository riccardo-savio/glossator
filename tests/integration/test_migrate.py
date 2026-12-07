import threading

import psycopg
import pytest

from glossator.db.migrate import MIGRATIONS_DIR, check_embed_dim, migrate
from glossator.errors import ConfigError


@pytest.mark.integration
def test_migrate_is_idempotent(pg_url):
    with psycopg.connect(pg_url) as c:
        migrate(c, embed_dim=8)
        migrate(c, embed_dim=8)
        applied = len(list(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql")))
        assert c.execute("select count(*) from schema_migrations").fetchone()[0] == applied


@pytest.mark.integration
def test_embed_dim_mismatch_raises(conn):
    with pytest.raises(ConfigError, match="8.*1024|1024.*8"):
        check_embed_dim(conn, 1024)


@pytest.mark.integration
def test_embed_dim_match_passes(conn):
    check_embed_dim(conn, 8)


@pytest.mark.integration
def test_bm25_per_language_stemming(conn):
    conn.execute("insert into corpora values ('c', 'C', 'it')")
    doc = conn.execute(
        "insert into documents (id, corpus_id, source, title, content_hash, raw) "
        "values (gen_random_uuid(), 'c', 's', 't', 'h', 'r') returning id"
    ).fetchone()[0]
    sec = conn.execute(
        "insert into sections (id, document_id, key, kind, label, heading, text, ordinal,"
        " position) values (gen_random_uuid(), %s, 'k', 'k', 'l', 'h', 't', 0, 0) returning id",
        (doc,),
    ).fetchone()[0]
    conn.execute(
        "insert into chunks (id, section_id, document_id, corpus_id, profile, ordinal, heading,"
        " text, text_it, text_en) values (gen_random_uuid(), %s, %s, 'c', 'p', 0, 'h', 't',"
        " 'le macchine corrono veloci', 'the machines are running fast')",
        (sec, doc),
    )
    it = conn.execute("select count(*) from chunks where text_it @@@ 'macchina'").fetchone()[0]
    en = conn.execute("select count(*) from chunks where text_en @@@ 'machine'").fetchone()[0]
    assert (it, en) == (1, 1)


@pytest.mark.integration
def test_concurrent_migrations_do_not_conflict(make_database):
    url = make_database()
    start = threading.Barrier(2)
    errors: list[BaseException] = []

    def run():
        try:
            with psycopg.connect(url) as c:
                start.wait()
                migrate(c, embed_dim=8)
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    with psycopg.connect(url) as c:
        check_embed_dim(c, 8)
        applied = len(list(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql")))
        assert c.execute("select count(*) from schema_migrations").fetchone()[0] == applied


@pytest.mark.integration
def test_eval_results_have_route_columns(conn):
    cols = {
        r[0]
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'eval_results'"
        ).fetchall()
    }
    assert {"route", "route_reason", "route_p_agent", "router_prompt_tokens", "router"} <= cols
