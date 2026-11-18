import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from kiwi.db.migrate import migrate

# Must match the image pinned in docker-compose.yml.
PARADEDB_IMAGE = "paradedb/paradedb:0.26.8-pg18"
TEST_EMBED_DIM = 8
DOMAIN_TABLES = "section_refs, chunks, sections, documents, corpora"


@pytest.fixture(scope="session")
def pg_url():
    with PostgresContainer(PARADEDB_IMAGE, driver=None) as pg:
        url = pg.get_connection_url()
        with psycopg.connect(url, autocommit=True) as c:
            migrate(c, embed_dim=TEST_EMBED_DIM)
        yield url


@pytest.fixture
def conn(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as c:
        c.execute(f"TRUNCATE {DOMAIN_TABLES} CASCADE")
        yield c
