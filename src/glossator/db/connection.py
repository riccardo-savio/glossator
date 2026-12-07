import psycopg
from pgvector.psycopg import register_vector

from glossator.config import Settings


def connect(settings: Settings) -> psycopg.Connection:
    """Open a connection with pgvector types registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn
