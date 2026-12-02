"""Where the quiz graph keeps its state between the pauses: the same Postgres, in the tables of the LangGraph library.

The library works through psycopg 3 and its own small pool; the rest of the application uses SQLAlchemy and psycopg2.
The two do not share connections. The tables (checkpoints, checkpoint_blobs, checkpoint_writes) are not ours and not
in Alembic: the library creates them and moves them to newer versions itself, see PostgresSaver.setup().
"""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from app import database

POOL_MIN = 1
POOL_MAX = 2  # one worker runs one graph at a time; every connection counts against the limit of the database


def libpq_url(url: str) -> str:
    """postgresql+psycopg2://... of SQLAlchemy as postgresql://... that psycopg 3 understands."""
    return make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)


@contextmanager
def open_checkpointer(url: str | None = None, *, setup: bool = False) -> Iterator[PostgresSaver]:
    """The saver for a graph, with its connections closed at the end. setup=True first makes sure the tables exist
    (safe to repeat): the worker does it once at the start."""
    pool = ConnectionPool(
        libpq_url(url or database.DATABASE_URL),
        min_size=POOL_MIN,
        max_size=POOL_MAX,
        # what the library needs: every statement commits at once, no prepared statements, rows as dictionaries
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    try:
        saver = PostgresSaver(pool)
        if setup:
            saver.setup()
        yield saver
    finally:
        pool.close()
