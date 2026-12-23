"""An in-memory database with an empty ``sessions`` table, for stub services."""
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool


def empty_sessions_engine():
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE sessions (id TEXT PRIMARY KEY, session_metadata TEXT)")
    return engine
