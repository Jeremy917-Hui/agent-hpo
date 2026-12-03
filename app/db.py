"""Small transaction boundary for the application's SQLite and PostgreSQL stores."""

import sqlite3
from contextlib import contextmanager

try:
    import psycopg
except ImportError:
    psycopg = None

DATABASE_ERRORS = (sqlite3.Error,) + ((psycopg.Error,) if psycopg else ())
APP_WRITE_LOCK = 718025731


def postgres_disconnected(error):
    # Optuna and SQLAlchemy wrap driver failures with explicit causes.
    while error is not None:
        if psycopg and isinstance(error, (psycopg.OperationalError, psycopg.InterfaceError)):
            return error.sqlstate is None or error.sqlstate.startswith("08") or error.sqlstate in {"57P01", "57P02", "57P03"}
        error = error.__cause__
    return False


class PostgresRow(dict):
    def __getitem__(self, key):
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)


def postgres_row(cursor):
    keys = [column.name for column in cursor.description or ()]
    return lambda values: PostgresRow(zip(keys, values))


class PostgresConnection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, parameters=()):
        return self.connection.execute(sql.replace("?", "%s"), parameters or None)

    def executemany(self, sql, rows):
        with self.connection.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), rows)

    def executescript(self, sql):
        self.execute("SELECT pg_advisory_xact_lock(?)", (APP_WRITE_LOCK,))
        self.connection.execute(sql)


@contextmanager
def connect(settings):
    if settings.app_database_url:
        if psycopg is None:
            raise RuntimeError("PostgreSQL needs psycopg[binary]. See docs/postgresql.md.")
        with psycopg.connect(settings.app_database_url, row_factory=postgres_row, connect_timeout=5) as connection:
            yield PostgresConnection(connection)
        return
    connection = sqlite3.connect(settings.database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def lock_metadata_writes(db):
    if isinstance(db, PostgresConnection):
        db.execute("SELECT pg_advisory_xact_lock(?)", (APP_WRITE_LOCK,))
    else:
        db.execute("BEGIN IMMEDIATE")
