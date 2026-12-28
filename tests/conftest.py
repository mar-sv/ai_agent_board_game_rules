"""Shared test harness. Run everything with `uv run pytest`; Docker must be running.

One Postgres container per test run is loaded from backup.sql. Every test that
uses the `database` fixture gets a fresh copy of that data at the same DSN.
"""
import io
import os
import tarfile
from pathlib import Path

import psycopg2
import pytest
from fastapi.testclient import TestClient
from testcontainers.community.postgres import PostgresContainer

from fakes import FakeEmbeddings, FakeReranker, RecordingChatModel

BACKUP = Path(__file__).parents[1] / "backup.sql"
SEED_DB = "seed"
TEST_DB = "boardgames"

_container: PostgresContainer | None = None


def pytest_sessionstart(session):
    # Started before test modules are collected: application modules read DB_DSN
    # when they are imported, and must never see one from a developer's .env.
    global _container
    if session.config.option.collectonly:
        os.environ["DB_DSN"] = "postgresql://invalid.invalid/none"
        return

    _container = PostgresContainer(
        "pgvector/pgvector:pg16", dbname=SEED_DB, driver=None
    ).with_command("postgres -c fsync=off")
    _container.start()
    _load_backup(_container)
    os.environ["DB_DSN"] = _dsn(TEST_DB)


def pytest_sessionfinish(session):
    if _container is not None:
        _container.stop()


def _load_backup(container):
    # Git may check the backup out with CRLF line endings on Windows.
    sql = BACKUP.read_bytes().replace(b"\r\n", b"\n")
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        info = tarfile.TarInfo("backup.sql")
        info.size = len(sql)
        tar.addfile(info, io.BytesIO(sql))
    container.get_wrapped_container().put_archive("/tmp", archive.getvalue())

    result = container.exec(
        ["psql", "-v", "ON_ERROR_STOP=1", "-q", "-U", container.username,
         "-d", SEED_DB, "-f", "/tmp/backup.sql"]
    )
    if result.exit_code != 0:
        raise RuntimeError(f"Loading backup.sql failed: {result.output.decode()}")


def _dsn(dbname: str) -> str:
    return _container.get_connection_url().rsplit("/", 1)[0] + f"/{dbname}"


@pytest.fixture
def database():
    """A fresh database holding exactly the contents of backup.sql; yields its DSN."""
    conn = psycopg2.connect(_dsn("postgres"))
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
            cur.execute(f"CREATE DATABASE {TEST_DB} TEMPLATE {SEED_DB}")
    finally:
        conn.close()
    return _dsn(TEST_DB)


@pytest.fixture
def query(database):
    """Run a SQL query against the test database and return all rows."""

    def run(sql, params=None):
        conn = psycopg2.connect(database)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()
        finally:
            conn.close()

    return run


@pytest.fixture
def execute(database):
    """Run a SQL statement that changes the test database."""

    def run(sql):
        conn = psycopg2.connect(database)
        try:
            with conn, conn.cursor() as cur:
                cur.execute(sql)
        finally:
            conn.close()

    return run


@pytest.fixture
def llm(monkeypatch):
    """Replace the external models with fakes; returns the LLM, which records its calls."""
    from boardgame_agents.rag import rag_helpers

    fake = RecordingChatModel()
    monkeypatch.setattr(rag_helpers, "ChatOpenAI", lambda **kwargs: fake)
    monkeypatch.setattr(rag_helpers, "HuggingFaceEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(rag_helpers, "CrossEncoder", FakeReranker)
    return fake


@pytest.fixture
def client(database, llm):
    """The HTTP API, started against the test database with faked models."""
    from boardgame_agents.main import app

    with TestClient(app) as test_client:
        yield test_client
