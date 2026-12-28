"""The whole PDF import run: a list of Games in, stored Games and chunks out.

Google, the PDF downloads, the tokenizer, the embedding model and the LLM's HTTP
endpoint are faked; the PDFs, their parsing and the database are real.
"""
import json
import logging
from types import SimpleNamespace

import httpx
import pytest
import requests
from langchain_openai import ChatOpenAI

from fakes import FakeEmbeddings

SEARCH_URL = "https://www.googleapis.com/customsearch/v1"
GOOGLE_KEY = "secret-google-key"
CONFIRMED = {"rules": True, "creator": "Test Creator"}


def make_pdf(text: str) -> bytes:
    """A one-page PDF showing `text` (no parentheses or backslashes)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref


class ImportWorld:
    """What the outside world answers for each Game, and what the model was sent."""

    def __init__(self):
        self.pdfs = {}
        self.verdicts = {}
        self.search_results = {}
        self.searched = []
        self.model_requests = []

    def add(self, game, verdict=CONFIRMED, text=None):
        """Make Google find a PDF for `game`, on which the model gives `verdict`."""
        self.pdfs[game] = make_pdf(f"How to play {game}" if text is None else text)
        self.verdicts[game] = verdict

    def get(self, url, params=None, timeout=None):
        response = requests.Response()
        response.url = requests.Request("GET", url, params=params).prepare().url
        response.status_code = 200
        if url == SEARCH_URL:
            game = params["q"].removesuffix(" board game rules pdf")
            self.searched.append(game)
            found = self.search_results.get(game)
            if isinstance(found, Exception):
                raise found
            if isinstance(found, int):
                response.status_code = found
                found = None
            elif found is None and game in self.pdfs:
                found = [f"https://rules.test/{game}.pdf"]
            response._content = json.dumps(
                {"items": [{"link": link} for link in found]} if found else {}).encode()
        else:
            pdf = self.pdfs[url.removeprefix("https://rules.test/").removesuffix(".pdf")]
            if isinstance(pdf, int):
                response.status_code = pdf
                pdf = b""
            response._content = pdf
        return response

    def answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.model_requests.append(body)
        prompt = body["messages"][-1]["content"]
        game = prompt.split("\n")[0].removeprefix("Target game: ")
        verdict = self.verdicts[game]
        if isinstance(verdict, int):
            return httpx.Response(verdict, json={"error": {"message": "model is down"}})
        content = verdict if verdict is None or isinstance(verdict, str) else json.dumps(verdict)
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })


@pytest.fixture
def world(monkeypatch):
    from boardgame_agents.web_agent import db_insertion, main_web_agent, web_crawler

    world = ImportWorld()
    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    monkeypatch.setattr(web_crawler.requests, "get", world.get)
    # One token per character.
    monkeypatch.setattr(web_crawler, "AutoTokenizer", SimpleNamespace(
        from_pretrained=lambda name: SimpleNamespace(encode=list, decode="".join)))
    monkeypatch.setattr(db_insertion, "HuggingFaceEmbeddings", FakeEmbeddings)

    def chat_model(**kwargs):
        http_client = httpx.Client(transport=httpx.MockTransport(world.answer))
        return ChatOpenAI(**{
            **kwargs, "model": "fake", "openai_api_key": "fake",
            "http_client": http_client, "max_retries": 0})

    monkeypatch.setattr(main_web_agent, "ChatOpenAI", chat_model)
    return world


@pytest.fixture
def run_import(database, world, tmp_path, monkeypatch, caplog):
    """Run the import over a list of Games, in an empty working directory."""
    from boardgame_agents.web_agent.main_web_agent import run_web_agent

    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO)

    def run(*games):
        (tmp_path / "games.csv").write_text("\n".join(["board_game_name", *games]))
        run_web_agent("games.csv", "board_game_name")

    return run


@pytest.fixture
def stored(query):
    """Everything the import can change: available Games and (Game, text) chunks."""

    def read():
        return (
            {name for (name,) in query("SELECT game_name FROM available_games")},
            sorted(query("SELECT cmetadata->>'document_name', document "
                         "FROM langchain_pg_embedding")),
        )

    return read


def test_confirmed_rules_are_stored_and_the_game_becomes_available(
    run_import, world, query, stored
):
    games, chunks = stored()
    world.add("Azul")

    run_import("Azul")

    assert stored() == (games | {"Azul"}, sorted(chunks + [("Azul", "How to play Azul")]))
    assert query("SELECT cmetadata FROM langchain_pg_embedding "
                 "WHERE cmetadata->>'document_name' = 'Azul'") == [
        ({"document_name": "Azul", "source": "Azul", "creator": "Test Creator", "page": 1},)]


def test_model_is_sent_required_and_described_verdict_fields(run_import, world):
    world.add("Azul")

    run_import("Azul")

    [request] = world.model_requests
    schema = request["response_format"]["json_schema"]["schema"]
    assert set(schema["required"]) == {"rules", "creator"}
    assert "official rules" in schema["properties"]["rules"]["description"]
    assert "creator" in schema["properties"]["creator"]["description"]
    assert "How to play Azul" in request["messages"][-1]["content"]


@pytest.mark.parametrize("verdict", [
    pytest.param({"rules": False, "creator": ""}, id="negative"),
    pytest.param(None, id="missing"),
    pytest.param({}, id="empty"),
    pytest.param({"creator": "Test Creator"}, id="without rules"),
    pytest.param({"rules": True}, id="without creator"),
    pytest.param({"rules": None, "creator": "Test Creator"}, id="null"),
    pytest.param({"rules": "yes", "creator": "Test Creator"}, id="not a boolean"),
    pytest.param("MATCH", id="not json"),
])
def test_without_a_positive_verdict_nothing_is_stored(
    run_import, world, stored, caplog, verdict
):
    games, chunks = stored()
    world.add("Azul", verdict)
    world.add("Root")

    run_import("Azul", "Root")

    assert stored() == (games | {"Root"}, sorted(chunks + [("Root", "How to play Root")]))
    assert_skipped(caplog, "Azul")


def assert_skipped(caplog, game, reason=""):
    """The log has exactly one line saying that `game` was skipped, and why."""
    [message] = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith(f"Skipping {game}: ")]
    assert reason in message
    assert message != f"Skipping {game}: "


@pytest.mark.parametrize("links", [[], ["https://rules.test/azul.html"]])
def test_game_without_a_pdf_is_skipped_without_asking_the_model(
    run_import, world, stored, caplog, links
):
    before = stored()
    world.search_results["Azul"] = links

    run_import("Azul")

    assert world.model_requests == []
    assert stored() == before
    assert_skipped(caplog, "Azul", "no PDF found")


def test_pdf_without_text_is_skipped_without_asking_the_model(
    run_import, world, stored, caplog
):
    before = stored()
    world.add("Azul", text="")

    run_import("Azul")

    assert world.model_requests == []
    assert stored() == before
    assert_skipped(caplog, "Azul", "no text")


def break_search(world):
    world.search_results["Azul"] = 403


def break_search_connection(world):
    world.search_results["Azul"] = requests.ConnectionError(
        f"Max retries exceeded with url: /customsearch/v1?key={GOOGLE_KEY}")


def break_download(world):
    world.pdfs["Azul"] = 404


def break_pdf(world):
    world.pdfs["Azul"] = b"<html>not a pdf</html>"


def break_model(world):
    world.verdicts["Azul"] = 400


@pytest.mark.parametrize("break_step, reason", [
    (break_search, "403"),
    (break_search_connection, "ConnectionError"),
    (break_download, "404"),
    (break_pdf, "PDF"),
    (break_model, "model is down"),
])
def test_error_for_one_game_is_logged_and_the_others_are_imported(
    run_import, world, stored, caplog, break_step, reason
):
    games, chunks = stored()
    world.add("Azul")
    world.add("Root")
    break_step(world)

    run_import("Azul", "Root")

    assert stored() == (games | {"Root"}, sorted(chunks + [("Root", "How to play Root")]))
    assert_skipped(caplog, "Azul", reason)
    assert GOOGLE_KEY not in caplog.text


@pytest.mark.parametrize("table, column", [
    ("available_games", "game_name"),
    ("langchain_pg_embedding", "cmetadata->>'document_name'"),
])
def test_storage_error_leaves_nothing_of_the_game_behind(
    run_import, world, stored, caplog, execute, table, column
):
    games, chunks = stored()
    execute(f"ALTER TABLE {table} ADD CONSTRAINT no_azul CHECK ({column} <> 'Azul')")
    world.add("Azul")
    world.add("Root")

    run_import("Azul", "Root")

    assert stored() == (games | {"Root"}, sorted(chunks + [("Root", "How to play Root")]))
    assert_skipped(caplog, "Azul", "no_azul")


def test_available_game_in_other_letter_case_is_imported_under_its_canonical_name(
    run_import, world, stored, execute
):
    execute("DELETE FROM langchain_pg_embedding WHERE cmetadata->>'document_name' = 'Pandemic'")
    games, chunks = stored()
    world.add("Pandemic")

    run_import("pANDEMIC")

    assert stored() == (games, sorted(chunks + [("Pandemic", "How to play Pandemic")]))


def test_new_game_listed_in_two_letter_cases_is_imported_once(run_import, world, stored):
    games, chunks = stored()
    world.add("Azul")
    world.add("AZUL")

    run_import("Azul", "AZUL")

    assert stored() == (games | {"Azul"}, sorted(chunks + [("Azul", "How to play Azul")]))


def test_game_that_already_has_chunks_is_skipped_in_any_letter_case(
    run_import, world, stored, execute
):
    # One Game is available; the other only has chunks.
    execute("DELETE FROM available_games WHERE game_name = 'Pandemic'")
    before = stored()

    run_import("settlers OF catan", "PANDEMIC")

    assert world.searched == []
    assert stored() == before


def test_import_works_before_the_list_of_available_games_exists(
    run_import, world, stored, execute
):
    execute("DROP TABLE available_games")
    world.add("Azul")

    run_import("Azul")

    games, chunks = stored()
    assert games == {"Azul"}
    assert ("Azul", "How to play Azul") in chunks


def test_import_works_on_an_empty_database(run_import, world, stored, execute):
    execute("DROP TABLE available_games, langchain_pg_embedding, langchain_pg_collection")
    execute("DROP EXTENSION vector CASCADE")
    world.add("Azul")
    world.add("Root")

    run_import("Azul", "Root")

    assert stored() == ({"Azul", "Root"},
                        [("Azul", "How to play Azul"), ("Root", "How to play Root")])


def test_game_that_fails_to_commit_leaves_nothing_behind_and_can_be_imported_again(
    run_import, world, stored, caplog, execute
):
    games, chunks = stored()
    # Deferred, so it fails when the game is committed rather than when it is inserted.
    execute("""
        CREATE FUNCTION refuse() RETURNS trigger LANGUAGE plpgsql
            AS $$ BEGIN RAISE EXCEPTION 'commit refused'; END $$;
        CREATE CONSTRAINT TRIGGER refuse_commit AFTER INSERT ON available_games
            DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION refuse();
    """)
    world.add("Azul")

    run_import("Azul")

    assert stored() == (games, chunks)
    assert_skipped(caplog, "Azul", "commit refused")

    execute("DROP TRIGGER refuse_commit ON available_games")
    run_import("Azul")

    assert stored() == (games | {"Azul"}, sorted(chunks + [("Azul", "How to play Azul")]))


@pytest.mark.parametrize("dsn", [
    pytest.param("postgres+psycopg2://admin:s3cret@localhost/games", id="unsupported scheme"),
    pytest.param("postgresql://admin:s3cret/x@localhost/games", id="unescaped password"),
])
def test_connection_string_is_not_logged_when_the_database_rejects_it(
    run_import, world, caplog, monkeypatch, dsn
):
    from boardgame_agents.web_agent import main_web_agent

    monkeypatch.setattr(main_web_agent, "PG_DSN", dsn)

    run_import("Azul")

    assert "s3cret" not in caplog.text
    assert_skipped(caplog, "Azul", "DB_DSN")
