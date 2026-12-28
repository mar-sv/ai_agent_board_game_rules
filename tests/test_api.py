import uuid

import psycopg2
import pytest
from fastapi.testclient import TestClient


def add_game(client, game_name, session_id):
    return client.post(
        "/boardgame_rag/add_game_to_context",
        json={"game_name": game_name, "session_id": session_id},
    )


def chat(client, user_input, session_id):
    return client.get(
        "/boardgame_rag/chat",
        params={"user_input": user_input, "session_id": session_id},
    )


@pytest.fixture
def session_id():
    return str(uuid.uuid4())


def test_game_added_in_any_letter_case_is_answered_from_its_rules(
    client, llm, query, session_id
):
    added = add_game(client, "settlers OF catan", session_id)
    assert added.status_code == 200
    assert added.json() is None
    assert query(
        "SELECT game_name FROM chat_history WHERE session_id = %s", (session_id,)
    ) == [("Settlers of Catan",)]

    answered = chat(client, "How does the robber work?", session_id)
    assert answered.status_code == 200
    assert answered.json() == {"answer": "fake answer"}

    [prompt] = llm.calls
    context = next(m.content for m in prompt if m.content.startswith("Context: "))
    sections = context.removeprefix("Context: ").split("\n\n---\n\n")
    assert len(sections) == 2
    catan_chunks = {
        text for (text,) in query(
            "SELECT document FROM langchain_pg_embedding "
            "WHERE cmetadata->>'document_name' = 'Settlers of Catan'")
    }
    for section in sections:
        source, text = section.split("\n", 1)
        assert source.startswith("From Settlers of Catan (page ")
        assert text in catan_chunks


def test_every_available_game_has_chunks_under_its_canonical_name(query):
    available = query("SELECT game_name FROM available_games ORDER BY game_name")
    assert available == [
        ("Pandemic",), ("Settlers of Catan",), ("Terraforming Mars",), ("Ticket to Ride",)]
    for field in ("document_name", "source"):
        assert query(
            "SELECT DISTINCT cmetadata->>%s FROM langchain_pg_embedding ORDER BY 1",
            (field,),
        ) == available


@pytest.mark.parametrize("game_name", ["Catan", "Monopoly", "", "Settlers of Cat%"])
def test_adding_an_unknown_game_is_not_found_and_stores_nothing(
    client, query, session_id, game_name
):
    before = query("SELECT * FROM chat_history")

    response = add_game(client, game_name, session_id)

    assert response.status_code == 404
    assert "detail" in response.json()
    assert query("SELECT * FROM chat_history") == before


def test_adding_an_unknown_game_keeps_the_sessions_current_game(client, query, session_id):
    add_game(client, "Pandemic", session_id)

    assert add_game(client, "Catan", session_id).status_code == 404

    assert query(
        "SELECT game_name FROM chat_history WHERE session_id = %s", (session_id,)
    ) == [("Pandemic",)]


def test_chatting_in_an_unknown_session_is_not_found(client, llm, session_id):
    response = chat(client, "How does the robber work?", session_id)

    assert response.status_code == 404
    assert "detail" in response.json()
    assert llm.calls == []


def test_chatting_before_any_game_was_ever_added_is_not_found(
    client, llm, database, session_id
):
    conn = psycopg2.connect(database)
    with conn, conn.cursor() as cur:
        cur.execute("DROP TABLE chat_history")
    conn.close()

    assert chat(client, "How does the robber work?", session_id).status_code == 404
    assert add_game(client, "Pandemic", session_id).status_code == 200
    assert chat(client, "How do I win?", session_id).status_code == 200


def test_session_id_that_is_not_a_uuid_is_rejected(client, llm):
    assert add_game(client, "Pandemic", "not-a-uuid").status_code == 422
    assert chat(client, "How do I win?", "not-a-uuid").status_code == 422
    assert llm.calls == []


def test_overlapping_sessions_only_reach_the_model_with_their_own_game_and_history(
    interleave, client, llm
):
    catan, pandemic = str(uuid.uuid4()), str(uuid.uuid4())
    add_game(client, "Settlers of Catan", catan)
    add_game(client, "Pandemic", pandemic)
    asked = {"catan": [], "pandemic": []}

    def ask(name, session):
        question = f"{name} question {len(asked[name])}"
        asked[name].append(question)
        response = chat(client, question, session)
        assert response.status_code == 200

    # A first message each, so that both sessions have history to mix up.
    ask("catan", catan)
    ask("pandemic", pandemic)
    llm.calls.clear()

    interleave(lambda: ask("catan", catan), lambda: ask("pandemic", pandemic))
    # The paused session must also not have leaked into a later message.
    ask("pandemic", pandemic)

    for name, game in (("catan", "Settlers of Catan"), ("pandemic", "Pandemic")):
        # Every question after the first makes two calls: rewrite it, then answer it.
        calls = [c for c in llm.calls if f"{name} question" in c[-1].content]
        assert len(calls) == 2 * (len(asked[name]) - 1)

        for number, question in enumerate(asked[name][1:], start=1):
            own = [c for c in calls if c[-1].content.endswith(question)]
            assert len(own) == 2
            for call in own:
                history = [m.content for m in call[:-1] if m.type == "human"]
                assert history == asked[name][:number]

            [answering] = [
                c for c in own if any(m.content.startswith("Context: ") for m in c)]
            system = "\n".join(m.content for m in answering if m.type == "system")
            assert f"You are an expert in the game {game}\n" in system
            context = next(
                m.content for m in answering if m.content.startswith("Context: "))
            sections = context.removeprefix("Context: ").split("\n\n---\n\n")
            assert len(sections) == 2
            assert all(s.startswith(f"From {game} (page ") for s in sections)


def test_models_load_once_at_startup(client, model_loads):
    assert sorted(model_loads) == ["embedding", "reranker"]

    for game in ("Settlers of Catan", "Pandemic"):
        session = str(uuid.uuid4())
        add_game(client, game, session)
        for question in ("How do I win?", "And with two players?"):
            assert chat(client, question, session).status_code == 200

    assert sorted(model_loads) == ["embedding", "reranker"]


def test_connection_string_is_never_written_to_output_or_logs(
    database, llm, session_id, capfd, caplog
):
    from boardgame_agents.main import app

    caplog.set_level("DEBUG")
    with TestClient(app) as client:
        add_game(client, "Pandemic", session_id)
        assert chat(client, "How do I win?", session_id).status_code == 200

    captured = capfd.readouterr()
    credentials = database.split("://")[1]
    assert credentials not in captured.out + captured.err + caplog.text
