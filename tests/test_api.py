import uuid

import pytest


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


def test_session_id_that_is_not_a_uuid_is_rejected(client, llm):
    assert add_game(client, "Pandemic", "not-a-uuid").status_code == 422
    assert chat(client, "How do I win?", "not-a-uuid").status_code == 422
    assert llm.calls == []
