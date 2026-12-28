import logging
import os
import sys

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from typing_extensions import TypedDict

# Lets this file run as a script: `python src/boardgame_agents/web_agent/main_web_agent.py`.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from boardgame_agents.rag.db_utils import get_canonical_game_name
from boardgame_agents.web_agent.web_crawler import query_google
from boardgame_agents.web_agent.prompts_templates_web import get_rules_evaluation_message, BoardGameEvaluation
from boardgame_agents.web_agent.db_insertion import PG_DSN, document_exists_sql, ensure_games_table, process_and_insert_pdf

load_env = load_dotenv()

logger = logging.getLogger(__name__)


def get_llm():
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL"),
        openai_api_key=os.getenv('OPENROUTER_API_KEY'),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.7,
    )


class State(TypedDict):
    # messages: Annotated[List, add_messages]
    game_name: str | None
    pdf_text: str | None
    structured_output: BoardGameEvaluation | None


def google_search(state):
    game_name = state.get("game_name", "")
    pdf_text = query_google(game_name)
    return {"pdf_text": pdf_text}


def has_pdf_text(state):
    return bool((state.get("pdf_text") or "").strip())


def analyze_pdf(state):
    game_name = state.get("game_name", "")
    pdf_text = state.get("pdf_text", "")
    messages = get_rules_evaluation_message(game_name, pdf_text)
    structured_llm = get_llm().with_structured_output(BoardGameEvaluation)
    # reply = llm.invoke(messages)
    structured_output = structured_llm.invoke(messages)

    return {"structured_output": structured_output}


graph_builder = StateGraph(State)

graph_builder.add_node("google_search", google_search)
graph_builder.add_node("analyze_pdf", analyze_pdf)

graph_builder.add_edge(START, end_key="google_search")
# Without any text there is nothing for the model to judge.
graph_builder.add_conditional_edges(
    "google_search", has_pdf_text, {True: "analyze_pdf", False: END})

graph_builder.add_edge(start_key="analyze_pdf", end_key=END)

graph = graph_builder.compile()


def import_game(listed_name: str) -> str | None:
    """Import the rules of one game. Returns why it was skipped, or None if imported."""
    with psycopg2.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            ensure_games_table(cur)

    game_name = get_canonical_game_name(listed_name) or listed_name

    if document_exists_sql(game_name):
        return "already has rules"

    final_state = graph.invoke({"game_name": game_name,
                                "pdf_text": None,
                                "structured_output": None})

    if final_state["pdf_text"] is None:
        return "no PDF found"
    if not has_pdf_text(final_state):
        return "the PDF has no text"

    verdict = final_state["structured_output"]
    if verdict is None:
        return "the model gave no verdict"
    if verdict.rules is not True:
        return "the PDF is not confirmed to be the official rules"

    process_and_insert_pdf(
        pdf_path=f"pdfs/{game_name}.pdf", game_name=game_name, creator=verdict.creator)
    return None


def describe_error(error: Exception) -> str:
    """Why a game failed, without anything that could reveal the connection string.

    Errors raised by the Postgres server have a SQLSTATE code. Other database errors
    come from parsing DB_DSN or connecting with it, and can quote parts of it.
    """
    cause = error
    while cause is not None:
        db_error = cause.orig if isinstance(cause, DBAPIError) else cause
        if (isinstance(db_error, (psycopg2.Error, SQLAlchemyError))
                and not getattr(db_error, "pgcode", None)):
            return f"{type(db_error).__name__}: database connection failed, check DB_DSN"
        cause = cause.__cause__ or cause.__context__

    # Database errors can carry whole embeddings, so keep only the start.
    return f"{type(error).__name__}: {error!s:.500}"


def run_web_agent(csv_name, board_game_name_column):
    """Import the rules of every listed game. A game that fails doesn't stop the others."""
    game_names = pd.read_csv(csv_name)[board_game_name_column].to_list()
    for game_name in game_names:
        try:
            if skip_reason := import_game(game_name):
                logger.info("Skipping %s: %s", game_name, skip_reason)
        except Exception as e:
            logger.error("Skipping %s: %s", game_name, describe_error(e))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    csv_name = r"C:\board_game_rag\rag_test.csv"
    board_game_name_column = "board_game_name"
    run_web_agent(csv_name=csv_name,
                  board_game_name_column=board_game_name_column)
