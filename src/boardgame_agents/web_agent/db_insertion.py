import logging
import os
import uuid
import hashlib
import re
from typing import List


# from langchain_community.document_loaders import PDFPlumberLoader
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import psycopg2
from psycopg2.extras import register_uuid
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer

load_env = load_dotenv()

logger = logging.getLogger(__name__)

# Lets psycopg2 pass uuid.UUID values as query parameters.
register_uuid()


PG_DSN = os.getenv("DB_DSN", "")
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # 384 dims
CHUNK_MAX_WORDS = int(os.getenv("CHUNK_MAX_WORDS", "220"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "60"))


def extract_pages_with_numbers(pdf_path, doc_name, creator):
    docs = []

    for page_idx, layout in enumerate(extract_pages(pdf_path)):
        page_text = []

        for element in layout:
            if isinstance(element, LTTextContainer):
                if txt := element.get_text().strip():
                    page_text.append(txt)

        full_text = "\n".join(page_text)
        if not full_text.strip():
            continue

        docs.append(
            Document(
                page_content=full_text,
                metadata={
                    "document_name": doc_name,
                    "source": doc_name,
                    "creator": creator,
                    "page": page_idx + 1,
                },
            )
        )

    return docs


def process_and_insert_pdf(pdf_path: str, game_name: str, creator: str):
    """Store the PDF as the rules of `game_name`, which must be the canonical name."""
    pages = extract_pages_with_numbers(pdf_path, game_name, creator)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError(f"No text to store in {pdf_path}")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    engine = create_engine(PG_DSN)
    try:
        # Creates the vector tables if they don't exist yet.
        store = PGVector(
            embeddings=embeddings, collection_name="chunks", connection=engine)

        # The game and its chunks are stored in one transaction: both or neither.
        # PGVector commits its own sessions, so bind them to savepoints inside it.
        with engine.begin() as conn:
            store.session_maker = sessionmaker(
                bind=conn, join_transaction_mode="create_savepoint")
            store.add_documents(chunks)
            with conn.connection.cursor() as cur:
                insert_to_available_games(cur, game_name)
    finally:
        engine.dispose()

    logger.info("Inserted %s by %s in the database", game_name, creator)


def ensure_games_table(cur, table_name: str = "available_games"):
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id UUID PRIMARY KEY,
            game_name TEXT NOT NULL UNIQUE
        );
    """)


def insert_to_available_games(
    cur,
    game_name: str,
    game_id: uuid.UUID | None = None,
    table_name: str = "available_games",
):
    if game_id is None:
        game_id = uuid.uuid4()

    ensure_games_table(cur, table_name)

    cur.execute(f"""
        INSERT INTO {table_name} (id, game_name)
        VALUES (%s, %s)
        ON CONFLICT (game_name) DO NOTHING;
    """, (game_id, game_name))

    return game_id


def document_exists_sql(doc_name: str) -> bool:
    """Whether the game already has chunks, under this name in any letter case."""
    conn = psycopg2.connect(PG_DSN)
    cur = conn.cursor()

    # The table only exists once the first game has been imported.
    cur.execute("SELECT to_regclass('langchain_pg_embedding');")
    if cur.fetchone()[0] is None:
        cur.close()
        conn.close()
        return False

    cur.execute("""
        SELECT 1 FROM langchain_pg_embedding
        WHERE lower(cmetadata->>'document_name') = lower(%s)
        LIMIT 1;
    """, (doc_name,))

    exists = cur.fetchone() is not None

    cur.close()
    conn.close()
    return exists


def wipe_langchain_pg():
    conn = psycopg2.connect(PG_DSN)
    cur = conn.cursor()

    cur.execute("TRUNCATE TABLE langchain_pg_embedding CASCADE;")
    cur.execute("TRUNCATE TABLE langchain_pg_collection CASCADE;")

    conn.commit()
    cur.close()
    conn.close()

    print("Resetted langchain db")


if __name__ == "__main__":
    from langchain_core.documents import Document
    wipe_langchain_pg()

    # pdf_path = r"C:\Github\ai_agent_board_game_rules\pdfs\Terraforming Mars.pdf"
    # process_and_insert_pdf(pdf_path, game_name="Terraforming Mars", creator="test")
    # main(paths)
