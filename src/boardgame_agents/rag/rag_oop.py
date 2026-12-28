from pydantic import BaseModel
from uuid import UUID

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains import create_history_aware_retriever

from boardgame_agents.rag.prompt_templates_rag import (
    get_history_aware_message,
    get_qa_message,
)
from boardgame_agents.rag.rag_helpers import (
    extend_chathistory,
    get_llm_model,
    get_reranked_retriever,
    load_reranker_model,
    load_vectorstore,
)
from boardgame_agents.rag.db_utils import get_canonical_game_name, insert_game_to_db, get_game_and_chat_history

# ---------- Pydantic models ----------


class ChatRequest(BaseModel):
    user_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str


class UnknownGameError(Exception):
    """The requested game is not an available game."""


class UnknownSessionError(Exception):
    """No game has been added to the session yet."""


class RAGService:
    """Shared by all requests: holds only what doesn't depend on a session or game."""

    def __init__(self) -> None:
        self.llm = get_llm_model()
        self.vectorstore = load_vectorstore()
        self.reranker_model = load_reranker_model()

    def init_session_to_database(self, game_name: str, session_id: UUID) -> None:
        canonical_name = get_canonical_game_name(game_name)
        if canonical_name is None:
            raise UnknownGameError(game_name)
        insert_game_to_db(canonical_name, session_id, chat_history={})

    def _build_chain(self, game_name: str):
        """Build the chain that answers one request from the given game's rules."""
        context_q_prompt = get_history_aware_message()
        qa_prompt = get_qa_message(game_name, add_context=True)

        retriever = get_reranked_retriever(
            metadata_filter={"document_name": game_name},
            vectorstore=self.vectorstore,
            reranker_model=self.reranker_model,
        )

        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, context_q_prompt
        )

        document_prompt = PromptTemplate.from_template(
            "From {source} (page {page}):\n{page_content}"
        )

        question_answer_chain = create_stuff_documents_chain(
            self.llm,
            qa_prompt,
            document_prompt=document_prompt,
            document_separator="\n\n---\n\n",
        )

        return create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain,
        )

    def chat(self, user_input: str, session_id: UUID) -> str:

        session = get_game_and_chat_history(session_id)
        if session is None:
            raise UnknownSessionError(session_id)
        game_name, chat_history = session

        response = self._build_chain(game_name).invoke(
            {"input": user_input, "chat_history": chat_history}
        )
        answer = response["answer"]

        new_history = extend_chathistory(chat_history, user_input, answer)
        insert_game_to_db(game_name, session_id, chat_history=new_history)

        return answer
