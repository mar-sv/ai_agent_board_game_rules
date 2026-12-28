"""Stand-ins for the external models, so tests need no API keys or downloads."""
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class RecordingChatModel(BaseChatModel):
    """Chat model that records the messages of every call and gives a fixed answer."""

    answer: str = "fake answer"
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.answer))])


class FakeEmbeddings(Embeddings):
    """Maps every text to the same vector, of the size stored in the backup."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 383

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class FakeReranker:
    """Cross-encoder that keeps the retrieved order."""

    def __init__(self, model_name: str) -> None:
        pass

    def predict(self, pairs) -> list[float]:
        return [-float(position) for position in range(len(pairs))]
