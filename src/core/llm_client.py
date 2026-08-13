"""
Thin wrapper around LangChain's ChatOpenAI client.

Every component in the system (classifier, relevance checker, code
generator, code explainer) talks to the LLM through this single class so
that model choice, retries, and streaming logic live in one place.
"""
from typing import Dict, Generator, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config.config import settings

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



class LLMClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.model = model or settings.model_name
        self.api_key = api_key or settings.provider_api_key 
        self.client = self._build_client()

        logger.info(f"LLMClient initialized with model: {self.model}, api_key: {self.api_key[:4]}...")


    def _build_client(self, temperature: float = 0.3, max_tokens: Optional[int] = None) -> ChatOpenAI:
        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            model=self.model,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=max_tokens or settings.max_tokens,
        )

    def _normalize_messages(self, messages: List[Dict[str, str]]):
        normalized_messages = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                normalized_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                normalized_messages.append(AIMessage(content=content))
            else:
                normalized_messages.append(HumanMessage(content=content))
        return normalized_messages

    def complete(
        self,
        system: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.3,
    ) -> str:
        """Single non-streaming completion. Returns plain text."""
        client = self._build_client(temperature=temperature, max_tokens=max_tokens)
        response = client.invoke([SystemMessage(content=system), *self._normalize_messages(messages)])
        content = getattr(response, "content", "")
        return content if isinstance(content, str) else str(content)

    def stream(
        self,
        system: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.3,
    ) -> Generator[str, None, None]:
        """Streaming completion. Yields text chunks as they arrive."""
        client = self._build_client(temperature=temperature, max_tokens=max_tokens)
        for chunk in client.stream([SystemMessage(content=system), *self._normalize_messages(messages)]):
            content = getattr(chunk, "content", "")
            if content:
                yield content if isinstance(content, str) else str(content)
