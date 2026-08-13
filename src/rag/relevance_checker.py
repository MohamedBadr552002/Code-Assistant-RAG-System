"""
Retrieval Relevance Check.

After documents are retrieved from Chroma, they must NOT be used
immediately. This module passes the retrieved context to an LLM acting as
a Relevance Evaluator, which answers:

    "Is the retrieved context sufficiently relevant to answer the user's
     request?"

Output: RELEVANT | NOT_RELEVANT
"""
from enum import Enum

from src.core.llm_client import LLMClient


class Relevance(str, Enum):
    RELEVANT = "RELEVANT"
    NOT_RELEVANT = "NOT_RELEVANT"


_SYSTEM_PROMPT = """You are a strict relevance evaluator for a retrieval-augmented \
coding assistant. You will be given a user's programming request and a set of \
retrieved context passages.

Decide whether the retrieved context is SUFFICIENTLY relevant and useful to \
generate a correct, complete answer to the user's request.

Respond with ONLY one word: "RELEVANT" or "NOT_RELEVANT".
If the context is empty, off-topic, too generic, or would not meaningfully \
help answer the request, respond "NOT_RELEVANT".
"""


class RelevanceChecker:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def check(self, user_query: str, retrieved_context: str) -> Relevance:
        if not retrieved_context.strip():
            return Relevance.NOT_RELEVANT

        prompt = (
            f"User request:\n{user_query}\n\n"
            f"Retrieved context:\n{retrieved_context}\n\n"
            "Is this context sufficiently relevant?"
        )
        raw = self.llm.complete(
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        ).strip().upper()

        return Relevance.RELEVANT if "NOT" not in raw else Relevance.NOT_RELEVANT
