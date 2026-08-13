"""
LLM-based Intent Classifier.

Every incoming user query passes through this classifier first. It must
categorize the request into exactly one of two classes:

    - EXPLAIN_CODE  -> user wants existing code explained / analyzed
    - GENERATE_CODE  -> user wants new code written

The classifier output determines the downstream execution path (see
src/router.py).
"""
from enum import Enum

from src.core.llm_client import LLMClient

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Intent(str, Enum):
    EXPLAIN_CODE = "EXPLAIN_CODE"
    GENERATE_CODE = "GENERATE_CODE"


_SYSTEM_PROMPT = """You are an intent classification engine for a coding assistant.
Classify the user's message into exactly one of two labels:

EXPLAIN_CODE - the user wants existing code explained, analyzed, debugged \
conceptually, or wants to know what a piece of code / function / loop does. \
Examples: "explain this code", "what does this function do", \
"why is this loop incorrect", "explain line by line", "walk me through this script".

GENERATE_CODE - the user wants new code written, created, or generated from \
scratch or modified into a new artifact. Examples: "write python code", \
"generate a CNN model", "build a flask API", "create a sorting algorithm", \
"add a new endpoint to this", "refactor this into a class".

Respond with ONLY the single label, nothing else: either "EXPLAIN_CODE" or "GENERATE_CODE".
"""


class IntentClassifier:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        logger.info(f"IntentClassifier initialized with LLMClient: {self.llm.model}, api_key: {self.llm.api_key[:4]}...")

    def classify(self, user_query: str) -> Intent:
        raw = self.llm.complete(
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_query}],
            max_tokens=10,
            temperature=0.0,
        ).strip().upper()

        if "EXPLAIN" in raw:
            return Intent.EXPLAIN_CODE
        # Default to generation if ambiguous — safer to offer to build
        # something than to silently refuse.
        return Intent.GENERATE_CODE
