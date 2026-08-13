"""
Route 1 — Code Explanation.

    User -> Classifier -> Explain Code -> LLM -> Answer

Important constraints from the spec:
    - This path must NOT use RAG.
    - No document retrieval.
    - No Vector Database search.
    - No embeddings.
    - The LLM directly analyzes the provided code and generates an
      explanation.
"""
from typing import List, Dict

from src.core.llm_client import LLMClient

_SYSTEM_PROMPT = """You are an expert programming tutor. The user wants an \
explanation of some code (or a programming concept related to code they've \
shared in the conversation).

Guidelines:
- Analyze the code directly. Do NOT invent APIs/behavior that isn't in the code.
- Explain what the code does, how it works, and why (line-by-line if asked).
- Point out bugs, edge cases, or inefficiencies if relevant.
- Be clear and pedagogical — assume the user wants to actually understand it,
  not just get a summary.
- Use Markdown formatting for readability.

Conversation memory / user preferences:
{memory_context}
"""


class ExplainPipeline:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def run(self, user_query: str, history_messages: List[Dict[str, str]], memory_context: str) -> str:
        system = _SYSTEM_PROMPT.format(memory_context=memory_context)
        messages = history_messages + [{"role": "user", "content": user_query}]
        return self.llm.complete(system=system, messages=messages, temperature=0.2)

    def stream(self, user_query: str, history_messages: List[Dict[str, str]], memory_context: str):
        system = _SYSTEM_PROMPT.format(memory_context=memory_context)
        messages = history_messages + [{"role": "user", "content": user_query}]
        yield from self.llm.stream(system=system, messages=messages, temperature=0.2)
