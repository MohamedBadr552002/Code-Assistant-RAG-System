"""
Route 2 — Code Generation.

    User -> Classifier -> Generate Code -> RAG Retrieval -> Relevance Check
         -> LLM -> Generated Code

If the retrieved context is NOT_RELEVANT, the assistant must NOT
hallucinate. Instead it asks the user to provide the correct
solution/reference so it can learn it for future interactions (see
src/rag/feedback_store.py, wired up from the Streamlit app).
"""
from dataclasses import dataclass
from typing import List, Dict, Optional

from src.core.llm_client import LLMClient
from src.rag.retriever import Retriever
from src.rag.relevance_checker import RelevanceChecker, Relevance

_SYSTEM_PROMPT = """You are an expert software engineer generating production-quality code.

When generating code you must produce:
- Complete, runnable source code
- Clear comments
- Best practices for the language/framework
- Basic error handling where appropriate
- A short explanation of the approach (after the code)
- give some test cases for the code you generated to be tested by the user 

Format all code using Markdown fenced code blocks with the correct language tag.

Use the retrieved knowledge context below if it is helpful. Do not fabricate
APIs or facts that contradict it.

Retrieved context:
{context}

Conversation memory / user preferences:
{memory_context}
"""

NOT_RELEVANT_MESSAGE = (
    "I couldn't find relevant knowledge for your request. Could you provide "
    "the correct solution or reference so I can learn it for future interactions?"
)


@dataclass
class GenerateResult:
    status: str  # "GENERATED" | "NEEDS_FEEDBACK"
    content: str
    retrieved_context: str = ""
    hits: Optional[List[Dict]] = None


class GeneratePipeline:
    def __init__(self, llm_client: LLMClient, retriever: Retriever, relevance_checker: RelevanceChecker):
        self.llm = llm_client
        self.retriever = retriever
        self.relevance_checker = relevance_checker

    def run(self, user_query: str, history_messages: List[Dict[str, str]], memory_context: str) -> GenerateResult:
        hits = self.retriever.retrieve(user_query)
        context = Retriever.format_context(hits)

        relevance = self.relevance_checker.check(user_query, context)

        if relevance == Relevance.NOT_RELEVANT:
            return GenerateResult(
                status="NEEDS_FEEDBACK",
                content=NOT_RELEVANT_MESSAGE,
                retrieved_context=context,
                hits=hits,
            )

        system = _SYSTEM_PROMPT.format(context=context or "(none)", memory_context=memory_context)
        messages = history_messages + [{"role": "user", "content": user_query}]
        answer = self.llm.complete(system=system, messages=messages, temperature=0.3)

        return GenerateResult(status="GENERATED", content=answer, retrieved_context=context, hits=hits)

    def stream(self, user_query: str, history_messages: List[Dict[str, str]], memory_context: str):
        """Streaming variant. Yields ('relevance', Relevance) once, then
        either ('not_relevant', message) or ('chunk', text) events, ending
        with ('done', hits)."""
        hits = self.retriever.retrieve(user_query)
        context = Retriever.format_context(hits)
        relevance = self.relevance_checker.check(user_query, context)

        yield ("relevance", relevance)

        if relevance == Relevance.NOT_RELEVANT:
            yield ("not_relevant", NOT_RELEVANT_MESSAGE)
            yield ("done", {"hits": hits, "context": context})
            return

        system = _SYSTEM_PROMPT.format(context=context or "(none)", memory_context=memory_context)
        messages = history_messages + [{"role": "user", "content": user_query}]
        for chunk in self.llm.stream(system=system, messages=messages, temperature=0.3):
            yield ("chunk", chunk)

        yield ("done", {"hits": hits, "context": context})
