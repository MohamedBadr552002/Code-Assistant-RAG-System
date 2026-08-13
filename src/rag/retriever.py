"""
Retrieval module used exclusively by the Code Generation pipeline.
The Code Explanation pipeline must NEVER call this (per spec — no RAG,
no vector search, no embeddings on the explain path).
"""
from typing import List, Dict

from src.rag.vector_store import ChromaVectorStore
from src.config.config import settings


class Retriever:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        return self.vector_store.query(query, top_k=top_k or settings.rag_top_k)

    @staticmethod
    def format_context(hits: List[Dict]) -> str:
        if not hits:
            return ""
        blocks = []
        for i, hit in enumerate(hits, start=1):
            source = hit["metadata"].get("source", "unknown")
            blocks.append(f"[Source {i}: {source}]\n{hit['document']}")
        return "\n\n".join(blocks)
