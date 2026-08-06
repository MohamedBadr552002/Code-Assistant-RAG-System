"""
Human Feedback Learning.

When retrieval fails (NOT_RELEVANT) the assistant asks the user to supply
the correct solution/reference. When the user replies with that solution,
this module:

    1. Generates embeddings (via the vector store's embedding function)
    2. Creates metadata (source = "user_feedback", timestamp, original query)
    3. Stores the document
    4. Inserts it into Chroma

This lets the knowledge base grow continuously from real interactions.
"""
from datetime import datetime, timezone
from typing import List, Optional

from src.rag.vector_store import ChromaVectorStore


class FeedbackStore:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store

    def store_user_solution(
        self,
        original_query: str,
        user_solution: str,
        extra_metadata: Optional[dict] = None,
    ) -> List[str]:
        metadata = {
            "source": "user_feedback",
            "original_query": original_query[:300],
            "contributed_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        return self.vector_store.add_document(
            text=user_solution,
            source="user_feedback",
            extra_metadata=metadata,
            chunk=True,
        )
