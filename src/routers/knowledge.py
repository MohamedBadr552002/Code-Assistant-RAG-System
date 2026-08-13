"""
Knowledge Base & Vector Store Router.

Endpoints for Chroma vector DB stats, document insertion, and similarity search.
"""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.rag.vector_store import ChromaVectorStore

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base (Chroma RAG)"])

_vector_store: Optional[ChromaVectorStore] = None


def get_vector_store() -> ChromaVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = ChromaVectorStore()
    return _vector_store


class AddDocumentRequest(BaseModel):
    text: str
    source: str = "api_user"
    extra_metadata: Optional[Dict[str, Any]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 4


@router.get("/stats")
async def get_knowledge_base_stats():
    """Get total count of document chunks stored in Chroma DB."""
    store = get_vector_store()
    return {
        "collection_name": store.collection.name,
        "total_chunks": store.count()
    }


@router.post("/documents")
async def add_document_to_knowledge_base(request: AddDocumentRequest):
    """Add a document/text into the Chroma vector database."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    store = get_vector_store()
    inserted_ids = store.add_document(
        text=request.text,
        source=request.source,
        extra_metadata=request.extra_metadata,
        chunk=True
    )

    return {
        "message": f"Successfully inserted {len(inserted_ids)} chunk(s)",
        "inserted_ids": inserted_ids,
        "total_collection_count": store.count()
    }


@router.post("/search")
async def search_knowledge_base(request: SearchRequest):
    """Perform top-k similarity search in the Chroma vector database."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")

    store = get_vector_store()
    hits = store.query(request.query, top_k=request.top_k)

    return {
        "query": request.query,
        "hit_count": len(hits),
        "hits": hits
    }
