"""
Chroma Vector Database wrapper.

Responsible for:
    - Document chunking (simple char-based splitter)
    - Embedding generation (delegated to Chroma's default embedding
      function, which uses a local sentence-transformers model — no extra
      API calls / cost required)
    - Persisted storage of documents + embeddings + metadata + source info
    - Similarity search / top-k retrieval
"""
import os
import uuid
from typing import List, Dict, Optional

import chromadb
from chromadb.utils import embedding_functions

from src.config.config import settings


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Simple sliding-window character chunker."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class ChromaVectorStore:
    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # Local, free, deterministic embedding function (all-MiniLM-L6-v2).
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

        self.collection = self.client.get_or_create_collection(
            name=collection_name or settings.chroma_collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def add_document(
        self,
        text: str,
        source: str,
        extra_metadata: Optional[Dict] = None,
        chunk: bool = True,
    ) -> List[str]:
        """Chunk (optional), embed, and insert a document into Chroma."""
        pieces = chunk_text(text) if chunk else [text]
        ids = []
        metadatas = []
        for i, piece in enumerate(pieces):
            doc_id = f"{uuid.uuid4().hex}"
            meta = {
                "source": source,
                "chunk_index": i,
                "total_chunks": len(pieces),
            }
            if extra_metadata:
                meta.update(extra_metadata)
            ids.append(doc_id)
            metadatas.append(meta)

        self.collection.add(documents=pieces, ids=ids, metadatas=metadatas)
        return ids

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def query(self, query_text: str, top_k: Optional[int] = None) -> List[Dict]:
        """Top-k similarity search. Returns list of dicts with
        document/metadata/distance."""
        k = top_k or settings.rag_top_k
        count = self.collection.count()
        if count == 0:
            return []
        k = min(k, count)

        results = self.collection.query(query_texts=[query_text], n_results=k)

        hits = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({"document": doc, "metadata": meta, "distance": dist})

        print("=========== ChromaVectorStore.query() results ===========")
        print(f"Query: {query_text}")
        for hit in hits:
            print(f"Document: {hit['document']}")
        return hits

    def count(self) -> int:
        return self.collection.count()
