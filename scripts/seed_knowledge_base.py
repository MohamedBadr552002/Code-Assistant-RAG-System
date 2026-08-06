"""
Seeds the Chroma vector database with the starter knowledge documents in
data/seed_documents/. Safe to re-run — it will simply add duplicate
entries if run twice on the same collection, so prefer running this once
against a fresh data/chroma_db directory.

Usage:
    python scripts/seed_knowledge_base.py
"""
import os
import sys
from datasets import load_dataset
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag.vector_store import ChromaVectorStore



def main():
    # load and download the OpenAI HumanEval dataset
    ds = load_dataset("openai/openai_humaneval")
    # print(f"{ds['test']['prompt'][0]} \n {ds['test']['canonical_solution'][0]}")

    store = ChromaVectorStore()
    print(f"Seeding Chroma collection '{store.collection.name}' from Cached dataset")

    # loop through the dataset and add each prompt and solution to the vector store
    total_chunks = 0
    for i in range(len(ds['test'])):
        prompt = ds['test']['prompt'][i]
        solution = ds['test']['canonical_solution'][i]
        text = f"Prompt: {prompt}\nSolution: {solution}"
        ids = store.add_document(text=text, source=f"dataset_{i}", extra_metadata={"type": "seed_knowledge"})
        total_chunks += len(ids)
        print(f"  Added dataset_{i}: {len(ids)} chunk(s)")

    print(f"Done. Inserted {total_chunks} chunks total. Collection now has {store.count()} documents.")


if __name__ == "__main__":
    main()
