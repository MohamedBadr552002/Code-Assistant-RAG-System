# AI Coding Assistant (RAG + Intent Routing)

An intelligent coding assistant built for the Cellula Technologies NLP
Internship — Project 2. It classifies every user request, routes it
through the correct pipeline, retrieves knowledge from a Chroma vector
database with a relevance-checking guardrail, executes generated code in
a sandboxed tool, and continuously learns from user-supplied feedback.

## Architecture

```
User Query
   │
   ▼
Intent Classification (LLM classifier: EXPLAIN_CODE | GENERATE_CODE)
   │
   ├── EXPLAIN_CODE ──────────────► LLM (direct analysis, NO RAG) ─► Answer
   │
   └── GENERATE_CODE
          │
          ▼
       RAG Retrieval (Chroma top-k similarity search)
          │
          ▼
       Relevance Check (LLM evaluator: RELEVANT | NOT_RELEVANT)
          │
          ├── RELEVANT ─► LLM Code Generation ─► Code Runner Tool (on demand) ─► Response
          │
          └── NOT_RELEVANT ─► Ask user for the correct solution
                                    │
                                    ▼
                             Store solution in Chroma
                             (embeddings + metadata + source)
                                    │
                                    ▼
                          Knowledge base grows over time
```

Conversation memory (history + inferred language/framework preferences)
is threaded through every LLM call regardless of route.

## Project layout

```
app.py                         Streamlit entry point / UI
src/
  config.py                    Env-driven settings
  llm_client.py                Anthropic API wrapper (complete + streaming)
  classifier.py                LLM-based intent classifier
  router.py                    Routes intent -> pipeline
  memory/
    conversation_memory.py     History + user preference tracking
  rag/
    vector_store.py            Chroma wrapper: chunking, embeddings, storage, search
    retriever.py                Top-k retrieval used only by the generate path
    relevance_checker.py       LLM relevance evaluator (guards against hallucination)
    feedback_store.py          Writes user-taught solutions back into Chroma
  tools/
    code_executor.py           Sandboxed subprocess code runner (stdout/stderr/timeout)
  pipelines/
    explain_pipeline.py        Route 1 — no RAG
    generate_pipeline.py       Route 2 — RAG + relevance check + generation
scripts/
  seed_knowledge_base.py       One-time seeding of the Chroma DB
data/
  seed_documents/              Starter knowledge base (Python, Flask, CNNs, sorting)
  chroma_db/                   Persisted Chroma database (created at runtime)
```

## Setup

1. **Install dependencies** (Python 3.10+ recommended):

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your API key**:

   ```bash
   cp .env.example .env
   # then edit .env and set PROVIDER_API_KEY=sk-...
   ```

3. **Seed the knowledge base** :

   ```bash
   python scripts/seed_knowledge_base.py
   ```

4. **Run the app**:

   ```bash
   streamlit run app.py
   ```

## How each requirement is satisfied

| Requirement | Implementation |
|---|---|
| Streamlit UI (chat, history, upload, streaming, code blocks, run button, memory view) | `app.py` |
| LLM-based intent classifier (Explain vs Generate) | `src/classifier.py` |
| Router | `src/router.py` |
| RAG (chunking, embeddings, similarity search, top-k) | `src/rag/vector_store.py`, `src/rag/retriever.py` |
| Chroma vector DB (documents, embeddings, metadata, source) | `src/rag/vector_store.py` |
| Relevance check (Relevant / Not Relevant) | `src/rag/relevance_checker.py` |
| No-hallucination fallback + ask user for solution | `src/pipelines/generate_pipeline.py` |
| Human feedback learning (embed + store into Chroma) | `src/rag/feedback_store.py`, wired in `app.py` |
| Long-term conversation memory + preferences | `src/memory/conversation_memory.py` |
| Code generation with comments/best practices/error handling | prompt in `src/pipelines/generate_pipeline.py` |
| Code execution tool (execute/capture output/errors, LLM never executes directly) | `src/tools/code_executor.py` |

## Notes / production considerations

- Embeddings use Chroma's local default embedding function
  (`all-MiniLM-L6-v2`), so no extra API calls or cost are needed for
  retrieval — only generation/classification/relevance calls hit the LLM.
- `CodeExecutor` runs code in a subprocess with a timeout and captures
  stdout/stderr. For untrusted, internet-facing deployments you should
  additionally sandbox this further (e.g. a network-isolated Docker
  container or gVisor), since subprocess isolation alone does not
  prevent filesystem/network access.
- Conversation memory currently lives in `st.session_state` (per browser
  session). Swap `ConversationMemory` for a persistent-store-backed
  implementation (Redis, SQLite, etc.) if you need memory across sessions.
