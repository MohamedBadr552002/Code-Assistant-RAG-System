# Voice-Based Data Analysis & AI Coding Assistant System (FastAPI)

An intelligent, multi-modal system built for the Cellula Technologies NLP Internship — Project 2. It features a **FastAPI backend** with modular routers in `src/routers/` connecting all system components:

1. **Voice-Based & Text-Based Data Analysis Pipeline**: Ingests datasets (CSV/SQLite), accepts natural language queries or speech audio (**supports both English and Arabic**), converts speech to text using Faster-Whisper, generates valid SQLite SQL queries via LLM, executes them on SQLite3, and provides natural language result explanations.
2. **AI Coding Assistant & RAG Pipeline**: Classifies user coding intents (`EXPLAIN_CODE` vs `GENERATE_CODE`), executes explanations directly via LLM, or routes code generation requests through Chroma vector retrieval with a strict LLM relevance-checking guardrail. Continuously learns from user feedback and includes an isolated subprocess code execution tool.

---

## Architecture Overview

```text
                               ┌─────────────────────────────────────────┐
                               │             FastAPI Backend             │
                               │               (main.py)                 │
                               └────────────────────┬────────────────────┘
                                                    │
                ┌───────────────────────────────────┴───────────────────────────────────┐
                │                                                                       │
                ▼                                                                       ▼
    ┌───────────────────────┐                                               ┌───────────────────────┐
    │ Data Analysis Router  │                                               │   Assistant Router    │
    │ (/api/analysis/*)     │                                               │  (/api/assistant/*)   │
    └───────────┬───────────┘                                               └───────────┬───────────┘
                │                                                                       │
    ┌───────────┴───────────┐                                               ┌───────────┴───────────┐
    │ Voice Audio / Text    │                                               │ User Query & Code     │
    │ (English & Arabic)    │                                               │ Context               │
    └───────────┬───────────┘                                               └───────────┬───────────┘
                │                                                                       │
                ▼                                                                       ▼
    ┌───────────────────────┐                                               ┌───────────────────────┐
    │ Faster-Whisper        │                                               │ Intent Classification │
    │ Speech-to-Text        │                                               │ (EXPLAIN vs GENERATE) │
    └───────────┬───────────┘                                               └───────────┬───────────┘
                │                                                                       │
                ▼                                                         ┌─────────────┴─────────────┐
    ┌───────────────────────┐                                             │                           │
    │ Transcript Correction │                                             ▼                           ▼
    │ (LLM refinement)      │                                    ┌─────────────────┐       ┌──────────────────┐
    └───────────┬───────────┘                                    │  EXPLAIN_CODE   │       │  GENERATE_CODE   │
                │                                                │ (No RAG, Direct)│       │ (Chroma RAG)     │
                ▼                                                └────────┬────────┘       └────────┬─────────┘
    ┌───────────────────────┐                                             │                         │
    │ LLM SQL Generation    │                                             ▼                         ▼
    │ (SQLite syntax)       │                                        ┌─────────┐            ┌───────────────┐
    └───────────┬───────────┘                                        │ Response│            │Relevance Check│
                │                                                    └─────────┘            └───────┬───────┘
                ▼                                                                                   │
    ┌───────────────────────┐                                                         ┌─────────────┴────────────┐
    │ SQLite3 Engine        │                                                         │                          │
    │ Execution & Results   │                                                         ▼                          ▼
    └───────────┬───────────┘                                                ┌────────────────┐        ┌─────────────────┐
                │                                                            │   RELEVANT     │        │  NOT_RELEVANT   │
                ▼                                                            │(Code Generator)│        │(Feedback Loop)  │
    ┌───────────────────────┐                                                └───────┬────────┘        └────────┬────────┘
    │ LLM Explanation       │                                                        │                          │
    │ (English / Arabic)    │                                                        ▼                          ▼
    └───────────────────────┘                                                ┌────────────────┐        ┌─────────────────┐
                                                                             │ Subprocess Code│        │ User Solution   │
                                                                             │ Execution Tool │        │ Saved to Chroma │
                                                                             └────────────────┘        └─────────────────┘
```

---

## Project Structure

```text
main.py                             FastAPI main application entry point (routers, CORS, OpenAPI)
requirements.txt                    Python dependencies (FastAPI, Uvicorn, Faster-Whisper, LangChain, etc.)
src/
  config/
    config.py                       Central environment-driven configuration
  core/
    llm_client.py                   LLM completion & streaming interface (OpenRouter/OpenAI/LangChain)
    classifier.py                   LLM-based Intent Classifier (EXPLAIN_CODE vs GENERATE_CODE)
    router.py                       Routes intent -> ExplainPipeline / GeneratePipeline
  tools/
    data_analyzer.py                SQLiteDataAnalyzer: CSV ingestion, LLM SQL generation (EN/AR), SQLite3 execution & LLM result explanation
    voice_transcript.py             Faster-Whisper speech-to-text model wrapper
    code_executor.py                Sandboxed subprocess code runner with timeout, stdout/stderr capture
  utils/
    transcription_correction.py     LLM-based speech transcript correction and domain refinement
  pipelines/
    explain_pipeline.py             Route 1: Code Explanation (Direct LLM, No RAG)
    generate_pipeline.py            Route 2: Code Generation (RAG + Relevance Check + Code Generation)
  rag/
    vector_store.py                 ChromaVectorStore wrapper: text chunking, embeddings, storage, search
    retriever.py                    Top-k similarity retriever used by GeneratePipeline
    relevance_checker.py            LLM Relevance Evaluator guardrail against hallucinations
    feedback_store.py              Stores user-contributed solutions into Chroma vector DB
  memory/
    conversation_memory.py          SQLite-backed long-term conversation history & preference tracking
  routers/
    __init__.py                     Exports all component router modules
    voice.py                        Speech-to-text, audio saving, file management API
    data_analysis.py                Dataset upload, schema inspection, English/Arabic text & voice SQL data analysis API
    assistant.py                    AI Coding Assistant chat, intent classification, & feedback learning API
    code.py                         Python code execution API
    knowledge.py                    Chroma vector DB stats, document insertion, & similarity search API
    memory.py                       Conversation memory history & preferences management API
tests/
  test_fastapi_endpoints.py         Automated test suite verifying all FastAPI routers & endpoints
data/
  audio_records/                    Locally saved voice recording files
  datasets/                         SQLite database storage (`analysis_db.sqlite3`)
  chroma_db/                        Persisted Chroma vector database
```

---

## FastAPI Routers & Endpoint Reference

### 1. Voice Processing (`/api/voice`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/voice/transcribe` | Transcribe voice audio via Faster-Whisper and optionally correct errors with LLM |
| `POST` | `/api/voice/save` | Save uploaded audio file locally to `data/audio_records/` |
| `GET` | `/api/voice/saved-files` | List all saved audio files with metadata (size, date) |
| `DELETE` | `/api/voice/saved-files/{file_name}` | Delete a saved audio file |

### 2. Data Analysis (`/api/analysis`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analysis/upload-dataset` | Ingest CSV dataset into an SQLite database table |
| `GET` | `/api/analysis/tables` | Get database schema, table structures, and sample rows |
| `POST` | `/api/analysis/query-text` | Natural language text query (**English & Arabic**) $\rightarrow$ LLM SQL $\rightarrow$ SQLite3 execution $\rightarrow$ Result table & LLM explanation |
| `POST` | `/api/analysis/query-voice` | Voice speech audio (**English & Arabic**) $\rightarrow$ Faster-Whisper $\rightarrow$ Correction $\rightarrow$ LLM SQL $\rightarrow$ SQLite3 execution $\rightarrow$ Result table & LLM explanation |

### 3. AI Coding Assistant (`/api/assistant`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/assistant/chat` | Query coding assistant: intent classification $\rightarrow$ Explain/Generate pipeline execution $\rightarrow$ Code blocks & memory update |
| `POST` | `/api/assistant/feedback` | Submit user solution for `NOT_RELEVANT` queries to learn into Chroma DB |

### 4. Code Execution Tool (`/api/code`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/code/execute` | Execute Python code in an isolated subprocess with timeout and output capture |

### 5. Knowledge Base RAG (`/api/knowledge`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/knowledge/stats` | Get Chroma vector collection document/chunk counts |
| `POST` | `/api/knowledge/documents` | Insert custom document into Chroma vector store |
| `POST` | `/api/knowledge/search` | Perform top-$k$ similarity search in Chroma vector store |

### 6. Conversation Memory (`/api/memory`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/memory` | Retrieve conversation turns and inferred language/framework preferences |
| `POST` | `/api/memory/clear` | Clear conversation history and reset preferences |

---

## Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set your API key:
```env
PROVIDER_API_KEY=sk-...
MODEL_NAME=gpt-4o-mini
```

### 3. Seed starter knowledge base (Optional)
```bash
python scripts/seed_knowledge_base.py
```

### 4. Launch FastAPI Application
```bash
uvicorn main:app --reload --port 8000
```

### 5. Interactive API Documentation
Open your browser and navigate to:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 6. Run Test Suite
```bash
python tests/test_fastapi_endpoints.py
```
