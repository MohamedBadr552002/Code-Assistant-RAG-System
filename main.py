"""
FastAPI Backend Application Entry Point.

Integrates all system components via modular routers:
- Voice processing & speech-to-text (Faster-Whisper + Transcript Correction)
- Voice & Text Data Analysis (Natural Language to SQLite SQL with execution & explanation, English + Arabic support)
- AI Coding Assistant (Intent Classification -> Explain/Generate Pipelines with RAG & Relevance Guardrail)
- Code Execution Tool (Subprocess Python Code Execution)
- Knowledge Base Vector Store (Chroma RAG management)
- Conversation Memory (SQLite-backed history & preference management)

Run locally using:
    uvicorn main:app --reload --port 8000
"""

import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.routers import (
    voice_router,
    data_analysis_router,
    assistant_router,
    code_router,
    knowledge_router,
    memory_router,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Voice-Based Data Analysis & AI Coding Assistant System",
    description=(
        "Comprehensive FastAPI backend integrating Voice Processing, "
        "Arabic & English Data Analytics with SQLite3, AI Coding Assistant (RAG), "
        "Code Runner, Chroma Vector Store, and Conversation Memory."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register All Router Modules
app.include_router(voice_router)
app.include_router(data_analysis_router)
app.include_router(assistant_router)
app.include_router(code_router)
app.include_router(knowledge_router)
app.include_router(memory_router)


@app.get("/", tags=["Health Check"])
async def root():
    """Health check and API catalog root endpoint."""
    return {
        "status": "online",
        "service": "Voice-Based Data Analysis & AI Coding Assistant API",
        "documentation": "/docs",
        "endpoints": {
            "voice": "/api/voice",
            "data_analysis": "/api/analysis",
            "assistant": "/api/assistant",
            "code_runner": "/api/code",
            "knowledge_base": "/api/knowledge",
            "memory": "/api/memory"
        }
    }


if __name__ == "__main__":
    logger.info("Starting FastAPI server on http://0.0.0.0:8000")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
