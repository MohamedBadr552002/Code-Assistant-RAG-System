"""
AI Coding Assistant Router.

Endpoints for intent classification, code explanation (no RAG),
code generation (RAG + relevance guardrail), and feedback learning loop.
"""

import re
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.core.llm_client import LLMClient
from src.core.classifier import IntentClassifier, Intent
from src.memory.conversation_memory import ConversationMemory
from src.rag.vector_store import ChromaVectorStore
from src.rag.retriever import Retriever
from src.rag.relevance_checker import RelevanceChecker
from src.rag.feedback_store import FeedbackStore
from src.pipelines.explain_pipeline import ExplainPipeline
from src.pipelines.generate_pipeline import GeneratePipeline
from src.core.router import Router

router = APIRouter(prefix="/api/assistant", tags=["AI Coding Assistant"])

CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)

# Backend components state container
_backend: Optional[Dict[str, Any]] = None


def get_backend() -> Dict[str, Any]:
    global _backend
    if _backend is None:
        llm = LLMClient()
        classifier = IntentClassifier(llm)
        vector_store = ChromaVectorStore()
        retriever = Retriever(vector_store)
        relevance_checker = RelevanceChecker(llm)
        feedback_store = FeedbackStore(vector_store)
        explain_pipeline = ExplainPipeline(llm)
        generate_pipeline = GeneratePipeline(llm, retriever, relevance_checker)
        backend_router = Router(explain_pipeline, generate_pipeline)
        memory = ConversationMemory()

        _backend = {
            "llm": llm,
            "classifier": classifier,
            "vector_store": vector_store,
            "feedback_store": feedback_store,
            "router": backend_router,
            "memory": memory,
        }
    return _backend


class ChatRequest(BaseModel):
    query: str
    code_context: Optional[str] = None
    voice_record_id: Optional[str] = None


class ChatResponse(BaseModel):
    intent: str
    content: str
    code_blocks: List[str]
    needs_feedback: bool
    retrieved_context: Optional[str] = None
    memory_summary: str


class FeedbackRequest(BaseModel):
    original_query: str
    user_solution: str


class FeedbackResponse(BaseModel):
    status: str
    inserted_ids: List[str]
    message: str


@router.post("/chat", response_model=ChatResponse)
async def chat_with_assistant(request: ChatRequest):
    """
    Query the AI Coding Assistant.
    Flow: Intent Classification -> Route to Explain (No RAG) or Generate (RAG + Relevance Check).
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    backend = get_backend()
    
    # Get the memory from the backend
    memory: ConversationMemory = backend["memory"]

    full_query = request.query
    if request.code_context:
        full_query = f"{request.query}\n\n```\n{request.code_context}\n```"

    intent: Intent = backend["classifier"].classify(full_query)
    pipeline = backend["router"].get_pipeline(intent)

    memory.add_user_turn(full_query, intent=intent.value)
    history_messages = memory.as_llm_messages()[:-1]
    mem_context = memory.preferences_summary()

    if intent == Intent.EXPLAIN_CODE:
        answer = pipeline.run(full_query, history_messages, mem_context)
        code_blocks = CODE_BLOCK_RE.findall(answer)
        memory.add_assistant_turn(answer, code=code_blocks[0] if code_blocks else None)

        return ChatResponse(
            intent=intent.value,
            content=answer,
            code_blocks=code_blocks,
            needs_feedback=False,
            memory_summary=mem_context
        )

    else:  # Intent.GENERATE_CODE
        gen_result = pipeline.run(full_query, history_messages, mem_context)
        answer = gen_result.content
        needs_feedback = gen_result.status == "NEEDS_FEEDBACK"
        code_blocks = [] if needs_feedback else CODE_BLOCK_RE.findall(answer)
        memory.add_assistant_turn(answer, code=code_blocks[0] if code_blocks else None)

        return ChatResponse(
            intent=intent.value,
            content=answer,
            code_blocks=code_blocks,
            needs_feedback=needs_feedback,
            retrieved_context=gen_result.retrieved_context,
            memory_summary=mem_context
        )


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit user's correct solution when retrieval status was NOT_RELEVANT.
    Stores the solution in Chroma vector DB for future retrieval.
    """
    if not request.original_query.strip() or not request.user_solution.strip():
        raise HTTPException(status_code=400, detail="Original query and user solution must be non-empty")

    backend = get_backend()
    feedback_store: FeedbackStore = backend["feedback_store"]

    inserted_ids = feedback_store.store_user_solution(
        original_query=request.original_query,
        user_solution=request.user_solution
    )

    return FeedbackResponse(
        status="SUCCESS",
        inserted_ids=inserted_ids,
        message="Solution successfully learned and saved into Chroma knowledge base."
    )
