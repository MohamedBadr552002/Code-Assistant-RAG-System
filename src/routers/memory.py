"""
Conversation Memory Router.

Endpoints for managing conversation history, user preferences, and memory clearing.
"""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter
from pydantic import BaseModel

from src.memory.conversation_memory import ConversationMemory

router = APIRouter(prefix="/api/memory", tags=["Conversation Memory"])

_memory: Optional[ConversationMemory] = None


def get_memory() -> ConversationMemory:
    global _memory
    if _memory is None:
        _memory = ConversationMemory()
    return _memory


@router.get("")
async def get_conversation_memory():
    """Retrieve full conversation history, turn count, and user preferences."""
    memory = get_memory()
    history_turns = [
        {
            "role": turn.role,
            "content": turn.content,
            "intent": turn.intent,
            "code": turn.code
        }
        for turn in memory.history
    ]
    return {
        "total_turns": len(memory.history),
        "preferences_summary": memory.preferences_summary(),
        "preferences": {
            "language": memory.preferences.language,
            "framework": memory.preferences.framework
        },
        "history": history_turns
    }


@router.post("/clear")
async def clear_conversation_memory():
    """Clear conversation history and reset user preferences."""
    memory = get_memory()
    memory.clear()
    return {"message": "Conversation memory and preferences successfully cleared."}
