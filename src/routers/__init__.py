"""
FastAPI Routers Package.

Exports all component routers for inclusion into the main FastAPI application.
"""

from src.routers.voice import router as voice_router
from src.routers.data_analysis import router as data_analysis_router
from src.routers.assistant import router as assistant_router
from src.routers.code import router as code_router
from src.routers.knowledge import router as knowledge_router
from src.routers.memory import router as memory_router

__all__ = [
    "voice_router",
    "data_analysis_router",
    "assistant_router",
    "code_router",
    "knowledge_router",
    "memory_router",
]
