"""
Central configuration for the AI Coding Assistant.
All tunable parameters are read from environment variables (with sane
defaults) so the app can be configured without touching code.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    provider_api_key: str = os.getenv("PROVIDER_API_KEY", "")
    #anthropic_api_key: str = os.getenv("PROVIDER_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", os.getenv("ANTHROPIC_MODEL", "gpt-4o-mini"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2048"))

    # --- Chroma / RAG ---
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "coding_knowledge")
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "4"))

    # --- Code execution ---
    code_execution_timeout: int = int(os.getenv("CODE_EXECUTION_TIMEOUT", "10"))

    # --- Memory ---
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "12"))


settings = Settings()
