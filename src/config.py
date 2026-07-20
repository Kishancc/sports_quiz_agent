"""
Centralized configuration and environment variable loading.
Keeps API keys and paths in one place so nothing is hardcoded elsewhere.
"""

import os
from dotenv import load_dotenv

# Load variables from a .env file in the project root (if present)
load_dotenv()

# --- LLM configuration ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Backward-compatible aliases for any existing code paths
OPENAI_API_KEY = GROQ_API_KEY
OPENAI_MODEL = GROQ_MODEL

# --- Storage / data paths ---
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
SPORTS_FACTS_PATH = os.getenv("SPORTS_FACTS_PATH", "./data/sports_facts.json")
CHROMA_COLLECTION_NAME = "sports_history"

# --- Web search configuration ---
WEB_SEARCH_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "3"))

# --- Quiz generation defaults ---
DEFAULT_NUM_QUESTIONS = 5
SUPPORTED_SPORTS = ["Cricket", "Football", "Tennis", "Badminton", "Basketball"]
DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]


def is_configured() -> bool:
    """Returns True only if a usable Groq API key is present."""
    return bool(GROQ_API_KEY and GROQ_API_KEY.strip())
