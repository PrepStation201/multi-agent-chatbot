"""TakeOne AI backend configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Google AI Studio (Gemini) — preferred when set.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
# Prefer flash-lite on free tier; gemini-2.0-flash often has limit:0 on free tier.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
# Agents use fast template answers; supervisor does one LLM call (saves quota).
USE_LLM_FOR_AGENTS = os.getenv("USE_LLM_FOR_AGENTS", "false").lower() in {
    "1",
    "true",
    "yes",
}

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # auto | google | openai
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")  # huggingface | openai
HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

CSV_FILES = {
    "budget": DATA_DIR / "film_budget.csv",
    "schedule": DATA_DIR / "shooting_schedule.csv",
    "legal": DATA_DIR / "legal_location_agreements.csv",
    "contracts": DATA_DIR / "talent_contracts.csv",
    "roster": DATA_DIR / "talent_availability_roster.csv",
}

# Text-heavy columns ingested into the vector store for semantic RAG.
RAG_TEXT_COLUMNS: dict[str, list[str]] = {
    "film_budget.csv": ["description", "notes"],
    "shooting_schedule.csv": [
        "scene_description",
        "equipment_notes",
        "cast_required",
        "location_name",
    ],
    "legal_location_agreements.csv": [
        "location_name",
        "permitted_days",
        "permitted_hours",
        "noise_restrictions",
        "governing_law",
        "notes",
    ],
    "talent_contracts.csv": [
        "talent_name",
        "role",
        "stunt_work_permitted",
        "intimacy_coordinator_required",
        "notes",
    ],
    "talent_availability_roster.csv": [
        "talent_name",
        "blackout_dates",
        "conflict_reason",
        "conflict_with_project",
        "notes",
    ],
}

CHROMA_COLLECTION = "takeone_production"
