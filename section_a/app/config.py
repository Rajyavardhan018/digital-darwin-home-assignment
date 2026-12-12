"""Environment configuration for Kosh Finance multi-agent system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SECTION_A_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_db: Path
    docs_dir: Path
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    max_llm_calls_per_case: int = 10
    mcp_tool_retries: int = 1
    llm_max_retries: int = 5
    llm_min_interval_sec: float = 0.0
    case_delay_sec: float = 0.0


def load_settings() -> Settings:
    load_dotenv(SECTION_A_DIR / ".env", override=False)
    default_db = SECTION_A_DIR / "data" / "kosh.db"
    default_docs = SECTION_A_DIR / "data" / "docs"
    return Settings(
        data_db=Path(os.environ.get("DATA_DB") or default_db),
        docs_dir=Path(os.environ.get("DOCS_DIR") or default_docs),
        llm_base_url=(os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").strip(),
        llm_api_key=(os.environ.get("LLM_API_KEY") or "").strip(),
        llm_model=(os.environ.get("LLM_MODEL") or "gpt-4o-mini").strip(),
        max_llm_calls_per_case=min(10, int(os.environ.get("MAX_LLM_CALLS_PER_CASE", "10"))),
        mcp_tool_retries=int(os.environ.get("MCP_TOOL_RETRIES", "1")),
        llm_max_retries=int(os.environ.get("LLM_MAX_RETRIES", "5")),
        llm_min_interval_sec=float(os.environ.get("LLM_MIN_INTERVAL_SEC", "0.0")),
        case_delay_sec=float(os.environ.get("CASE_DELAY_SEC", "0.0")),
    )
