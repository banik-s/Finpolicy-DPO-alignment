"""Centralized configuration and device detection for the Expense Policy DPO service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from app.policy_rules import (
    MEAL_CAP_USD,
    SPLIT_SPEND_THRESHOLD_USD,
    VAT_TOLERANCE,
    VAT_TRN_REQUIRED_MIN_USD,
)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

__all__ = [
    "REPO_ROOT",
    "MEAL_CAP_USD",
    "SPLIT_SPEND_THRESHOLD_USD",
    "VAT_TRN_REQUIRED_MIN_USD",
    "VAT_TOLERANCE",
    "Settings",
    "detect_device",
    "get_settings",
]


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def detect_device(mock_mode: bool = False) -> str:
    """Detect compute device ('mock', 'cuda', 'mps', or 'cpu')."""
    if mock_mode:
        return "mock"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and repo defaults."""

    repo_root: Path
    data_dir: Path
    adapters_dir: Path
    adapter_registry_path: Path
    logs_dir: Path
    db_path: Path
    training_history_path: Path
    export_dpo_path: Path
    base_model_id: str
    mock_mode: bool
    api_host: str
    api_port: int
    max_new_tokens: int
    temperature: float


def get_settings() -> Settings:
    """Build Settings from environment variables (loading .env if present)."""
    load_dotenv(REPO_ROOT / ".env", override=False)

    data_dir = REPO_ROOT / "data"
    adapters_dir = Path(os.getenv("ADAPTERS_DIR", str(REPO_ROOT / "adapters")))
    logs_dir = Path(os.getenv("LOGS_DIR", str(REPO_ROOT / "logs")))
    db_path = Path(os.getenv("DB_PATH", str(logs_dir / "app.db")))
    export_dpo_path = Path(
        os.getenv("EXPORT_DPO_PATH", str(data_dir / "curated_dpo_pairs.jsonl"))
    )

    return Settings(
        repo_root=REPO_ROOT,
        data_dir=data_dir,
        adapters_dir=adapters_dir,
        adapter_registry_path=adapters_dir / "registry.json",
        logs_dir=logs_dir,
        db_path=db_path,
        training_history_path=logs_dir / "training_history.jsonl",
        export_dpo_path=export_dpo_path,
        base_model_id=os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"),
        mock_mode=_parse_bool(os.getenv("MOCK_MODE"), default=False),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "320")),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
    )

