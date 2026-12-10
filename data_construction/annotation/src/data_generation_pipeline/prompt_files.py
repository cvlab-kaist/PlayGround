"""Load and identify checked-in prompt text without embedding prompts in Python."""

from __future__ import annotations

import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = PROJECT_ROOT / "prompts"


def _resolve_prompt(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    if not path.is_absolute():
        path = PROMPT_DIR / path
    return path


def read_prompt(name_or_path: str | Path) -> str:
    path = _resolve_prompt(name_or_path)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {path}")
    return path.read_text(encoding="utf-8")


def prompt_bytes(name_or_path: str | Path) -> bytes:
    path = _resolve_prompt(name_or_path)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {path}")
    return path.read_bytes()


def prompt_sha256(name_or_path: str | Path) -> str:
    return hashlib.sha256(prompt_bytes(name_or_path)).hexdigest()
