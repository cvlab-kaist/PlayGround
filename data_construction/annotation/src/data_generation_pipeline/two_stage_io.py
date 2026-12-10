"""Atomic persistence helpers for the two-stage generation pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    atomic_write_bytes(path, data + b"\n")


def cleanup_partial_files(directory: Path) -> None:
    if not directory.exists():
        return
    for path in directory.iterdir():
        if path.name.startswith(".") and ".tmp." in path.name:
            path.unlink(missing_ok=True)


def load_durable_json(path: Path) -> dict[str, Any] | None:
    """Load the durable JSON target only; ignore sibling temp files."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"durable JSON is not an object: {path}")
    return payload
