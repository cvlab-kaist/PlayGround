"""The few helpers the OpenAI Stage1/Stage2 scripts share: input rows, metadata, the dotenv file
holding the API key, image data URLs, and the chat-completions payload."""
from __future__ import annotations

import base64
import json
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_generation_pipeline.qwen_image_input import pad_image_for_qwen_processor  # noqa: E402


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"invalid dotenv entry at {path}:{line_number}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"invalid dotenv key at {path}:{line_number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("input must contain JSON objects")
    return rows


def _load_metadata_records(path: Path | None) -> dict[str, Mapping[str, Any]]:
    if path is None or not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", payload) if isinstance(payload, dict) else None
    if not isinstance(records, dict):
        raise ValueError("metadata index must be an object or contain object-valued records")
    return {str(key): value for key, value in records.items() if isinstance(value, Mapping)}


def _enrich_context_metadata(context: dict[str, Any], record: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    if not record:
        return context, False
    enriched = dict(context)
    raw_metadata = enriched.get("metadata")
    if raw_metadata is not None and not isinstance(raw_metadata, Mapping):
        raise ValueError("context.metadata must be an object when supplied")
    metadata = dict(raw_metadata or {})
    matched = False
    for key in ("title", "intention"):
        if key not in enriched and isinstance(record.get(key), str) and record[key].strip():
            enriched[key] = record[key].strip()
            matched = True
        if key not in metadata and isinstance(record.get(key), str) and record[key].strip():
            metadata[key] = record[key].strip()
            matched = True
    if metadata:
        enriched["metadata"] = metadata
    return enriched, matched


def _image_data_url(path: Path, *, max_side: int | None) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"image does not exist: {path}")
    with Image.open(path) as image:
        image.load()
        working = image.convert("RGBA")
        if max_side and max_side > 0 and max(working.size) > max_side:
            ratio = max_side / float(max(working.size))
            working = working.resize(
                (max(1, round(working.width * ratio)), max(1, round(working.height * ratio))),
                Image.Resampling.LANCZOS,
            )
        padded = pad_image_for_qwen_processor(working, image_module=Image)
        buffer = BytesIO()
        padded.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _user_message(prompt: str, image_urls: Sequence[str]) -> list[dict[str, Any]]:
    marker = "<image>"
    if marker not in prompt:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(
            {"type": "image_url", "image_url": {"url": url}} for url in image_urls
        )
        return [{"role": "user", "content": content}]

    text_parts = prompt.split(marker)
    expected = len(text_parts) - 1
    if expected != len(image_urls):
        raise ValueError(
            f"prompt contains {expected} image markers but {len(image_urls)} image paths were supplied"
        )
    content = []
    for index, text_part in enumerate(text_parts):
        if text_part:
            content.append({"type": "text", "text": text_part})
        if index < expected:
            content.append(
                {"type": "image_url", "image_url": {"url": image_urls[index]}}
            )
    return [{"role": "user", "content": content}]


def _completion_payload(
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    json_schema: Mapping[str, Any] | None = None,
    json_schema_name: str | None = None,
) -> dict[str, Any]:
    if (json_schema is None) != (json_schema_name is None):
        raise ValueError("json_schema and json_schema_name must be supplied together")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens" if provider == "openai" else "max_tokens": max_tokens,
        "response_format": (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema_name,
                    "strict": True,
                    "schema": dict(json_schema),
                },
            }
            if json_schema is not None
            else {"type": "json_object"}
        ),
    }
    if provider == "vllm":
        payload.update(
            temperature=0 if temperature is None else temperature,
            top_p=1 if top_p is None else top_p,
            seed=0 if seed is None else seed,
            chat_template_kwargs={"enable_thinking": False},
        )
    return payload
