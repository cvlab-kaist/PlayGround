"""V2 pool and pixel inference adapters. No model execution or implicit repair."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from .compat import is_role6, strict_json_loads
from .metric import count_words


def clip_region(region: dict, width: float, height: float) -> tuple[list[float], bool]:
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v <= 0
        for v in (width, height)
    ):
        raise ValueError("Canvas dimensions must be positive finite numbers")
    if set(region) != {"left", "top", "width", "height"}:
        raise ValueError("Unexpected region keys")
    values = [region[key] for key in ("left", "top", "width", "height")]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in values
    ):
        raise ValueError("Non-finite or nonnumeric coordinates")
    left, top, w, h = values
    if w < 0 or h < 0:
        raise ValueError("Negative region size")
    x1, y1 = min(width, max(0, left)), min(height, max(0, top))
    x2, y2 = min(width, max(0, left + w)), min(height, max(0, top + h))
    clipped = [x1, y1, x2 - x1, y2 - y1]
    return [
        x1 / width,
        y1 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ], clipped != values


def load_pool_records(pool_bytes: bytes) -> list[dict[str, Any]]:
    """Normalize pool pixel regions; oracle regions must already be in canvas."""
    train = strict_json_loads(pool_bytes.decode())
    if not isinstance(train, list) or not train:
        raise ValueError("Pool must be a nonempty JSON array")
    records = []
    for row in train:
        canvas = row["canvas"]
        boxes = []
        for group in row["groups"]:
            box, changed = clip_region(
                group["group_canvas_region"], canvas["width"], canvas["height"]
            )
            if changed:
                raise ValueError("Train pool contains out-of-canvas region")
            boxes.append(box)
        records.append(
            dict(
                id=row["design_id"],
                boxes=boxes,
                roles=[group["role"] for group in row["groups"]],
                texts=row["template_texts"],
                counts=[
                    count_words(row["template_texts"]),
                    row["element_kind_counts"]["image"],
                ],
                aspect=canvas["width"] / canvas["height"],
            )
        )
    return records


def load_records(
    prediction_bytes: bytes, pool_bytes: bytes, *, context_root: Path | None = None
) -> tuple[list[dict[str, Any]], int, list[str], list[str], dict[str, str]]:
    """Return train-then-query records and clipping/supplied-salvage provenance."""
    rows = strict_json_loads(prediction_bytes.decode())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Inference and pool must be nonempty JSON arrays")
    records = load_pool_records(pool_bytes)
    train_count = len(records)
    salvage_ids, clip_ids, context_hashes = [], [], {}
    for index, row in enumerate(rows):
        if row["index"] != index or row["status"] != "ok":
            raise ValueError("Incomplete or unordered inference")
        context_path = Path(row["source_context_path"])
        if context_root is not None and not context_path.is_absolute():
            context_path = context_root / context_path
        raw = context_path.read_bytes()
        context_hashes[str(context_path)] = hashlib.sha256(raw).hexdigest()
        context = strict_json_loads(raw.decode())
        canvas, elements = context["canvas"], context["elements"]
        if len({e["index"] for e in elements}) != len(elements):
            raise ValueError("Duplicate element ID")
        if any(e["kind"] not in {"text", "image"} for e in elements):
            raise ValueError("Unexpected element kind")
        field = "prediction_salvaged" if row.get("truncated") else "prediction"
        prediction = strict_json_loads(row[field])
        if field == "prediction_salvaged":
            salvage_ids.append(row["id"])
        if set(prediction) != {"groups"} or not prediction["groups"]:
            raise ValueError("Invalid prediction schema")
        boxes, roles, changed_any = [], [], False
        for i, group in enumerate(prediction["groups"]):
            if (
                set(group)
                != {"group_id", "role", "grouping_reason", "group_canvas_region"}
                or type(group["group_id"]) is not int
                or group["group_id"] != i
                or not is_role6(group["role"])
                or not isinstance(group["grouping_reason"], str)
                or not group["grouping_reason"].strip()
            ):
                raise ValueError(f"Invalid group: {row['id']}")
            box, changed = clip_region(
                group["group_canvas_region"], canvas["width"], canvas["height"]
            )
            boxes.append(box)
            roles.append(group["role"])
            changed_any |= changed
        if changed_any:
            clip_ids.append(row["id"])
        records.append(
            dict(
                id=row["id"],
                boxes=boxes,
                roles=roles,
                texts=[
                    e["text"].strip()
                    for e in elements
                    if e["kind"] == "text" and e["text"].strip()
                ],
                counts=[
                    count_words([e["text"] for e in elements if e["kind"] == "text"]),
                    sum(e["kind"] == "image" for e in elements),
                ],
                aspect=canvas["width"] / canvas["height"],
            )
        )
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs or overlapping train/test population")
    return records, train_count, salvage_ids, clip_ids, context_hashes
