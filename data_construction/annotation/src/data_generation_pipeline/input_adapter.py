"""Strict adapters for supported two-stage generation input formats."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import PipelineValidationError


CRELLO_CURATED_KEYS = {"id", "image", "conversations", "render_image", "render_text"}
_DATA_ROOT = Path(os.environ.get("PLAYGROUND_DATA")
                  or Path(__file__).resolve().parents[4] / "data")
DEFAULT_CRELLO_IMAGE_ROOT = _DATA_ROOT / "images" / "crello_images"
DEFAULT_CRELLO_GT_ROOT = _DATA_ROOT / "images" / "crello_images_revised"
_CANVAS_PREFIX = re.compile(
    r"^A poster of canvas width (?P<width>\d+)px, canvas height (?P<height>\d+)px\."
)


@dataclass(frozen=True)
class NormalizedInputRow:
    """Canonical sample fields consumed by prompting, rendering, and visualization."""

    sample_id: str
    context: dict[str, Any]
    gt_image: Path

    def as_mapping(self) -> dict[str, Any]:
        return {
            "design_id": self.sample_id,
            "gt_image": str(self.gt_image),
            "context": self.context,
        }


def normalize_input_row(
    row: Mapping[str, Any],
    *,
    input_base: Path,
    crello_image_root: Path,
    crello_gt_root: Path | None = None,
) -> NormalizedInputRow:
    """Normalize one canonical row or one ``*_curated_final.json`` Crello row.

    Format detection is structural. Malformed rows are rejected rather than repaired.
    """

    if CRELLO_CURATED_KEYS.issubset(row):
        image_root = crello_image_root.resolve()
        gt_root = image_root if crello_gt_root is None else crello_gt_root.resolve()
        return _normalize_crello_curated_row(row, image_root, gt_root)
    return _normalize_canonical_row(row, input_base.resolve())


def _normalize_canonical_row(
    row: Mapping[str, Any], input_base: Path
) -> NormalizedInputRow:
    context = row.get("context", row)
    if not isinstance(context, dict):
        raise ValueError("row.context must be an object")
    gt_value = row.get("gt_image") or row.get("gt_path") or row.get("overlay_path")
    if not gt_value:
        raise ValueError("each row needs gt_image (or gt_path/overlay_path)")
    sample_id = str(
        row.get("design_id")
        or context.get("design_id")
        or row.get("id")
        or f"sample_{id(row)}"
    )
    return NormalizedInputRow(
        sample_id=sample_id,
        context=context,
        gt_image=_resolve_path(str(gt_value), input_base),
    )


def _normalize_crello_curated_row(
    row: Mapping[str, Any], image_root: Path, gt_root: Path
) -> NormalizedInputRow:
    sample_id = row.get("id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise PipelineValidationError("curated row id must be a non-empty string")

    render_images = _string_list(row.get("render_image"), "render_image")
    render_text = _string_list(row.get("render_text"), "render_text", allow_empty=True)
    if not render_images or len(render_images) != len(render_text):
        raise PipelineValidationError(
            "curated render_image and render_text must be non-empty equal-length lists"
        )

    conversations = row.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise PipelineValidationError("curated conversations must be a non-empty list")
    first_message = conversations[0]
    if (
        not isinstance(first_message, Mapping)
        or first_message.get("from") != "human"
        or not isinstance(first_message.get("value"), str)
    ):
        raise PipelineValidationError("curated conversations must start with a human message")
    canvas = _parse_canvas(first_message["value"])
    layout_by_index = _parse_layout_elements(conversations, len(render_text))

    elements: list[dict[str, Any]] = []
    for index, (relative_image, text) in enumerate(zip(render_images, render_text)):
        layout = layout_by_index[index]
        asset_path = _resolve_curated_asset(relative_image, image_root, sample_id)
        kind = "text" if text.strip() else "image"
        element = {
            "index": index,
            "kind": kind,
            "text": text,
            "image": str(asset_path),
            "bbox": {
                "left": layout["left"],
                "top": layout["top"],
                "width": layout["width"],
                "height": layout["height"],
            },
            "order": layout["order"],
            "angle": _numeric(layout.get("angle", 0), "angle"),
        }
        if kind == "text":
            element["text_style"] = _parse_text_style(layout)
        elements.append(element)

    design_dir = image_root / sample_id
    return NormalizedInputRow(
        sample_id=sample_id,
        context={
            "design_id": sample_id,
            "canvas": canvas,
            "elements": elements,
            "asset_dir": str(design_dir),
        },
        gt_image=gt_root / sample_id / "layer_4.png",
    )


def _parse_canvas(message: str) -> dict[str, int]:
    match = _CANVAS_PREFIX.match(message)
    if not match:
        raise PipelineValidationError("curated first message has no valid canvas preamble")
    width = int(match.group("width"))
    height = int(match.group("height"))
    if width <= 0 or height <= 0:
        raise PipelineValidationError("curated canvas dimensions must be positive")
    return {"width": width, "height": height}


def _parse_layout_elements(
    conversations: Sequence[Any], element_count: int
) -> dict[int, dict[str, Any]]:
    if len(conversations) % 2:
        raise PipelineValidationError("curated conversations must contain complete human/GPT pairs")
    parsed: dict[int, dict[str, Any]] = {}
    for offset, message in enumerate(conversations):
        if not isinstance(message, Mapping):
            raise PipelineValidationError("curated conversation entries must be objects")
        expected_role = "human" if offset % 2 == 0 else "gpt"
        if message.get("from") != expected_role or not isinstance(message.get("value"), str):
            raise PipelineValidationError(
                "curated conversations must alternate human and gpt string messages"
            )
        if expected_role == "human":
            continue
        for value in _decode_concatenated_objects(message["value"]):
            if not value:
                continue
            required = {"index", "order", "left", "top", "width", "height"}
            if not required.issubset(value):
                raise PipelineValidationError("curated layout element is missing required fields")
            index = value["index"]
            if type(index) is not int or index < 0 or index >= element_count:
                raise PipelineValidationError("curated layout element index is invalid")
            if index in parsed:
                raise PipelineValidationError("curated layout contains a duplicate element index")
            for key in ("order", "left", "top", "width", "height"):
                _numeric(value[key], key)
            parsed[index] = dict(value)
    if set(parsed) != set(range(element_count)):
        raise PipelineValidationError(
            "curated layout responses must exactly cover every render element"
        )
    return parsed


def _parse_text_style(layout: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "font",
        "font_size",
        "color",
        "text_align",
        "capitalize",
        "letter_spacing",
        "line_height",
    }
    if not required.issubset(layout):
        raise PipelineValidationError("curated text layout is missing style fields")
    font = layout["font"]
    if not isinstance(font, str) or not font.strip():
        raise PipelineValidationError("curated text font must be a non-empty string")
    text_align = layout["text_align"]
    if text_align not in {"left", "center", "right"}:
        raise PipelineValidationError("curated text_align is invalid")
    capitalize = layout["capitalize"]
    if capitalize not in {"true", "false"}:
        raise PipelineValidationError("curated capitalize must be true or false")
    color = layout["color"]
    if (
        not isinstance(color, list)
        or len(color) != 3
        or any(
            isinstance(component, bool) or not isinstance(component, (int, float))
            for component in color
        )
    ):
        raise PipelineValidationError("curated text color must be a numeric RGB triplet")
    font_size = _numeric(layout["font_size"], "font_size")
    line_height = _numeric(layout["line_height"], "line_height")
    if font_size <= 0 or line_height <= 0:
        raise PipelineValidationError("curated text font_size and line_height must be positive")
    return {
        "font": font,
        "font_size": font_size,
        "color": list(color),
        "text_align": text_align,
        "capitalize": capitalize == "true",
        "letter_spacing": _numeric(layout["letter_spacing"], "letter_spacing"),
        "line_height": line_height,
    }


def _numeric(value: Any, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineValidationError(f"curated layout element {label} must be numeric")
    return value


def _decode_concatenated_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    values: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        try:
            value, cursor = decoder.raw_decode(text, cursor)
        except json.JSONDecodeError as exc:
            raise PipelineValidationError("curated GPT layout response is malformed JSON") from exc
        if not isinstance(value, dict):
            raise PipelineValidationError("curated GPT layout response must contain JSON objects")
        values.append(value)
    return values


def _string_list(value: Any, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise PipelineValidationError(f"curated {label} must be a list of strings")
    if not allow_empty and any(not item for item in value):
        raise PipelineValidationError(f"curated {label} paths must be non-empty")
    return list(value)


def _resolve_curated_asset(relative: str, image_root: Path, sample_id: str) -> Path:
    path = Path(relative).expanduser()
    resolved = path if path.is_absolute() else image_root / path
    expected_dir = (image_root / sample_id).resolve()
    resolved = resolved.resolve()
    try:
        resolved.relative_to(expected_dir)
    except ValueError as exc:
        raise PipelineValidationError(
            "curated render_image must resolve inside its design asset directory"
        ) from exc
    return resolved


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()
