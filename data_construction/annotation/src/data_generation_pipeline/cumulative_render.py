"""Cumulative group renderer for the two-stage generation pipeline.

Canonical rows without text layout metadata retain the raster-composite path. Crello
curated rows use their recorded font, size, color, alignment, spacing, line height,
angle, bbox, and source rasters through OpenCOLE/Skia. Stage 1 alone decides grouping
and execution order. Each cumulative state is rebuilt in Stage 1 execution-group
order, while members of each group retain immutable source element ``order``. No
rule-based grouping or GT pixel gate is applied here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

from .errors import PipelineValidationError
from .opencole_canvas import OpenColeCanvas, render_isolated_element_png
from .two_stage_io import atomic_write_bytes, atomic_write_json, cleanup_partial_files


def _canvas_size(context: Mapping[str, Any]) -> tuple[int, int]:
    canvas = context.get("canvas")
    if not isinstance(canvas, Mapping):
        raise PipelineValidationError("context.canvas must be an object")
    try:
        width = int(round(float(canvas["width"])))
        height = int(round(float(canvas["height"])))
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineValidationError("context.canvas needs numeric width and height") from exc
    if width <= 0 or height <= 0:
        raise PipelineValidationError("context canvas dimensions must be positive")
    return width, height


def _elements_by_id(context: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    elements = context.get("elements")
    if not isinstance(elements, list) or not elements:
        raise PipelineValidationError("context.elements must be a non-empty list")
    indexed: dict[int, Mapping[str, Any]] = {}
    for element in elements:
        if not isinstance(element, Mapping) or type(element.get("index")) is not int:
            raise PipelineValidationError("each context element needs an integer index")
        element_id = int(element["index"])
        if element_id in indexed:
            raise PipelineValidationError("context element indices must be unique")
        indexed[element_id] = element
    return indexed


@dataclass(frozen=True)
class CumulativeRenderResult:
    """Paths and metadata produced by cumulative alpha compositing."""

    sample_id: str
    render_dir: Path
    canvas_states: list[Path]
    group_ids: list[int]
    manifest_path: Path


def atomic_save_png(image: Image.Image, path: Path) -> None:
    """Save a PNG atomically in the target directory."""

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    atomic_write_bytes(path, buffer.getvalue())


def _png_over_background(
    payload: bytes,
    *,
    size: tuple[int, int],
    background_rgba: tuple[int, int, int, int],
) -> bytes:
    """Composite a rendered PNG over the explicit canvas background."""

    with Image.open(BytesIO(payload)) as source:
        source.load()
        foreground = source.convert("RGBA")
    if foreground.size != size:
        raise PipelineValidationError("rendered canvas size changed unexpectedly")
    background = Image.new("RGBA", size, background_rgba)
    background.alpha_composite(foreground)
    buffer = BytesIO()
    background.save(buffer, format="PNG")
    return buffer.getvalue()


def _validate_background_rgba(
    value: Sequence[int],
) -> tuple[int, int, int, int]:
    if (
        len(value) != 4
        or any(isinstance(component, bool) or not isinstance(component, int) for component in value)
        or any(component < 0 or component > 255 for component in value)
    ):
        raise PipelineValidationError("canvas background must be four RGBA integers")
    return tuple(value)  # type: ignore[return-value]


def _safe_sample_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return safe or "sample"


def _stage1_execution_group_ids(stage1: Mapping[str, Any]) -> list[int]:
    groups = stage1.get("groups")
    if not isinstance(groups, list) or not groups:
        raise PipelineValidationError("stage1.groups must be a non-empty list")
    group_ids = [int(group["group_id"]) for group in groups]
    if group_ids != list(range(len(group_ids))):
        raise PipelineValidationError("stage1 group IDs must be contiguous from 0")

    execution_order = stage1.get("execution_order")
    if not isinstance(execution_order, list):
        raise PipelineValidationError("stage1.execution_order must be a list")
    ordered: list[int] = []
    for item in execution_order:
        if not isinstance(item, Mapping) or "group_id" not in item:
            raise PipelineValidationError("each execution_order item needs group_id")
        ordered.append(int(item["group_id"]))
    if sorted(ordered) != group_ids:
        raise PipelineValidationError("execution_order must contain every stage1 group exactly once")
    return ordered


def _bbox_left_top(element: Mapping[str, Any]) -> tuple[int, int]:
    bbox = element.get("bbox")
    if not isinstance(bbox, Mapping):
        raise PipelineValidationError("element bbox must be an object for rendering")

    def _num(key: str) -> int:
        try:
            return int(round(float(bbox[key])))
        except (KeyError, TypeError, ValueError) as exc:
            raise PipelineValidationError("element bbox must contain numeric left and top") from exc

    return _num("left"), _num("top")


def rasterize_image_element(
    element: Mapping[str, Any], raster_path: Path
) -> tuple[Image.Image, int, int]:
    """Rasterize an image element with the production bbox/rotation transform."""

    bbox = element.get("bbox")
    if not isinstance(bbox, Mapping):
        raise PipelineValidationError("element bbox must be an object for rendering")
    try:
        width = max(1, int(round(float(bbox["width"]))))
        height = max(1, int(round(float(bbox["height"]))))
        angle = float(element.get("angle", 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise PipelineValidationError(
            "image element bbox dimensions and angle must be numeric"
        ) from exc
    left, top = _bbox_left_top(element)
    with Image.open(raster_path) as source:
        source.load()
        transformed = source.convert("RGBA")
    if transformed.size != (width, height):
        transformed = transformed.resize((width, height), Image.Resampling.BILINEAR)
    if angle:
        rotated = transformed.rotate(
            -angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )
        left += int(round((width - rotated.width) / 2.0))
        top += int(round((height - rotated.height) / 2.0))
        transformed = rotated
    return transformed, left, top


def alpha_composite_clipped(canvas: Image.Image, source: Image.Image, left: int, top: int) -> None:
    """Composite ``source`` at possibly negative coordinates, clipping to canvas."""

    canvas_width, canvas_height = canvas.size
    source_width, source_height = source.size
    dest_left = max(left, 0)
    dest_top = max(top, 0)
    dest_right = min(left + source_width, canvas_width)
    dest_bottom = min(top + source_height, canvas_height)
    if dest_left >= dest_right or dest_top >= dest_bottom:
        return
    crop_left = dest_left - left
    crop_top = dest_top - top
    crop_right = crop_left + (dest_right - dest_left)
    crop_bottom = crop_top + (dest_bottom - dest_top)
    canvas.alpha_composite(
        source.crop((crop_left, crop_top, crop_right, crop_bottom)),
        dest=(dest_left, dest_top),
    )


def _candidate_asset_dirs(context: Mapping[str, Any], input_base: Path | None) -> list[Path]:
    dirs: list[Path] = []
    for key in ("asset_dir", "assets_dir", "image_dir", "images_dir", "source_dir", "crello_image_dir"):
        raw = context.get(key)
        if isinstance(raw, str) and raw.strip():
            path = Path(raw).expanduser()
            dirs.append(path if path.is_absolute() else (input_base or Path.cwd()) / path)
    for element in _elements_by_id(context).values():
        raw = element.get("image")
        if isinstance(raw, str) and raw.strip():
            path = Path(raw).expanduser()
            if not path.is_absolute() and input_base is not None:
                path = input_base / path
            if path.name.startswith("ele_"):
                dirs.append(path.parent)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in dirs:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def resolve_element_raster(
    element: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    input_base: Path | None = None,
    image_root: Path | None = None,
) -> Path:
    """Resolve the original per-element raster for any image or text element."""

    candidates: list[Path] = []
    raw_image = element.get("image")
    if isinstance(raw_image, str) and raw_image.strip():
        path = Path(raw_image).expanduser()
        candidates.append(path if path.is_absolute() else (input_base or Path.cwd()) / path)

    dirs: list[Path] = []
    if image_root is not None:
        dirs.append(image_root)
    dirs.extend(_candidate_asset_dirs(context, input_base))

    order = element.get("order")
    numeric_names: list[str] = []
    for value in (order, element.get("index")):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            continue
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            continue
        numeric_names.append(f"ele_{number}.png")
    for directory in dirs:
        for name in numeric_names:
            candidates.append(directory / name)

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    tried = ", ".join(str(path) for path in candidates[:6])
    raise FileNotFoundError(f"element raster not found for element {element.get('index')}; tried: {tried}")


def _ordered_group_elements(
    group: Mapping[str, Any], element_map: Mapping[int, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    raw_members = group.get("elements")
    if not isinstance(raw_members, list) or not raw_members:
        raise PipelineValidationError(f"group {group.get('group_id')} has no elements")
    members = [int(value) for value in raw_members]
    missing = [element_id for element_id in members if element_id not in element_map]
    if missing:
        raise PipelineValidationError(f"group {group.get('group_id')} references missing elements {missing}")

    return [
        element_map[element_id]
        for element_id in sorted(
            members,
            key=lambda element_id: _element_order_key(element_map[element_id]),
        )
    ]


def _element_order_key(element: Mapping[str, Any]) -> tuple[float, int]:
    """Return the deterministic global compositing key for one element."""

    element_id = int(element["index"])
    raw_order = element.get("order")
    try:
        order = (
            float(raw_order)
            if not isinstance(raw_order, bool)
            and isinstance(raw_order, (str, int, float))
            else float(element_id)
        )
    except (TypeError, ValueError):
        order = float(element_id)
    return order, element_id


def render_final_stage1(
    *,
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    output_path: Path | str,
    input_base: Path | str | None = None,
    image_root: Path | str | None = None,
    canvas_background_rgba: Sequence[int] = (0, 0, 0, 0),
) -> Path:
    """Render only the final Stage1 canvas, drawing every element exactly once."""

    width, height = _canvas_size(context)
    background_rgba = _validate_background_rgba(canvas_background_rgba)
    element_map = _elements_by_id(context)
    group_ids = _stage1_execution_group_ids(stage1)
    groups = {int(group["group_id"]): group for group in stage1["groups"]}
    ordered_elements = [
        element
        for group_id in group_ids
        for element in _ordered_group_elements(groups[group_id], element_map)
    ]
    input_base_path = Path(input_base).resolve() if input_base is not None else None
    image_root_path = Path(image_root).resolve() if image_root is not None else None
    use_opencole = any(
        element.get("kind") == "text" and isinstance(element.get("text_style"), Mapping)
        for element in element_map.values()
    )
    destination = Path(output_path)
    if use_opencole:
        canvas = OpenColeCanvas(width, height)
        for element in ordered_elements:
            raster_path = resolve_element_raster(
                element,
                context=context,
                input_base=input_base_path,
                image_root=image_root_path,
            )
            canvas.draw_element(element, raster_path)
        atomic_write_bytes(
            destination,
            _png_over_background(
                canvas.snapshot_png(),
                size=(width, height),
                background_rgba=background_rgba,
            ),
        )
    else:
        canvas = Image.new("RGBA", (width, height), background_rgba)
        for element in ordered_elements:
            raster_path = resolve_element_raster(
                element,
                context=context,
                input_base=input_base_path,
                image_root=image_root_path,
            )
            source_rgba, left, top = rasterize_image_element(element, raster_path)
            alpha_composite_clipped(canvas, source_rgba, left, top)
        atomic_save_png(canvas, destination)
    return destination


def render_cumulative_groups(
    *,
    sample_id: str,
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    output_dir: Path | str,
    input_base: Path | str | None = None,
    image_root: Path | str | None = None,
    preserve_prefix_steps: int = 0,
    canvas_background_rgba: Sequence[int] = (0, 0, 0, 0),
) -> CumulativeRenderResult:
    """Render blank canvas plus one cumulative PNG after each Stage 1 group.

    The number of returned ``canvas_states`` is ``len(groups) + 1``. ``canvas_states[0]``
    is a blank transparent canvas; each following file is the canvas after adding the
    next group in the required ``stage1.execution_order``. When
    ``preserve_prefix_steps`` is positive, already-valid prefix PNGs are retained and
    only the missing/invalid suffix is rebuilt from scratch in effective group order.
    """

    width, height = _canvas_size(context)
    background_rgba = _validate_background_rgba(canvas_background_rgba)
    element_map = _elements_by_id(context)
    stage1_groups = stage1.get("groups")
    if not isinstance(stage1_groups, list) or not stage1_groups:
        raise PipelineValidationError("stage1.groups must be a non-empty list")
    groups = {int(group["group_id"]): group for group in stage1_groups}
    group_ids = _stage1_execution_group_ids(stage1)
    if (
        isinstance(preserve_prefix_steps, bool)
        or not isinstance(preserve_prefix_steps, int)
        or preserve_prefix_steps < 0
        or preserve_prefix_steps > len(group_ids)
    ):
        raise PipelineValidationError(
            "preserve_prefix_steps must be between zero and the group count"
        )
    render_dir = Path(output_dir) / _safe_sample_id(sample_id) / "cumulative_renders"
    input_base_path = Path(input_base).resolve() if input_base is not None else None
    image_root_path = Path(image_root).resolve() if image_root is not None else None
    cleanup_partial_files(render_dir)

    use_opencole = any(
        element.get("kind") == "text" and isinstance(element.get("text_style"), Mapping)
        for element in element_map.values()
    )
    canvas_states: list[Path] = []
    blank_path = render_dir / "canvas_state_000_blank.png"
    if preserve_prefix_steps:
        if not blank_path.is_file():
            raise PipelineValidationError(
                "cannot preserve cumulative prefix without the blank canvas state"
            )
    elif use_opencole:
        atomic_write_bytes(
            blank_path,
            _png_over_background(
                OpenColeCanvas(width, height).snapshot_png(),
                size=(width, height),
                background_rgba=background_rgba,
            ),
        )
    else:
        atomic_save_png(
            Image.new("RGBA", (width, height), background_rgba), blank_path
        )
    canvas_states.append(blank_path)

    manifest_groups: list[dict[str, Any]] = []
    accumulated_elements: list[Mapping[str, Any]] = []
    for step, group_id in enumerate(group_ids, start=1):
        group = groups[group_id]
        current_group_elements = _ordered_group_elements(group, element_map)
        accumulated_elements.extend(current_group_elements)

        should_render = step > preserve_prefix_steps
        opencole_canvas = (
            OpenColeCanvas(width, height) if use_opencole and should_render else None
        )
        canvas = (
            Image.new("RGBA", (width, height), background_rgba)
            if not use_opencole and should_render
            else None
        )
        if should_render:
            for element in accumulated_elements:
                raster_path = resolve_element_raster(
                    element,
                    context=context,
                    input_base=input_base_path,
                    image_root=image_root_path,
                )
                if opencole_canvas is not None:
                    opencole_canvas.draw_element(element, raster_path)
                else:
                    assert canvas is not None
                    source_rgba, left, top = rasterize_image_element(
                        element, raster_path
                    )
                    alpha_composite_clipped(canvas, source_rgba, left, top)

        element_records: list[dict[str, Any]] = []
        for element in current_group_elements:
            element_id = int(element["index"])
            raster_path = resolve_element_raster(
                element,
                context=context,
                input_base=input_base_path,
                image_root=image_root_path,
            )
            left, top = _bbox_left_top(element)
            rendered_width = element["bbox"].get("width")
            rendered_height = element["bbox"].get("height")
            text_rerendered = element.get("kind") == "text" and use_opencole
            record = {
                "element_id": element_id,
                "raster": str(raster_path),
                "left": left,
                "top": top,
                "width": rendered_width,
                "height": rendered_height,
                "order": element.get("order"),
                "angle": element.get("angle", 0),
                "text_rerendered": text_rerendered,
            }
            if text_rerendered:
                rendered_raster = (
                    render_dir / "element_renders" / f"{raster_path.stem}_re.png"
                )
                atomic_write_bytes(
                    rendered_raster,
                    render_isolated_element_png(element, raster_path),
                )
                record["rendered_raster"] = str(rendered_raster)
            element_records.append(record)
        state_path = render_dir / f"canvas_state_{step:03d}_group_{group_id}.png"
        if not should_render and not state_path.is_file():
            raise PipelineValidationError(
                f"preserved cumulative state is missing: {state_path}"
            )
        if should_render and opencole_canvas is not None:
            atomic_write_bytes(
                state_path,
                _png_over_background(
                    opencole_canvas.snapshot_png(),
                    size=(width, height),
                    background_rgba=background_rgba,
                ),
            )
        elif should_render:
            assert canvas is not None
            atomic_save_png(canvas, state_path)
        canvas_states.append(state_path)
        manifest_groups.append(
            {
                "step": step,
                "group_id": group_id,
                "elements": element_records,
                "effective_draw_order": [
                    int(element["index"]) for element in accumulated_elements
                ],
                "state_origin": (
                    "preserved_existing"
                    if step <= preserve_prefix_steps
                    else "rebuilt_effective_group_order"
                ),
                "canvas_state": str(state_path),
            }
        )

    manifest_path = render_dir / "render_manifest.json"
    manifest: dict[str, Any] = {
        "sample_id": sample_id,
        "canvas": {"width": width, "height": height},
        "canvas_background_rgba": list(background_rgba),
        "render_engine": "opencole_text_layout" if use_opencole else "source_raster",
        "compositing_order": (
            "preserved_existing_prefix_then_execution_group_order_with_source_order_members"
            if preserve_prefix_steps
            else "execution_group_order_with_source_order_members"
        ),
        "group_ids": group_ids,
        "canvas_states": [str(path) for path in canvas_states],
        "groups": manifest_groups,
    }
    if preserve_prefix_steps:
        manifest["preserved_prefix_steps"] = preserve_prefix_steps
    atomic_write_json(manifest_path, manifest)
    return CumulativeRenderResult(
        sample_id=sample_id,
        render_dir=render_dir,
        canvas_states=canvas_states,
        group_ids=group_ids,
        manifest_path=manifest_path,
    )
