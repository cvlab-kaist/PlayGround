"""Lazy OpenCOLE/Skia canvas for faithful Crello text reconstruction."""

from __future__ import annotations

import os
import sys
import threading
from math import ceil
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from .errors import PipelineValidationError


# the renderer vendored in this repository (third_party/opencole)
DEFAULT_OPENCOLE_ROOT = Path(__file__).resolve().parents[4] / "third_party" / "opencole"
# fonts.pickle of the `cyberagent/opencole` dataset in the Hugging Face hub cache
DEFAULT_FONT_CACHE_ROOT = Path(
    os.environ.get("HF_HUB_CACHE")
    or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
) / "datasets--cyberagent--opencole" / "snapshots"

_STATE: tuple[Any, Any, Any, Any, Any] | None = None
_STATE_LOCK = threading.Lock()


class OpenColeCanvas:
    """Draw source images and reconstructed text on one persistent Skia surface."""

    def __init__(self, width: int, height: int) -> None:
        skia, image_utils, text_utils, text_element_type, font_manager = _load_state()
        self._skia = skia
        self._image_utils = image_utils
        self._text_utils = text_utils
        self._text_element_type = text_element_type
        self._font_manager = font_manager
        self._surface = skia.Surface(width, height)
        self._canvas = self._surface.getCanvas()
        self._canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))

    def draw_element(self, element: Mapping[str, Any], raster_path: Path) -> None:
        bbox = element.get("bbox")
        if not isinstance(bbox, Mapping):
            raise PipelineValidationError("element bbox must be an object for rendering")
        left = _number(bbox, "left")
        top = _number(bbox, "top")
        width = _number(bbox, "width")
        height = _number(bbox, "height")
        angle = _plain_number(element.get("angle", 0), "angle")

        with self._skia.AutoCanvasRestore(self._canvas):
            self._canvas.translate(left, top)
            if angle:
                self._canvas.rotate(angle, width / 2.0, height / 2.0)
            if element.get("kind") == "text":
                self._draw_text(element, width, height)
            else:
                self._draw_image(raster_path, width, height)

    def snapshot_png(self) -> bytes:
        self._surface.flushAndSubmit()
        data = self._surface.makeImageSnapshot().encodeToData(
            self._skia.EncodedImageFormat.kPNG,
            100,
        )
        if data is None:
            raise PipelineValidationError("OpenCOLE failed to encode a PNG snapshot")
        return bytes(data)

    def _draw_image(self, raster_path: Path, width: float, height: float) -> None:
        with Image.open(raster_path) as source:
            source.load()
            source_rgba = source.convert("RGBA")
        image = self._image_utils.convert_pil_image_to_skia_image(source_rgba)
        source_rect = self._skia.Rect(image.width(), image.height())
        target_rect = self._skia.Rect(max(width, 1.0), max(height, 1.0))
        self._canvas.drawImageRect(image, source_rect, target_rect)

    def _draw_text(
        self,
        element: Mapping[str, Any],
        width: float,
        height: float,
    ) -> None:
        style = element.get("text_style")
        text = element.get("text")
        if not isinstance(style, Mapping) or not isinstance(text, str) or not text:
            raise PipelineValidationError(
                "curated text rendering requires text and text_style"
            )
        if width <= 0 or height <= 0:
            raise PipelineValidationError("curated text bbox dimensions must be positive")
        color = style.get("color")
        if not isinstance(color, list) or len(color) != 3:
            raise PipelineValidationError("curated text color must be an RGB triplet")
        rgba = "rgba({}, {}, {}, 1)".format(*(int(component) for component in color))
        line_indices: list[int] = []
        line_index = 0
        for character in text:
            if character == "\n":
                line_index += 1
            line_indices.append(line_index)
        text_element = self._text_element_type(
            uuid="",
            type="textElement",
            width=width,
            height=height,
            text=text,
            fontSize=style["font_size"],
            font=style["font"],
            lineHeight=style["line_height"],
            textAlign=style["text_align"],
            capitalize=style["capitalize"],
            letterSpacing=style["letter_spacing"],
            boldMap=self._text_utils.generate_map([False] * len(text)),
            italicMap=self._text_utils.generate_map([False] * len(text)),
            colorMap=self._text_utils.generate_map([rgba] * len(text)),
            lineMap=self._text_utils.generate_map(line_indices),
        )
        self._text_utils.render_text(
            self._canvas,
            self._font_manager,
            text_element,
        )


def render_isolated_element_png(
    element: Mapping[str, Any], raster_path: Path
) -> bytes:
    """Render one element with the same OpenCOLE path used by cumulative canvases."""

    bbox = element.get("bbox")
    if not isinstance(bbox, Mapping):
        raise PipelineValidationError("element bbox must be an object for rendering")
    width = max(1, ceil(_number(bbox, "width")))
    height = max(1, ceil(_number(bbox, "height")))
    local_element = dict(element)
    local_element["bbox"] = {
        **dict(bbox),
        "left": 0,
        "top": 0,
        "width": width,
        "height": height,
    }
    canvas = OpenColeCanvas(width, height)
    canvas.draw_element(local_element, raster_path)
    return canvas.snapshot_png()


def _load_state() -> tuple[Any, Any, Any, Any, Any]:
    global _STATE
    if _STATE is not None:
        return _STATE
    with _STATE_LOCK:
        if _STATE is not None:
            return _STATE
        root = Path(os.environ.get("OPENCOLE_ROOT", DEFAULT_OPENCOLE_ROOT)).resolve()
        if not root.is_dir():
            raise PipelineValidationError(f"OpenCOLE source root does not exist: {root}")
        fonts_path = _fonts_path()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            import skia  # type: ignore[import-not-found]
            from opencole.renderer import image_utils, text_utils  # type: ignore[import-not-found]
            from opencole.renderer.fonts import FontManager  # type: ignore[import-not-found]
            from opencole.renderer.schema import TextElement  # type: ignore[import-not-found]
        except ImportError as exc:
            raise PipelineValidationError(
                "curated text rendering requires skia-python and the vendored OpenCOLE renderer"
            ) from exc
        _STATE = (
            skia,
            image_utils,
            text_utils,
            TextElement,
            FontManager(str(fonts_path)),
        )
        return _STATE


def _fonts_path() -> Path:
    configured = os.environ.get("OPENCOLE_FONTS_PATH")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise PipelineValidationError(f"OpenCOLE fonts file does not exist: {path}")
        return path
    matches = sorted(DEFAULT_FONT_CACHE_ROOT.glob("*/resources/fonts.pickle"))
    if not matches:
        raise PipelineValidationError(
            "OpenCOLE fonts.pickle is not cached; set OPENCOLE_FONTS_PATH"
        )
    return matches[-1].resolve()


def _number(mapping: Mapping[str, Any], key: str) -> float:
    if key not in mapping:
        raise PipelineValidationError(f"element bbox is missing {key}")
    return _plain_number(mapping[key], key)


def _plain_number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PipelineValidationError(f"element {key} must be numeric")
    return float(value)
