# Modified from CyberAgentAILab/OpenCOLE (Apache-2.0), as vendored by microsoft/elem2design.
# See THIRD_PARTY_NOTICES.md for the changes.
import logging
from typing import Any, Callable, Dict, Optional, Tuple

import datasets
import huggingface_hub
import skia

import opencole.renderer.image_utils as image_utils
import opencole.renderer.text_utils as text_utils
from opencole.renderer.auto_line import wrap_to_box
from opencole.renderer.fonts import FontManager
from opencole.renderer.schema import TextElement

logger = logging.getLogger(__name__)

# crello draws text on the lines its "\n" gives and lets the element box clip the overflow; the
# upstream renderer neither wraps nor clips, so long text runs past its box. Text is wrapped to the
# box width instead, which is what the curated dataset assumes: the annotation keeps crello's line
# structure and the line breaks follow from the box. Opacity is not applied: the predictor emits
# none, and the training canvases were rendered solid.


def _uniform(seq):
    """True when a per-character map carries a single value (crello always builds them that way)."""
    return not seq or all(x == seq[0] for x in seq)


def _wrapped_text_maps(example, i, text):
    """Wrap element i's text to its box and rebuild the per-character maps for the new string.

    `convert_for_renderer` derives every map (line/colour/bold/italic) from the text itself, so
    regenerating them here keeps indices aligned. Per-span styling would be lost, so an element
    whose maps are not uniform is left unwrapped.
    """
    maps = {k: example[k][i] for k in ("text_color", "font_bold", "font_italic")}
    if not all(_uniform(v) for v in maps.values()):
        return None
    wrapped = wrap_to_box(
        text,
        float(example["width"][i]),
        str(example["font"][i]),
        float(example["font_size"][i]),
        float(example["letter_spacing"][i]),
        bool(example["capitalize"][i]),
    )
    if wrapped == text:
        return None
    n = len(wrapped)
    line, idx = [], 0
    for ch in wrapped:
        if ch == "\n":
            idx += 1
        line.append(idx)
    out = {"text": wrapped, "text_line": line}
    for k, v in maps.items():
        out[k] = [(v[0] if v else None)] * n
    return out


class ExampleRenderer(object):
    def __init__(self, features: datasets.Features, fonts_path: Optional[str] = None):
        self.features = features
        self.font_manager = FontManager(fonts_path or self._fetch_fonts_from_hub())

    def _fetch_fonts_from_hub(self) -> str:
        """Load fonts."""
        return huggingface_hub.hf_hub_download(
            repo_id="cyberagent/opencole",
            filename="resources/fonts.pickle",
            repo_type="dataset",
        )

    def decode_class_label(self, example: dict) -> dict:
        """Apply `int2str` to all `datasets.ClassLabel` features in `example`."""

        def _get_decode_fn(feature: Any) -> Callable:
            if isinstance(feature, datasets.ClassLabel):
                return feature.int2str
            elif isinstance(feature, datasets.Sequence):
                return _get_decode_fn(feature.feature)
            return lambda x: x

        output = {}
        for key, feature in self.features.items():
            decode_fn = _get_decode_fn(feature)
            output[key] = decode_fn(example[key])
        return output

    def render(
        self,
        example: Dict[str, Any],
        max_size: int = 360,
        render_text: bool = True,
    ) -> bytes:
        """Render a preprocessed example and return as JPEG bytes."""
        example = self.decode_class_label(example)
        canvas_width = example["canvas_width"]
        canvas_height = example["canvas_height"]
        scale, size = get_scale_size(canvas_width, canvas_height, max_size)
        surface = skia.Surface(size[0], size[1])
        with surface as canvas:
            canvas.scale(scale[0], scale[1])
            canvas.clear(skia.ColorWHITE)
            for i in range(example["length"]):
                with skia.AutoCanvasRestore(canvas):
                    canvas.translate(example["left"][i], example["top"][i])
                    if example["angle"][i] != 0.0:
                        canvas.rotate(
                            example["angle"][i],
                            example["width"][i] / 2.0,
                            example["height"][i] / 2.0,
                        )
                    if (
                        example["type"][i] in ["TextElement", "textElement"]
                        and self.font_manager
                        and render_text
                    ):
                        text_i = str(example["text"][i])
                        line_i = example["text_line"][i]
                        color_i = example["text_color"][i]
                        bold_i = example["font_bold"][i]
                        italic_i = example["font_italic"][i]
                        if text_i.strip():
                            w = _wrapped_text_maps(example, i, text_i)
                            if w is not None:
                                text_i = w["text"]
                                line_i = w["text_line"]
                                color_i = w["text_color"]
                                bold_i = w["font_bold"]
                                italic_i = w["font_italic"]
                        element = TextElement(
                            uuid="",
                            type="textElement",
                            width=float(example["width"][i]),
                            height=float(example["height"][i]),
                            text=text_i,
                            fontSize=float(example["font_size"][i]),
                            font=str(example["font"][i]),
                            lineHeight=float(example["line_height"][i]),
                            textAlign=str(example["text_align"][i]),  # type: ignore
                            capitalize=bool(example["capitalize"][i]),
                            letterSpacing=float(example["letter_spacing"][i]),
                            boldMap=text_utils.generate_map(bold_i),
                            italicMap=text_utils.generate_map(italic_i),
                            colorMap=text_utils.generate_map(color_i),
                            lineMap=text_utils.generate_map(line_i),
                        )
                        text_utils.render_text(canvas, self.font_manager, element)
                    else:
                        image = image_utils.convert_pil_image_to_skia_image(
                            example["image"][i]
                        )
                        src = skia.Rect(image.width(), image.height())
                        dst = skia.Rect(example["width"][i], example["height"][i])
                        canvas.drawImageRect(image, src, dst)
        return image_utils.encode_surface(surface, "jpeg")


def get_scale_size(
    width: float, height: float, max_size: Optional[int] = None
) -> Tuple[Tuple[float, float], Tuple[int, int]]:
    """Get scale factor for the image."""
    s = 1.0 if max_size is None else min(1.0, max_size / max(width, height))
    sx, sy = s, s
    # Ensure the size is not zero.
    if round(width * sx) <= 0:
        sx = 1.0 / width
    if round(height * sy) <= 0:
        sy = 1.0 / height
    size = (round(sx * width), round(sy * height))
    assert (
        size[0] > 0 and size[1] > 0
    ), f"Failed to get scale: {size=}, {width=}, {height=}"
    return (sx, sy), size
