"""Qwen/VLLM-safe, output-only image serialization."""

from __future__ import annotations

import base64
import math
from io import BytesIO
from pathlib import Path
from typing import Any


def pad_image_for_qwen_processor(image: Any, *, image_module: Any = None) -> Any:
    """Add minimum transparent padding without resizing the source pixels."""
    if image_module is None:
        from PIL import Image as image_module

    width, height = image.size
    if width <= 0 or height <= 0:
        return image_module.new("RGBA", (28, 28), (0, 0, 0, 0))

    long_side = max(width, height)
    minimum_short = max(28, math.ceil(long_side / 100))
    # Qwen's vision patch/grid unit is 28px. Enforce it on both axes: an input
    # such as 1x25 must become 28x28 rather than the still-invalid 28x25.
    new_width = max(width, 28, minimum_short if width <= height else width)
    new_height = max(height, 28, minimum_short if height <= width else height)

    if max(new_width, new_height) / max(min(new_width, new_height), 1) > 100:
        required_short = math.ceil(max(new_width, new_height) / 100)
        if new_width >= new_height:
            new_height = max(new_height, required_short)
        else:
            new_width = max(new_width, required_short)

    if (new_width, new_height) == (width, height):
        return image

    source = image if image.mode == "RGBA" else image.convert("RGBA")
    canvas = image_module.new(
        "RGBA", (int(new_width), int(new_height)), (0, 0, 0, 0)
    )
    canvas.paste(
        source,
        ((int(new_width) - width) // 2, (int(new_height) - height) // 2),
        source,
    )
    return canvas


def qwen_safe_image_data_url(path: Path) -> str:
    """Load, pad, and encode one image as PNG for an OpenAI-compatible request."""
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(f"image does not exist: {path}")
    with Image.open(path) as image:
        image.load()
        padded = pad_image_for_qwen_processor(image, image_module=Image)
        buffer = BytesIO()
        padded.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
