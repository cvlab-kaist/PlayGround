"""Preparing a picture for the judge so the vision API will actually accept it.

Qwen-style image processors refuse an extreme sliver outright ("absolute aspect ratio must be
smaller than 200"), and crello designs are full of them -- divider rules saved as `1274x1` PNGs.
One such element makes the whole request fail, which is not a slightly worse judgement but no
judgement at all. Downscaling makes it worse (1274x6 capped to a 768 long edge becomes 768x3), so
the aspect fix comes after the resize, and it pads rather than stretches: a hairline padded into a
taller frame is still a hairline.

The other half is alpha. Element assets are RGBA and mostly transparent; a plain `.convert("RGB")`
keeps whatever RGB sat under the transparent pixels, which is black. The judge gets the artwork
composited onto white, the way `qwen_vl_utils.to_rgb` flattens it.
"""
from __future__ import annotations

import base64
import io
import math

# The processor's hard limit is 200. Half of it leaves room for whatever resizing happens
# server-side without landing back on the error.
ASPECT_LIMIT = 100


def to_rgb(img):
    """Flatten onto white, exactly as `qwen_vl_utils.to_rgb` does."""
    from PIL import Image

    if img.mode != "RGBA":
        return img.convert("RGB")
    white = Image.new("RGB", img.size, (255, 255, 255))
    white.paste(img, mask=img.split()[3])
    return white


def fit_aspect(img, limit: int = ASPECT_LIMIT):
    """Letterbox `img` until neither side is more than `limit` times the other."""
    from PIL import Image

    w, h = img.size
    if not w or not h or max(w, h) <= limit * min(w, h):
        return img
    size = (w, math.ceil(w / limit)) if w > h else (math.ceil(h / limit), h)
    canvas = Image.new(img.mode, size, "white")
    canvas.paste(img, ((size[0] - w) // 2, (size[1] - h) // 2))
    return canvas


def data_url(path: str, max_side: int = 768) -> str:
    """A PNG data URL the vision API will accept, downscaled and un-slivered."""
    from PIL import Image

    img = to_rgb(Image.open(path))
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    img = fit_aspect(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
