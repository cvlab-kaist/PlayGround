"""What image preprocessing a checkpoint was trained with, read from the checkpoint itself.

Every one of these settings silently changes what the model sees, and none of them is recoverable
from the weights. Resize an image differently and the patch grid moves; put white behind
transparent pixels instead of a checkerboard and every white logo disappears. A model fed the wrong
one does not crash -- it just answers worse. So training writes `vision_config.json` next to the
weights and serving reads it back instead of holding its own copy of the numbers:

    {"visual_pooling": 0, "image_min_pixels": 16384, "image_max_pixels": 802816,
     "canvas_max_pixels": 1572864, "reference_max_pixels": 524288, "alpha_bg": "checker"}
"""
import json
import os

from . import paths

KEYS = ("visual_pooling", "image_min_pixels", "image_max_pixels",
        "canvas_max_pixels", "reference_max_pixels", "alpha_bg")


def _search_dirs(model_path: str):
    """The checkpoint directory, then its parent -- training stamps the run root."""
    d = os.path.normpath(model_path)
    return (d, os.path.dirname(d))


def load(model_path: str) -> dict:
    """Vision settings for these weights; raises when the checkpoint carries none."""
    for d in _search_dirs(model_path):
        p = os.path.join(d, "vision_config.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                found = json.load(fh)
            cfg = {k: found.get(k) for k in KEYS}
            cfg["visual_pooling"] = cfg["visual_pooling"] or 0
            cfg["alpha_bg"] = cfg["alpha_bg"] or "white"
            return cfg
    raise FileNotFoundError(f"no vision_config.json in {model_path} or its parent")


# `cap_for` recognises element artwork by its root, so artwork served from anywhere else would
# fall through to the canvas branch and be read at the canvas ceiling -- 1536 blocks where the
# checkpoint was trained on 784. A run that supplies its own assets registers their root here.
ELEMENT_ROOTS = [paths.ELEMENT_ROOT]


def register_element_root(path: str) -> None:
    """Treat `path` as a source of element artwork for resolution capping."""
    p = os.path.abspath(path).rstrip("/")
    if p and p not in ELEMENT_ROOTS:
        ELEMENT_ROOTS.append(p)


def cap_for(image_path: str, cfg: dict) -> int:
    """Per-image resolution ceiling, matching what training gave that class of picture.

    Training gave element artwork, the running canvas and the five references different ceilings.
    The element assets and the retrieved references each live under one fixed root, and the canvas
    is the only image that does not: it is rendered by the run. So the two corpus roots are matched
    positively and everything else is the canvas, wherever a run writes its renders.
    """
    hi = cfg["image_max_pixels"]
    ref_max = cfg.get("reference_max_pixels")
    canvas_max = cfg.get("canvas_max_pixels")
    if ref_max and paths.REFERENCE_ROOT in image_path:
        return ref_max
    if any(root in image_path for root in ELEMENT_ROOTS):
        return hi
    if canvas_max:
        return canvas_max
    return hi


def describe(cfg: dict) -> str:
    parts = [f"min={cfg['image_min_pixels']}", f"max={cfg['image_max_pixels']}",
             f"pooling={cfg['visual_pooling']}", f"alpha_bg={cfg.get('alpha_bg')}"]
    if cfg.get("canvas_max_pixels"):
        parts.append(f"canvas_max={cfg['canvas_max_pixels']}")
    if cfg.get("reference_max_pixels"):
        parts.append(f"ref_max={cfg['reference_max_pixels']}")
    return " ".join(parts)
