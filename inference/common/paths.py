"""Where the data and the checkpoints live.

Everything is resolved from environment variables so the code carries no machine-specific path.
`PLAYGROUND_DATA` points at the data package (see the README for its layout); every individual
location can also be overridden on its own, which is how a machine that keeps the images somewhere
else is served without copying them.

    PLAYGROUND_DATA            root of the data package           (default: <repo>/data)
    PLAYGROUND_TEST_JSON       curated test designs               $DATA/annotations/test_curated.json
    PLAYGROUND_METADATA_JSON   title / intention per design       $DATA/annotations/design_metadata.json
    PLAYGROUND_REFERENCE_JSON  Top-5 retrieved references         $DATA/retrieval/test_top5_references.json
    PLAYGROUND_TEXT_ATTRS_JSON GT typography of test text elements $DATA/annotations/test_text_attrs.json
    PLAYGROUND_ELEMENT_ROOT    element artwork, <id>/ele_N.png    $DATA/images/crello_images
    PLAYGROUND_REFERENCE_ROOT  full renders, <id>/layer_4.png     $DATA/images/crello_images_revised

    PLAYGROUND_MODELS          downloaded checkpoints             (default: <repo>/checkpoints)
                                 planner/ and predictor/ under it
"""
from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _env(name: str, default: str) -> str:
    return os.path.abspath(os.path.expanduser(os.environ.get(name) or default))


DATA_ROOT = _env("PLAYGROUND_DATA", os.path.join(REPO_ROOT, "data"))
TEST_JSON = _env("PLAYGROUND_TEST_JSON", os.path.join(DATA_ROOT, "annotations", "test_curated.json"))
METADATA_JSON = _env("PLAYGROUND_METADATA_JSON",
                     os.path.join(DATA_ROOT, "annotations", "design_metadata.json"))
REFERENCE_JSON = _env("PLAYGROUND_REFERENCE_JSON",
                      os.path.join(DATA_ROOT, "retrieval", "test_top5_references.json"))
TEXT_ATTRS_JSON = _env("PLAYGROUND_TEXT_ATTRS_JSON",
                       os.path.join(DATA_ROOT, "annotations", "test_text_attrs.json"))
ELEMENT_ROOT = _env("PLAYGROUND_ELEMENT_ROOT",
                    os.path.join(DATA_ROOT, "images", "crello_images"))
REFERENCE_ROOT = _env("PLAYGROUND_REFERENCE_ROOT",
                      os.path.join(DATA_ROOT, "images", "crello_images_revised"))

MODELS_ROOT = _env("PLAYGROUND_MODELS", os.path.join(REPO_ROOT, "checkpoints"))
PLANNER_MODEL = os.path.join(MODELS_ROOT, "planner")
PREDICTOR_MODEL = os.path.join(MODELS_ROOT, "predictor")

# The training code (Qwen-VL-Series-Finetune, modified). Inference imports its image preprocessing
# so a picture reaches the model exactly as it did in training.
TRAINING_SRC = os.path.join(REPO_ROOT, "training", "src")

# Drawn in place of an element whose artwork cannot be opened.
PLACEHOLDER_PNG = os.path.join(REPO_ROOT, "inference", "assets", "placeholder.png")
