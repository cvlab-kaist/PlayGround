# Portions copyright (c) Microsoft Corporation. Licensed under the MIT License
# (full text in THIRD_PARTY_NOTICES.md).
"""Render a prediction string to a canvas with the OpenCOLE renderer.

Adapted from `dataset/src/crello/util.py` of microsoft/elem2design (MIT). Only the pieces the
pipeline uses are kept, and two things changed:

  * the crello feature schema is read from `crello_features.json` (saved from `cyberagent/crello`
    revision 4.0.0) instead of loading a slice of the dataset at import, so rendering needs no
    dataset download;
  * a missing artwork file falls back to an absolute placeholder path rather than one relative to
    the working directory.

A prediction is a string of element JSON objects. Elements are drawn in the order they APPEAR in
the string -- the `order` field is dropped by the element schema -- so z-order is imposed by
sorting the string first (`reorder_elements_by_order`).
"""
from __future__ import annotations

import io
import json
import os
import re
from copy import deepcopy

import datasets as ds
from langchain.output_parsers import PydanticOutputParser
from layoutlib.hfds.crello import ADDITIONAL_FONT_PROPERTIES
from layoutlib.hfds.util import fill_missing_values
from layoutlib.schema import element_schema_factory, get_element_pydantic_model
from layoutlib.util import list_of_dict_to_dict_of_list
from opencole.renderer.renderer import ExampleRenderer
from PIL import Image

from .paths import PLACEHOLDER_PNG

CRELLO_FEATURES = ds.Features(
    {
        "id": ds.Value("string"),
        "length": ds.Value("int32"),
        "canvas_width": ds.Value("int32"),
        "canvas_height": ds.Value("int32"),
        "preview": ds.Image(),
        "type": ds.Sequence(ds.Value("string")),
        "left": ds.Sequence(ds.Value("float32")),
        "top": ds.Sequence(ds.Value("float32")),
        "width": ds.Sequence(ds.Value("float32")),
        "height": ds.Sequence(ds.Value("float32")),
        "angle": ds.Sequence(ds.Value("float32")),
        "image": ds.Sequence(ds.Image()),
        "text": ds.Sequence(ds.Value("string")),
        "font": ds.Sequence(ds.Value("string")),
        "font_size": ds.Sequence(ds.Value("float32")),
        "font_bold": ds.Sequence(ds.Sequence(ds.Value("bool"))),
        "font_italic": ds.Sequence(ds.Sequence(ds.Value("bool"))),
        "text_color": ds.Sequence(ds.Sequence(ds.Value("string"))),
        "text_line": ds.Sequence(ds.Sequence(ds.Value("int32"))),
        "text_align": ds.Sequence(ds.Value("string")),
        "capitalize": ds.Sequence(ds.Value("bool")),
        "line_height": ds.Sequence(ds.Value("float32")),
        "letter_spacing": ds.Sequence(ds.Value("float32")),
        "opacity": ds.Sequence(ds.Value("float32")),
    }
)

# the schema of cyberagent/crello@4.0.0; `fill_missing_values` takes its defaults from here
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "crello_features.json"),
          encoding="utf-8") as _fh:
    features = ds.Features.from_dict(json.load(_fh))

renderer = ExampleRenderer(features=CRELLO_FEATURES)
element_parser = PydanticOutputParser(  # type: ignore
    pydantic_object=get_element_pydantic_model(schema=element_schema_factory("vista"))
)

NUM_POS_BINS = 224
_POS_TOKEN_RE = re.compile(r"^pos_(\d+)$")


def convert_for_renderer(example: dict):
    example_new = deepcopy(example)
    N = example_new["length"]

    example_new["text_color"] = [[] for _ in range(N)]
    example_new.setdefault("opacity", [1.0] * N)   # fully opaque: a prediction has none to apply
    example_new["text_line"] = [[] for _ in range(N)]
    example_new["type"] = [None for _ in range(N)]
    for key in ADDITIONAL_FONT_PROPERTIES:
        example_new[f"font_{key}"] = [[] for _ in range(N)]

    for i in range(example_new["length"]):
        color = example_new["color"][i]
        example_new["angle"][i] = example_new["angle"][i] or 0.0
        if example_new["text"][i] != "":
            text = example_new["text"][i]
            example_new["type"][i] = "textElement"

            text_line, line_index = [], 0
            for char in text:
                if char == "\n":
                    line_index += 1
                text_line.append(line_index)
            example_new["text_line"][i] = text_line

            try:
                example_new["text_color"][i] = [
                    f"rgba({int(color[0])}, {int(color[1])}, {int(color[2])}, 1)"
                    for _ in range(len(text))]
            except Exception:
                example_new["text_color"][i] = ["rgba(255, 255, 255, 1)" for _ in range(len(text))]

            for key, prop in ADDITIONAL_FONT_PROPERTIES.items():
                example_new[f"font_{key}"][i] = [prop["default"] for _ in range(len(text))]
        else:
            example_new["type"][i] = "imageElement"

    example_new["capitalize"] = [num == "true" for num in example_new["capitalize"]]
    del example_new["color"]
    return example_new


def unmap_pos_tokens(element_str, canvas_width, canvas_height, num_bins=NUM_POS_BINS):
    """Turn a `pos_<bin>` coordinate back into pixels.

    The predictor writes pixels; `pos_N` only appears as the default geometry `parsing` gives an
    element whose box fields were missing. left/width scale with the canvas width, top/height with
    its height. A string without `pos_` is returned unchanged.
    """
    if "pos_" not in element_str:
        return element_str
    try:
        d = json.loads(element_str)
    except Exception:
        return element_str
    axis_dim = {"left": canvas_width, "width": canvas_width,
                "top": canvas_height, "height": canvas_height}
    changed = False
    for k, dim in axis_dim.items():
        v = d.get(k)
        if isinstance(v, str):
            m = _POS_TOKEN_RE.match(v)
            if m:
                d[k] = round(int(m.group(1)) / (num_bins - 1) * dim)
                changed = True
    return json.dumps(d) if changed else element_str


def render(prediction, image_base, render_image, render_text, canvas_width, canvas_height):
    """PIL image of every element in `prediction`, drawn in order of appearance.

    `render_image[i]` / `render_text[i]` describe element `i`; the text always comes from
    `render_text`, never from the prediction. An element that does not parse is skipped.
    """
    layout = []
    for element in re.findall(r"{.*?}", prediction, re.DOTALL):
        if element == "{}":
            continue
        try:
            element = unmap_pos_tokens(element, canvas_width, canvas_height)
            element = element_parser.parse(element).dict()
            element["text"] = render_text[element["index"]]
            try:
                element["image"] = Image.open(os.path.join(image_base, render_image[element["index"]]))
            except Exception:
                element["image"] = Image.open(PLACEHOLDER_PNG)
            layout.append(element)
        except Exception as e:
            print(e)

    hfds = list_of_dict_to_dict_of_list(layout)
    hfds["length"] = len(hfds["index"])
    hfds["canvas_width"] = canvas_width
    hfds["canvas_height"] = canvas_height
    image_bytes = renderer.render(example=fill_missing_values(convert_for_renderer(hfds), features),
                                  max_size=max(canvas_width, canvas_height))
    return Image.open(io.BytesIO(image_bytes))


def reorder_elements_by_order(prediction):
    """Sort the elements of each turn by their `order` field, keeping the turns in sequence.

    Turns are delimited by `$$$$$` (see `render_util.chunk`). The predictor's `order` ranks an
    element within its own group, so z between groups is the turn sequence and only the elements
    inside a turn are re-sorted. An element without `order` sorts as 0 (stable).
    """
    def _key(elem):
        try:
            return json.loads(elem).get("order", 0)
        except Exception:
            return 0

    rebuilt = []
    for chunk in prediction.split("$$$$$"):
        elems = [e for e in re.findall(r"{.*?}", chunk, re.DOTALL) if e.strip() != "{}"]
        if not elems:
            rebuilt.append(chunk)
            continue
        rebuilt.append(" ##### " + " ".join(sorted(elems, key=_key)) + " ")
    return "$$$$$".join(rebuilt)
