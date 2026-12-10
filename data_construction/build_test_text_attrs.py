"""Ground-truth typography of every test text element, for `run_pipeline.py --text-attrs gt`.

When a predictor draw leaves a text attribute out (font, size, colour, ...), the pipeline fills it
from the crello ground truth so the renderer does not drop the element. This script reads those
attributes once from the `cyberagent/crello` test split (revision 4.0.0) so inference does not need
the dataset:

    python data_construction/build_test_text_attrs.py \
        --test-json data/annotations/test_curated.json \
        --output data/annotations/test_text_attrs.json

Output: {design_id: {element_index: {color, angle, font_size, text_align, line_height, font,
capitalize, letter_spacing}}}. Element `i` of a curated design is crello element N where
`render_image[i]` is `<design>/ele_N.png`.
"""
from __future__ import annotations

import argparse
import json
import re


def text_attrs(example, render_image, render_text, fam, align) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for i, p in enumerate(render_image):
        m = re.search(r"ele_(\d+)\.png", p)
        if not m:
            continue
        ci = int(m.group(1))
        if render_text[i] == "" or ci >= example["length"]:
            continue
        f = example["font"][ci]
        a = example["text_align"][ci]
        out[i] = {
            "color": list(example["color"][ci]) if example["color"][ci] is not None else [0, 0, 0],
            "angle": float(example["angle"][ci] or 0),
            "font_size": int(example["font_size"][ci] or 32),
            "text_align": align.int2str(a) if isinstance(a, int) else str(a),
            "line_height": float(example["line_height"][ci] or 1.0),
            "font": fam.int2str(f) if isinstance(f, int) else str(f),
            "capitalize": "true" if example["capitalize"][ci] else "false",
            "letter_spacing": float(example["letter_spacing"][ci] or 0.0),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-json", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    import datasets as ds

    ds.disable_progress_bars()
    split = ds.load_dataset("cyberagent/crello", split="test", revision="4.0.0")
    fam = split.features["font"].feature
    align = split.features["text_align"].feature
    row_of = {x: i for i, x in enumerate(split["id"])}

    out = {}
    for entry in json.load(open(a.test_json, encoding="utf-8")):
        did = entry["id"].split("__")[0]
        if did not in row_of:
            continue
        attrs = text_attrs(split[row_of[did]], entry["render_image"], entry["render_text"],
                           fam, align)
        out[did] = {str(i): v for i, v in attrs.items()}
    with open(a.output, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print(f"{len(out)} designs, {sum(len(v) for v in out.values())} text elements -> {a.output}")


if __name__ == "__main__":
    main()
