"""Build the training data of the three agents from the curated designs and the GPT annotations.

    python data_construction/build_sft_data.py --data-root data

Inputs (under --data-root):

    annotations/train_curated.json      curated crello train designs (elements, GT boxes, typography)
    annotations/stage1.json             per design: functional groups, roles, execution order
    annotations/stage2.json             per design and turn: rationale + layout_instruction
    annotations/design_metadata.json    title / intention per design
    retrieval/reference_oracle_train.json   the Top-5 reference designs each training design sees
    images/                              crello_images/, crello_images_revised/, cumulative/

Outputs:

    sft/planner_train.json              multi-turn planner conversations
    sft/predictor_train.json            multi-turn predictor conversations
    sft/retrieval_agent_train.json      single-turn retrieval-agent samples
    retrieval/retrieval_pool_train.json the candidate pool the retriever ranks

Every image path is relative to `images/`, which is the training scripts' --image_folder:
element artwork `crello_images/<id>/ele_N.png`, references `crello_images_revised/<id>/layer_4.png`,
and the running canvas `cumulative/<id>/cumulative_renders/canvas_state_<t>_group_<g>.png` -- the
design rendered with the ground-truth boxes of every group before turn t
(`annotation/scripts/rerender_cumulative_groups_in_place.py`).

The turn texts come from the same functions the inference pipeline uses
(`inference/common/prompt_render.py`), so a model trained on this data is asked at inference exactly
what it was trained on.

Predictor answers are the curated ground truth of the group's elements, one compact JSON object per
element, with the box cut to the canvas and two rewrites:

  * `order` is the element's rank WITHIN its group (by the design-wide z-order of the ground
    truth), so z between groups is the turn sequence;
  * elements are listed in the order the turn's layout_instruction first names them
    ("element 3", "elements 3 and 4"), then any it never names, ascending.

A group whose ground-truth z-orders tie keeps the design-wide `order` values and index order.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "inference"))

from common import prompt_render as pr  # noqa: E402
from common.design_data import DesignRecord, NOT_PROVIDED  # noqa: E402

ELEMENTS_DIR = "crello_images"
REFERENCES_DIR = "crello_images_revised"
CUMULATIVE_DIR = "cumulative"

RATIONALE_KEYS = ("why_this_group", "why_now", "why_this_layout")
BOX_KEYS = ("left", "top", "width", "height")
TEXT_KEY_ORDER = ("font", "font_size", "color", "text_align", "capitalize", "letter_spacing",
                  "line_height", "angle")
_CANVAS = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")
_OBJ = re.compile(r"\{[^{}]*\}")
# "element 3", "elements 3, 4 and 5" -- a run of numbers introduced by the word
_RUN = re.compile(r"\belements?\b((?:\s*(?:,|and|&|/)?\s*\d+)+)", re.IGNORECASE)
_NUM = re.compile(r"\d+")


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def ground_truth(entry: dict) -> dict[int, dict]:
    """{element index: GT element} from a curated design's answer turns."""
    out = {}
    for turn in entry["conversations"][1::2]:
        for raw in _OBJ.findall(turn["value"]):
            obj = json.loads(raw)
            if isinstance(obj.get("index"), int):
                out[obj["index"]] = obj
    return out


def mention_order(instruction: str) -> list[int]:
    out = []
    for m in _RUN.finditer(instruction or ""):
        for x in _NUM.findall(m.group(1)):
            if int(x) not in out:
                out.append(int(x))
    return out


def clipped_box(e: dict, width: int, height: int) -> dict:
    """The GT box cut to the canvas -- the part of the element that is actually visible.

    An element lying wholly outside the canvas keeps a 1-pixel box on the nearest edge.
    """
    left = min(max(0, e["left"]), width - 1)
    top = min(max(0, e["top"]), height - 1)
    right, bottom = min(width, e["left"] + e["width"]), min(height, e["top"] + e["height"])
    return {"left": left, "top": top, "width": max(1, right - left), "height": max(1, bottom - top)}


def predictor_answer(plan: dict, gt: dict[int, dict], is_image, width: int, height: int) -> str:
    ids = list(plan["elements"])
    orders = [gt[i]["order"] for i in ids]
    if len(set(orders)) == len(orders):
        rank = {i: r for r, i in enumerate(sorted(ids, key=lambda i: gt[i]["order"]))}
        named = [x for x in mention_order(plan["layout_instruction"]) if x in ids]
        seq = named + sorted(x for x in ids if x not in named)
    else:            # tied z-orders: no well-defined rank, keep the design-wide values
        rank = {i: gt[i]["order"] for i in ids}
        seq = sorted(ids)
    objs = []
    for i in seq:
        e = gt[i]
        obj = {"index": i, **clipped_box(e, width, height), "order": rank[i]}
        if not is_image(i):
            obj.update({k: e[k] for k in TEXT_KEY_ORDER if k in e})
        objs.append(_dump(obj))
    return " ".join(objs)


def turn_plan(stage2_plan: dict) -> dict:
    """A stage-2 turn plan with its keys in the order the models read and write them."""
    return {"group_id": stage2_plan["group_id"], "role": stage2_plan["role"],
            "elements": list(stage2_plan["elements"]),
            "rationale": {k: stage2_plan["rationale"][k] for k in RATIONALE_KEYS},
            "layout_instruction": stage2_plan["layout_instruction"]}


def planner_answer(plan: dict) -> str:
    return _dump({"turn_plan": plan})


def group_region(ids, gt, width, height) -> dict:
    """The group's GT union box, clipped to the canvas, in pixels (empty if wholly outside)."""
    left = min(float(width), max(0.0, min(float(gt[i]["left"]) for i in ids)))
    top = min(float(height), max(0.0, min(float(gt[i]["top"]) for i in ids)))
    right = min(float(width), max(float(gt[i]["left"]) + float(gt[i]["width"]) for i in ids))
    bottom = min(float(height), max(float(gt[i]["top"]) + float(gt[i]["height"]) for i in ids))
    return {"height": max(0.0, bottom - top), "left": left, "top": top,
            "width": max(0.0, right - left)}


def retrieval_prompt(rec: DesignRecord, template: str) -> tuple[str, list[str]]:
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "retriever"))
    from infer_retrieval_agent import build_prompt
    design = {"canvas": {"width": rec.canvas_width, "height": rec.canvas_height},
              "elements": [{"index": i, "kind": "image", "image": rec.asset_path(i)}
                           if rec.is_image(i) else {"index": i, "kind": "text",
                                                     "text": rec.render_text[i]}
                           for i in rec.element_ids]}
    return build_prompt(design, template)


def build(args) -> None:
    d = args.data_root
    curated = json.load(open(os.path.join(d, "annotations", "train_curated.json"), encoding="utf-8"))
    stage1 = {r["design_id"]: r for r in json.load(open(os.path.join(d, "annotations", "stage1.json")))}
    stage2 = {r["design_id"]: r for r in json.load(open(os.path.join(d, "annotations", "stage2.json")))}
    meta = json.load(open(os.path.join(d, "annotations", "design_metadata.json")))["records"]
    refs = {r["design_id"]: r["references"]
            for r in json.load(open(os.path.join(d, "retrieval", "reference_oracle_train.json")))}
    retrieval_template = open(os.path.join(os.path.dirname(HERE), "retriever", "prompts",
                                           "retrieval_agent.txt"), encoding="utf-8").read()

    planner, predictor, retrieval, pool, skipped = [], [], [], [], []
    for entry in curated:
        did = entry["id"].split("__")[0]
        if did not in stage1 or did not in stage2 or did not in refs:
            skipped.append(did)
            continue
        m = _CANVAS.search(entry["conversations"][0]["value"])
        width, height = int(m.group(1)), int(m.group(2))
        md = meta.get(did) or {}
        rec = DesignRecord(
            design_id=did, canvas_width=width, canvas_height=height,
            render_image=list(entry["render_image"]), render_text=list(entry["render_text"]),
            title=md.get("title") or "", intention=md.get("intention") or NOT_PROVIDED,
            intention_source="design_metadata", reference_ids=list(refs[did]),
            reference_paths=[f"{REFERENCES_DIR}/{r}/layer_4.png" for r in refs[did]],
            element_root=ELEMENTS_DIR)
        gt = ground_truth(entry)
        plans = [turn_plan(p) for p in sorted(stage2[did]["turn_plans"], key=lambda p: p["turn_id"])]

        p_conv, p_images, q_conv, q_images = [], [], [], []
        remaining = list(rec.element_ids)
        canvas = None
        for t, plan in enumerate(plans):
            if t == 0:
                text, imgs = pr.planner_first_turn(rec)
                qtext, qimgs = pr.predictor_first_turn(rec, plan, plan["elements"])
            else:
                text, imgs = pr.planner_continue_turn(rec, remaining, canvas)
                qtext, qimgs = pr.predictor_continue_turn(rec, plan, plan["elements"], canvas)
            p_conv += [{"from": "human", "value": text}, {"from": "gpt", "value": planner_answer(plan)}]
            q_conv += [{"from": "human", "value": qtext},
                       {"from": "gpt",
                        "value": predictor_answer(plan, gt, rec.is_image, width, height)}]
            p_images += imgs
            q_images += qimgs
            remaining = [i for i in remaining if i not in set(plan["elements"])]
            canvas = (f"{CUMULATIVE_DIR}/{did}/cumulative_renders/"
                      f"canvas_state_{t + 1:03d}_group_{plan['group_id']}.png")
        base = {"render_image": rec.render_image, "render_text": rec.render_text}
        planner.append({"id": did, "image": p_images, "conversations": p_conv, **base})
        predictor.append({"id": f"{did}__group_order_multiturn", "image": q_images,
                          "conversations": q_conv, **base})

        groups = sorted(stage1[did]["groups"], key=lambda g: g["group_id"])
        regions = {g["group_id"]: group_region(g["elements"], gt, width, height) for g in groups}
        text, imgs = retrieval_prompt(rec, retrieval_template)
        answer = {"groups": [{"group_canvas_region": regions[g["group_id"]], "group_id": g["group_id"],
                              "grouping_reason": g["grouping_reason"], "role": g["role"]}
                             for g in groups]}
        retrieval.append({"id": did, "image": imgs, "conversations": [
            {"from": "human", "value": text},
            {"from": "gpt", "value": json.dumps(answer, ensure_ascii=False, indent=2, sort_keys=True)}],
            **base})
        pool.append({
            "canvas": {"aspect_ratio": width / height, "height": height, "width": width},
            "design_id": did,
            "element_kind_counts": {"image": len(rec.image_element_ids),
                                    "text": len(rec.element_ids) - len(rec.image_element_ids)},
            "groups": [{"elements": list(g["elements"]), "group_canvas_region": regions[g["group_id"]],
                        "group_id": g["group_id"], "grouping_reason": g["grouping_reason"],
                        "role": g["role"]} for g in groups],
            "template_texts": [t for t in rec.render_text if t != ""],
        })

    os.makedirs(os.path.join(d, "sft"), exist_ok=True)
    for name, rows in (("sft/planner_train.json", planner), ("sft/predictor_train.json", predictor),
                       ("sft/retrieval_agent_train.json", retrieval),
                       ("retrieval/retrieval_pool_train.json", pool)):
        path = os.path.join(d, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False)
        print(f"{len(rows):6d} rows -> {path}")
    if skipped:
        print(f"skipped {len(skipped)} design(s) without annotations: {skipped[:5]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    build(ap.parse_args())


if __name__ == "__main__":
    main()
