"""Rule-based metrics of a pipeline run (paper Sec. 5.1, App. D.2.3).

    python evaluation/rule_metrics.py --run runs/ours [--workers 16]

Reads `<run>/<index>_<design_id>/prediction.txt` and compares it with the curated test designs
(`annotations/test_curated.json`). Writes <run>/rule_metrics.json (per design and averaged).

  Val    share of elements whose box, clipped to the canvas, covers >= 0.1% of it (pooled over all
         elements of all designs)
  Ove    sum of pairwise box IoU over valid elements / element count
  Ali    mean over elements of min over 6 axes (left, centre, right, top, middle, bottom) of
         g(distance to the nearest other element), g(x) = -log10(1 - x)
  IoU    mean IoU between each predicted box and its curated ground-truth box
  IOPR   overlapping pairs stacked in the opposite order from the ground truth / all pairs
  ARD    mean (atan(w*/h*) - atan(w/h))^2 against the ground-truth box
  T.Occ  share of each text's glyph ink covered by elements stacked above it (averaged over all text
         elements); copies of the same text (shadows, outlines) count once, as the frontmost copy
  Rea    mean normalised Sobel gradient of the text-free background under the text boxes

Ove, Ali, IoU, IOPR, ARD and Rea are averaged per design, then over designs. Text is re-rendered
with the predicted font for T.Occ and Rea (fonts: `cyberagent/crello` resources/fonts.pickle); the
text strings and element types are the original crello 4.0.0 ones; artwork comes from
`images/crello_images/<id>/ele_N.png`.

The predictor's element `index` is the curated index; `render_image[index]` names the crello element
(`ele_N.png`), which is the key every metric matches on. z-order: a later turn is in front of an
earlier one, and inside a turn a larger `order` is in front.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import re
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "inference"))

from common import paths  # noqa: E402

OCC_MAX_SIZE = 300          # the canvas is downscaled to this longer side for T.Occ and Rea
ELEMENT_JSON_RE = re.compile(r"\{.*?\}")
BLOCK_RE = re.compile(r"##### .*? \$\$\$\$\$")
_WRAP_TOLERANCE = 1.02      # a word may overflow its box by 2% before it wraps
NUM_POS_BINS = 224          # "pos_<bin>" coordinates (written by some older runs) are decoded
_POS_TOKEN_RE = re.compile(r"^pos_(\d+)$")


def _unmap_pos_token(v, dim):
    if isinstance(v, str):
        m = _POS_TOKEN_RE.match(v)
        if m:
            return round(int(m.group(1)) / (NUM_POS_BINS - 1) * dim)
    return v


# ---------------------------------------------------------------- references

def _new_index_to_original(sample):
    """curated element index -> crello element index, from `render_image` (`<id>/ele_N.png`)."""
    mapping = {}
    for new_idx, img in enumerate(sample.get("render_image", [])):
        m = re.search(r"ele_(\d+)\.png$", img)
        if m:
            mapping[new_idx] = int(m.group(1))
    return mapping


def load_crello_text(ids):
    """{id: {crello index: (is_text, text)}} from the original crello 4.0.0 test split."""
    import datasets
    ds = datasets.load_dataset("cyberagent/crello", split="test", revision="4.0.0")
    ds = ds.select_columns(["id", "type", "text"])
    want = set(ids)
    out = {}
    for row in ds:
        if row["id"] in want:
            out[row["id"]] = {i: (t == 1, s) for i, (t, s) in enumerate(zip(row["type"], row["text"]))}
    return out


def load_reference(test, crello_text):
    """{id: {"canvas_width", "canvas_height", "elements": {crello index: {box, is_text, text, z_rank}}}}
    with boxes and z-order from the curated designs."""
    ref = {}
    for sample in test:
        idx = sample["id"]
        original = crello_text.get(idx)
        if original is None:
            continue
        m = re.search(r"canvas width (\d+)px, canvas height (\d+)px", sample["conversations"][0]["value"])
        cw, ch = int(m.group(1)), int(m.group(2))
        new_to_orig = _new_index_to_original(sample)
        elements = {}
        for turn in sample["conversations"]:
            if turn["from"] != "gpt":
                continue
            for e in ELEMENT_JSON_RE.findall(turn["value"]):
                if e.strip() == "{}":
                    continue
                try:
                    ej = json.loads(e)
                except Exception:
                    continue
                if not all(k in ej for k in ("left", "top", "width", "height", "index")):
                    continue
                l, t, w, h = ej["left"], ej["top"], ej["width"], ej["height"]
                l, w = _unmap_pos_token(l, cw), _unmap_pos_token(w, cw)
                t, h = _unmap_pos_token(t, ch), _unmap_pos_token(h, ch)
                if not all(isinstance(v, (int, float)) for v in (l, t, w, h)):
                    continue
                orig = new_to_orig.get(ej["index"])
                if orig is None or orig not in original:
                    continue
                is_text, text = original[orig]
                elements[orig] = {"box": [l, t, l + w, t + h], "is_text": is_text, "text": text,
                                  "z_rank": float(ej.get("order", 0))}
        ref[idx] = {"canvas_width": cw, "canvas_height": ch, "elements": elements}
    return ref


def parse_prediction(design_dir, sample):
    """A run's prediction.txt -> {"canvas_width", "canvas_height", "elements": {crello index: ...}}."""
    pred_path, meta_path = os.path.join(design_dir, "prediction.txt"), os.path.join(design_dir, "meta.json")
    if not os.path.exists(pred_path) or not os.path.exists(meta_path):
        return None
    meta = json.load(open(meta_path))
    cw, ch = meta["canvas"][0], meta["canvas"][1]
    prediction = open(pred_path).read()
    new_to_orig = _new_index_to_original(sample)
    elements = {}
    try:
        blocks = BLOCK_RE.findall(prediction)
        for block in blocks:
            for e in ELEMENT_JSON_RE.findall(block):
                if e.strip() == "{}":
                    continue
                try:
                    ej = json.loads(e)
                except Exception:
                    continue
                if not all(k in ej for k in ("left", "top", "width", "height", "index")):
                    continue
                l, t, w, h = ej["left"], ej["top"], ej["width"], ej["height"]
                l, w = _unmap_pos_token(l, cw), _unmap_pos_token(w, cw)
                t, h = _unmap_pos_token(t, ch), _unmap_pos_token(h, ch)
                if not all(isinstance(v, (int, float)) for v in (l, t, w, h)):
                    continue
                rec = {"box": [l, t, l + w, t + h]}
                for k in ("font", "font_size", "color", "text_align", "capitalize", "letter_spacing",
                          "line_height"):
                    if k in ej:
                        rec[k] = ej[k]
                elements[ej["index"]] = rec
        # z-order: turn (block) first, then `order` inside the turn
        for block_idx, block in enumerate(blocks):
            for e in ELEMENT_JSON_RE.findall(block):
                if e.strip() == "{}":
                    continue
                try:
                    ej = json.loads(e)
                except Exception:
                    continue
                if "index" in ej and ej["index"] in elements:
                    elements[ej["index"]]["z_rank"] = block_idx * 1000.0 + float(ej.get("order", 0))
        elements = {new_to_orig[i]: e for i, e in elements.items() if i in new_to_orig}
    except Exception:
        elements = {}
    return {"canvas_width": cw, "canvas_height": ch, "elements": elements}


# ---------------------------------------------------------------- Val / Ove / Ali

def _is_invalid_box(box, canvas_width, canvas_height):
    xl, yl, xr, yr = box
    xl, yl = max(0, xl), max(0, yl)
    xr, yr = min(canvas_width, xr), min(canvas_height, yr)
    return abs((xr - xl) * (yr - yl)) < canvas_width * canvas_height / 100 / 100 * 10


def bbox_iou(b1, b2):
    xl, yl = max(b1[0], b2[0]), max(b1[1], b2[1])
    xr, yr = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xr - xl) * max(0.0, yr - yl)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _sample_ove(valid_boxes):
    n = len(valid_boxes)
    if n < 2:
        return 0.0
    return sum(bbox_iou(valid_boxes[i], valid_boxes[j]) for i in range(n) for j in range(i + 1, n)) / n


def ali_g(x):
    return -math.log(1 - x, 10) if x <= 1 else -math.log(0.01, 10)


def _sample_ali(valid_boxes, canvas_width, canvas_height):
    n = len(valid_boxes)
    if n <= 1:
        return 0.0
    theda = []
    for xl, yt, xr, yb in valid_boxes:
        xl, yt = max(0, xl), max(0, yt)
        xr, yb = min(canvas_width, xr), min(canvas_height, yb)
        l, t, r, b = xl / canvas_width, yt / canvas_height, xr / canvas_width, yb / canvas_height
        theda.append([l, t, (l + r) / 2, (t + b) / 2, r, b])
    theda = np.array(theda)
    ali = 0.0
    for i in range(n):
        axis_scores = []
        for j in range(6):
            xs = theda[:, j]
            axis_scores.append(ali_g(min(abs(xs[i] - xs[k]) for k in range(n) if k != i)))
        ali += min(axis_scores)
    return ali / n


# ---------------------------------------------------------------- IoU / IOPR / ARD

def compute_iou_sample(elements, gt_elements):
    ious = [bbox_iou(e["box"], gt_elements[i]["box"]) for i, e in elements.items() if i in gt_elements]
    return sum(ious) / len(ious) if ious else None


def compute_ard_sample(elements, gt_elements):
    vals = []
    for i, e in elements.items():
        gt_e = gt_elements.get(i)
        if gt_e is None:
            continue
        w, h = e["box"][2] - e["box"][0], e["box"][3] - e["box"][1]
        wgt, hgt = gt_e["box"][2] - gt_e["box"][0], gt_e["box"][3] - gt_e["box"][1]
        vals.append((math.atan2(wgt, hgt) - math.atan2(w, h)) ** 2)
    return sum(vals) / len(vals) if vals else None


def compute_iopr_sample(elements, gt_elements):
    idxs = sorted(set(elements) & set(gt_elements))
    n = len(idxs)
    if n < 2:
        return None
    violations = 0
    for a in range(n):
        for b in range(a + 1, n):
            i, j = idxs[a], idxs[b]
            if bbox_iou(elements[i]["box"], elements[j]["box"]) <= 0:
                continue
            gt_sign = gt_elements[i]["z_rank"] - gt_elements[j]["z_rank"]
            pred_sign = elements[i]["z_rank"] - elements[j]["z_rank"]
            if gt_sign == 0 or pred_sign == 0:
                continue
            if (gt_sign > 0) != (pred_sign > 0):
                violations += 1
    return violations / (n * (n - 1) / 2)


# ---------------------------------------------------------------- text rendering

_FONTS = None
_FONT_CACHE = {}


def _fonts():
    global _FONTS
    if _FONTS is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("cyberagent/crello", "resources/fonts.pickle", repo_type="dataset",
                               revision="5.1.0")
        _FONTS = pickle.load(open(path, "rb"))
    return _FONTS


def get_font(name, size):
    size = max(1, int(round(size)))
    key = (name, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    fonts = _fonts()
    entries = fonts.get(name) or next(iter(fonts.values()))
    entry = (next((e for e in entries if e.get("fontStyle") == "regular"), None)
             or next((e for e in entries if e.get("fontWeight") == "regular"), None)
             or next((e for e in entries if e.get("fontWeight") == "regular"), entries[0]))
    try:
        font = ImageFont.truetype(io.BytesIO(entry["bytes"]), size=size)
    except Exception:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _word_wrap_line_of(text, box_w, font, letter_spacing, draw):
    """Line index of every character, wrapping at spaces."""
    n = len(text)
    tokens = []
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\n":
            tokens.append((i, "\n"))
            i += 1
        else:
            is_space = ch == " "
            j = i + 1
            while j < n and (text[j] == " ") == is_space and text[j] != "\n":
                j += 1
            tokens.append((i, text[i:j]))
            i = j

    line_of = [0] * n
    x, line, line_has_content = 0.0, 0, False
    for start, token in tokens:
        if token == "\n":
            line += 1
            x, line_has_content = 0.0, False
            continue
        w = sum(draw.textlength(c, font=font) for c in token) + letter_spacing * len(token)
        if token[0] == " ":
            for k in range(len(token)):
                line_of[start + k] = line
            if not (line_has_content and x + w > box_w * _WRAP_TOLERANCE):
                x += w
            continue
        if line_has_content and x + w > box_w * _WRAP_TOLERANCE:
            line += 1
            x, line_has_content = 0.0, False
        for k in range(len(token)):
            line_of[start + k] = line
        x += w
        line_has_content = True
    return line_of


def render_text_alpha(text, font_name, font_size, box_w, box_h, letter_spacing=0.0, capitalize=False):
    box_w, box_h = max(1, int(round(box_w))), max(1, int(round(box_h)))
    if not text:
        return np.zeros((box_h, box_w), dtype=np.float32)
    if capitalize in (True, "true"):
        text = text.upper()
    font = get_font(font_name or "Roboto", font_size or 20)
    img = Image.new("L", (box_w, box_h), 0)
    draw = ImageDraw.Draw(img)
    line_h = (font_size or 20) * 1.2
    line_of = _word_wrap_line_of(text, box_w, font, letter_spacing, draw)
    x, cur_line = 0.0, 0
    for i, ch in enumerate(text):
        if line_of[i] != cur_line:
            cur_line, x = line_of[i], 0.0
        y = cur_line * line_h
        if ch in ("\n", " "):
            x += draw.textlength(ch if ch == " " else "", font=font) + (letter_spacing if ch == " " else 0)
            continue
        if y > box_h:
            continue
        draw.text((x, y), ch, font=font, fill=255)
        x += draw.textlength(ch, font=font) + letter_spacing
    return np.asarray(img, dtype=np.float32) / 255.0


def render_text_rgba(text, font_name, font_size, box_w, box_h, letter_spacing=0.0, capitalize=False,
                     color=None):
    alpha = render_text_alpha(text, font_name, font_size, box_w, box_h, letter_spacing, capitalize)
    h, w = alpha.shape
    r, g, b = (color[0], color[1], color[2]) if color and len(color) >= 3 else (128, 128, 128)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2] = r, g, b
    rgba[:, :, 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def load_ele_rgba(design_id, index, box_w, box_h):
    path = os.path.join(paths.ELEMENT_ROOT, design_id, f"ele_{index}.png")
    box_w, box_h = max(1, int(round(box_w))), max(1, int(round(box_h)))
    if not os.path.exists(path):
        return None
    return Image.open(path).convert("RGBA").resize((box_w, box_h), Image.BILINEAR)


def load_ele_alpha(design_id, index, box_w, box_h):
    img = load_ele_rgba(design_id, index, box_w, box_h)
    return None if img is None else np.asarray(img, dtype=np.float32)[:, :, 3] / 255.0


def _group_duplicate_text(text_indices, elements, gt_elements):
    """Texts with the same content (shadow / outline copies) form a group; returns the group of each
    text, the frontmost member of each group, and the text indices reduced to those members."""
    group_of, groups = {}, {}
    for i in text_indices:
        key = re.sub(r"\s+", "", (gt_elements[i]["text"] or "")).lower() or f"__empty_{i}"
        groups.setdefault(key, []).append(i)
    for gid, members in groups.items():
        for i in members:
            group_of[i] = gid
    frontmost = {gid: max(m, key=lambda i: elements[i]["z_rank"]) for gid, m in groups.items()}
    return group_of, frontmost, [i for i in text_indices if i == frontmost[group_of[i]]]


# ---------------------------------------------------------------- T.Occ / Rea

def compute_text_occlusion_sample(design_id, elements, gt_elements, canvas_w, canvas_h):
    scale = min(1.0, OCC_MAX_SIZE / max(canvas_w, canvas_h))
    stamps = {}
    for idx, e in elements.items():
        gt_e = gt_elements.get(idx)
        is_text = bool(gt_e and gt_e["is_text"])
        l, t = int(round(e["box"][0] * scale)), int(round(e["box"][1] * scale))
        w = max(1, int(round((e["box"][2] - e["box"][0]) * scale)))
        h = max(1, int(round((e["box"][3] - e["box"][1]) * scale)))
        if is_text and "font" in e:
            alpha = render_text_alpha(gt_e["text"] if gt_e else "", e.get("font"),
                                      (e.get("font_size") or 20) * scale, w, h,
                                      (e.get("letter_spacing") or 0) * scale, e.get("capitalize"))
        else:
            alpha = load_ele_alpha(design_id, idx, w, h)
        if alpha is not None:
            stamps[idx] = (t, l, alpha)

    text_indices = [i for i in elements if gt_elements.get(i, {}).get("is_text") and i in stamps]
    group_of, _, text_indices = _group_duplicate_text(text_indices, elements, gt_elements)
    ratios = []
    for ti in text_indices:
        t0, l0, ink = stamps[ti]
        h0, w0 = ink.shape
        ink_mask = ink > 0.3
        total_ink = int(ink_mask.sum())
        if total_ink == 0:
            continue
        visibility = np.ones((h0, w0), dtype=np.float32)
        z0, same_group = elements[ti]["z_rank"], group_of.get(ti)
        for idx, e in elements.items():
            if idx == ti or e["z_rank"] <= z0 or idx not in stamps:
                continue
            if same_group is not None and group_of.get(idx) == same_group:
                continue
            t1, l1, a1 = stamps[idx]
            h1, w1 = a1.shape
            oy0, oy1 = max(t0, t1), min(t0 + h0, t1 + h1)
            ox0, ox1 = max(l0, l1), min(l0 + w0, l1 + w1)
            if oy1 <= oy0 or ox1 <= ox0:
                continue
            visibility[oy0 - t0:oy1 - t0, ox0 - l0:ox1 - l0] *= 1 - a1[oy0 - t1:oy1 - t1, ox0 - l1:ox1 - l1]
        ratios.append(float(((visibility < 0.5) & ink_mask).sum()) / total_ink)
    return ratios


def _composite_background(design_id, elements, gt_elements, canvas_w, canvas_h, scale):
    """Every non-text element and every non-frontmost duplicate text, in crello index order, on white."""
    w, h = max(1, int(round(canvas_w * scale))), max(1, int(round(canvas_h * scale)))
    canvas = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    text_all = [i for i in elements if gt_elements.get(i, {}).get("is_text")]
    _, _, frontmost = _group_duplicate_text(text_all, elements, gt_elements)
    frontmost = set(frontmost)
    for idx in sorted(i for i in elements if i not in text_all or i not in frontmost):
        e = elements[idx]
        bw = max(1, int(round((e["box"][2] - e["box"][0]) * scale)))
        bh = max(1, int(round((e["box"][3] - e["box"][1]) * scale)))
        if idx in text_all and "font" in e:
            gt_e = gt_elements.get(idx)
            img = render_text_rgba(gt_e["text"] if gt_e else "", e.get("font"),
                                   (e.get("font_size") or 20) * scale, bw, bh,
                                   (e.get("letter_spacing") or 0) * scale, e.get("capitalize"), e.get("color"))
        else:
            img = load_ele_rgba(design_id, idx, bw, bh)
        if img is None:
            continue
        l, t = int(round(e["box"][0] * scale)), int(round(e["box"][1] * scale))
        try:
            canvas.alpha_composite(img, (l, t))
        except ValueError:      # the box crosses the canvas edge: paste the visible part
            dx0, dy0 = max(0, l), max(0, t)
            dx1, dy1 = min(w, l + img.width), min(h, t + img.height)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            ox0, oy0 = dx0 - l, dy0 - t
            canvas.alpha_composite(img.crop((ox0, oy0, ox0 + dx1 - dx0, oy0 + dy1 - dy0)), (dx0, dy0))
    return canvas.convert("RGB")


def _sobel_gradient_map(rgb_image):
    """PosterLayout's img_to_g_xy (uint8 Sobel, normalised by the image maximum to [0, 255])."""
    gray = np.uint8(cv2.cvtColor(np.asarray(rgb_image.convert("RGB")), cv2.COLOR_RGB2GRAY))
    grad_x = cv2.Sobel(gray, -1, 1, 0)
    grad_y = cv2.Sobel(gray, -1, 0, 1)
    grad_xy = ((grad_x.astype(np.float64) ** 2 + grad_y.astype(np.float64) ** 2) / 2) ** 0.5
    max_val = grad_xy.max()
    return np.zeros_like(grad_xy) if max_val <= 0 else grad_xy / max_val * 255


def compute_rea_sample(design_id, elements, gt_elements, canvas_w, canvas_h):
    scale = min(1.0, OCC_MAX_SIZE / max(canvas_w, canvas_h))
    grad_xy = _sobel_gradient_map(
        _composite_background(design_id, elements, gt_elements, canvas_w, canvas_h, scale)) / 255.0
    text_all = [i for i in elements if gt_elements.get(i, {}).get("is_text")]
    _, _, frontmost = _group_duplicate_text(text_all, elements, gt_elements)
    h, w = grad_xy.shape
    mask = np.zeros((h, w), dtype=bool)
    for idx in frontmost:
        box = elements[idx]["box"]
        if _is_invalid_box(box, canvas_w, canvas_h):
            continue
        l, t = max(0, int(round(box[0] * scale))), max(0, int(round(box[1] * scale)))
        r, b = min(w, int(round(box[2] * scale))), min(h, int(round(box[3] * scale)))
        if r > l and b > t:
            mask[t:b, l:r] = True
    area = int(mask.sum())
    return float(grad_xy[mask].sum() / area) if area else 0.0


# ---------------------------------------------------------------- driver

def compute_all(design_id, sample, ref):
    result = {"val_total": None, "val_invalid": None, "ove": None, "ali": None, "iou": None,
              "iopr": None, "ard": None, "rea": None, "text_occlusion_ratios": []}
    if sample is None or not sample["elements"]:
        return result
    elements = sample["elements"]
    boxes = [e["box"] for e in elements.values()]
    cw, ch = sample["canvas_width"], sample["canvas_height"]
    valid = [b for b in boxes if not _is_invalid_box(b, cw, ch)]
    result["val_total"], result["val_invalid"] = len(boxes), len(boxes) - len(valid)
    result["ove"] = _sample_ove(valid)
    result["ali"] = _sample_ali(valid, cw, ch)
    if ref is not None:
        gt = ref["elements"]
        result["iou"] = compute_iou_sample(elements, gt)
        result["iopr"] = compute_iopr_sample(elements, gt)
        result["ard"] = compute_ard_sample(elements, gt)
        try:
            result["text_occlusion_ratios"] = compute_text_occlusion_sample(design_id, elements, gt, cw, ch)
        except Exception as exc:
            print(f"  {design_id}: T.Occ failed ({exc})")
        try:
            result["rea"] = compute_rea_sample(design_id, elements, gt, cw, ch)
        except Exception as exc:
            print(f"  {design_id}: Rea failed ({exc})")
    return result


def _work(job):
    design_id, design_dir, sample, ref = job
    pred = parse_prediction(design_dir, sample) if design_dir else None
    return design_id, compute_all(design_id, pred, ref)


def average(per_sample):
    def mean(k):
        vals = [v[k] for v in per_sample.values() if v.get(k) is not None]
        return sum(vals) / len(vals) if vals else None
    total = sum(v["val_total"] or 0 for v in per_sample.values())
    invalid = sum(v["val_invalid"] or 0 for v in per_sample.values())
    occ = [r for v in per_sample.values() for r in v["text_occlusion_ratios"]]
    return {"Val": 1 - invalid / total if total else None, "Ove": mean("ove"), "Ali": mean("ali"),
            "IoU": mean("iou"), "IOPR": mean("iopr"), "ARD": mean("ard"),
            "T.Occ": sum(occ) / len(occ) if occ else None, "Rea": mean("rea")}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output directory of inference/run_pipeline.py")
    ap.add_argument("--out", help="default: <run>/rule_metrics.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    test = json.load(open(paths.TEST_JSON, encoding="utf-8"))
    ids = [s["id"] for s in test]
    dirs = {}
    for name in os.listdir(a.run):
        m = re.match(r"^\d+_(.+)$", name)
        if m and os.path.isdir(os.path.join(a.run, name)):
            dirs[m.group(1)] = os.path.join(a.run, name)
    print(f"{len(dirs)} designs in {a.run}; loading the references", flush=True)
    ref = load_reference(test, load_crello_text(ids))
    _fonts()

    jobs = [(s["id"], dirs.get(s["id"]), s, ref.get(s["id"])) for s in test]
    per_sample = {}
    with Pool(a.workers) as pool:
        for n, (design_id, res) in enumerate(pool.imap(_work, jobs, chunksize=4), 1):
            per_sample[design_id] = res
            if n % 250 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    per_sample = {i: per_sample[i] for i in ids}
    avg = average(per_sample)
    out = a.out or os.path.join(a.run, "rule_metrics.json")
    with open(out, "w") as fh:
        json.dump({"average": avg, "per_sample": per_sample}, fh, indent=1)
    scored = sum(1 for v in per_sample.values() if v["val_total"])
    print(f"{scored}/{len(ids)} designs scored -> {out}")
    print("  ".join(f"{k} {v:.4f}" for k, v in avg.items() if v is not None))


if __name__ == "__main__":
    main()
