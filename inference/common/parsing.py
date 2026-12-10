"""Parsing and repair for the planner's and the predictor's outputs.

Neither model is constrained to valid output at inference, and a turn that fails to parse would stall
the loop forever. Everything here degrades instead of raising: the planner path always ends up with
at least one unassigned element to place, and the predictor path always ends up with a (possibly
empty) list of well-formed elements. The repairs that fired are returned so they land in the run log
rather than disappearing.
"""
from __future__ import annotations

import json
import re

from .prompt_render import ROLES

_OBJ = re.compile(r"\{.*?\}", re.DOTALL)
_POS = re.compile(r"^pos_(\d+)$")
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

NUM_POS_BINS = 224

# Attributes the crello element schema needs on a text element. If any is absent the parser drops
# the element silently at render time, so a partial text prediction would just vanish.
TEXT_ATTRS = (
    "color", "angle", "font_size", "text_align", "line_height",
    "font", "capitalize", "letter_spacing",
)
TEXT_DEFAULTS = {
    "color": [0, 0, 0], "angle": 0, "font_size": 32, "text_align": "left",
    "line_height": 1.0, "font": "Montserrat", "capitalize": "false", "letter_spacing": 0.0,
}


def _balanced_json(text: str):
    """First balanced {...} in `text`, decoded. Tolerates prose or fences around it."""
    text = _FENCE.sub("", text)
    depth = start = 0
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# --------------------------------------------------------------------------- planner


def _find_instruction(obj, plan):
    """The layout_instruction, wherever the model put it.

    Nesting is the thing models get wrong here, not the text. Observed in a real run: a detailed,
    correct instruction written as a SIBLING of `turn_plan` rather than a member of it. Looking
    only inside `turn_plan` threw it away and handed the predictor a placeholder, which is a
    quieter failure than a parse error and never triggered a retry.

    Searched innermost-first so a well-formed plan is unaffected: turn_plan, then the top level,
    then any nested object.
    """
    # (source, where-to-report). `None` means "the expected place", so the caller stays quiet;
    # anything else is a recovery and gets logged, which is how the run record shows it happened.
    for src, where in ((plan, None), (obj, "$.layout_instruction")):
        if isinstance(src, dict) and src is not None:
            v = src.get("layout_instruction")
            if isinstance(v, str) and v.strip():
                return v.strip(), (where if src is not plan else None)
    found = []

    def walk(o, path):
        if found or not isinstance(o, (dict, list)):
            return
        items = o.items() if isinstance(o, dict) else enumerate(o)
        for k, v in items:
            if k == "layout_instruction" and isinstance(v, str) and v.strip():
                found.append((v.strip(), f"{path}.{k}"))
                return
            walk(v, f"{path}.{k}")

    walk(obj, "$")
    return found[0] if found else (None, None)

def parse_turn_plan(raw: str, *, remaining, used_group_ids, turn: int):
    """(plan | None, repairs). None means the caller should retry or force a group."""
    repairs: list[str] = []
    obj = _balanced_json(raw or "")
    if obj is None:
        return None, ["unparseable"]
    plan = obj.get("turn_plan", obj)
    if not isinstance(plan, dict):
        return None, ["turn_plan not an object"]

    elements = plan.get("elements")
    if not isinstance(elements, list):
        return None, ["elements missing"]
    remaining_set = set(remaining)
    kept, seen = [], set()
    for e in elements:
        try:
            e = int(e)
        except (TypeError, ValueError):
            continue
        if e in seen:
            repairs.append(f"dup {e}")
            continue
        if e not in remaining_set:
            repairs.append(f"not-remaining {e}")
            continue
        seen.add(e)
        kept.append(e)
    if not kept:
        return None, repairs + ["no valid elements"]
    if kept != sorted(kept):
        repairs.append("resorted")
    kept.sort()

    role = plan.get("role")
    if role not in ROLES:
        match = next((r for r in ROLES if isinstance(role, str) and r.split("/")[0] in role), None)
        role = match or ("background block" if turn == 0 else "content block")
        repairs.append(f"role->{role}")

    gid = plan.get("group_id")
    if not isinstance(gid, int) or gid < 0 or gid in used_group_ids:
        gid = (max(used_group_ids) + 1) if used_group_ids else 0
        repairs.append(f"group_id->{gid}")

    rationale = plan.get("rationale")
    if not isinstance(rationale, dict):
        rationale = {}
    for k in ("why_this_group", "why_now", "why_this_layout"):
        rationale.setdefault(k, "")

    instruction, where = _find_instruction(obj, plan)
    if instruction and where:
        # recovered from outside turn_plan, which is where models misplace it
        repairs.append(f"layout_instruction recovered from {where}")
    complete = bool(instruction)
    if not complete:
        instruction = f"Place the elements of this {role} sensibly on the canvas."
        repairs.append("layout_instruction synthesized")

    return {
        "_complete": complete,      # False -> the caller should re-draw before accepting this
        "group_id": gid,
        "role": role,
        "elements": kept,
        "rationale": rationale,
        "layout_instruction": instruction,
    }, repairs


RATIONALE_KEYS = ("why_this_group", "why_now", "why_this_layout")


def parse_groupgiven_plan(raw: str, group: dict):
    """(plan | None, repairs) for the group-given planner, whose reply is
    `{"rationale": {...}, "layout_instruction": "..."}` and nothing about the group.

    The group comes from `group`, never from the reply: the model was trained not to repeat it, and
    one that did must not be able to change it. Completeness is judged as in `parse_turn_plan` --
    a reply without a layout instruction is re-drawn.
    """
    obj = _balanced_json(raw or "")
    if obj is None:
        return None, ["unparseable"]
    repairs: list[str] = []
    plan = obj.get("turn_plan", obj)
    if not isinstance(plan, dict):
        return None, ["reply not an object"]
    if any(k in plan for k in ("group_id", "role", "elements")):
        repairs.append("group fields in reply ignored")
    rationale = plan.get("rationale")
    if not isinstance(rationale, dict):
        rationale = {}
        repairs.append("rationale missing")
    rationale = {k: rationale.get(k, "") if isinstance(rationale.get(k, ""), str) else ""
                 for k in RATIONALE_KEYS}
    instruction, where = _find_instruction(obj, plan)
    if instruction and where:
        repairs.append(f"layout_instruction recovered from {where}")
    complete = bool(instruction)
    if not complete:
        instruction = f"Place the elements of this {group['role']} sensibly on the canvas."
        repairs.append("layout_instruction synthesized")
    return {
        "_complete": complete,
        "group_id": group["group_id"],
        "role": group["role"],
        "elements": list(group["elements"]),
        "rationale": rationale,
        "layout_instruction": instruction,
    }, repairs


def groupgiven_reply(plan: dict) -> str:
    """The assistant turn as the group-given planner was trained to write it: compact JSON."""
    return json.dumps({"rationale": {k: plan["rationale"].get(k, "") for k in RATIONALE_KEYS},
                       "layout_instruction": plan["layout_instruction"]},
                      ensure_ascii=False, separators=(",", ":"))


def forced_plan(remaining, used_group_ids, record, turn: int) -> dict:
    """Last resort so the loop always makes progress. Takes exactly one element."""
    e = min(remaining)
    if turn == 0:
        role = "background block"
    else:
        role = "content block" if not record.is_image(e) else "decorative block"
    return {
        "group_id": (max(used_group_ids) + 1) if used_group_ids else 0,
        "role": role,
        "elements": [e],
        "rationale": {
            "why_this_group": "Fallback: the planner produced no usable group.",
            "why_now": "Remaining elements must still be placed.",
            "why_this_layout": "No planner guidance was available.",
        },
        "layout_instruction": f"Place element {e} in a reasonable position on the canvas.",
    }


# --------------------------------------------------------------------------- predictor


class Candidate:
    __slots__ = ("elements", "line", "coverage", "dropped", "clamped")

    def __init__(self, elements, dropped, clamped):
        self.elements = elements
        self.dropped = dropped
        self.clamped = clamped
        self.coverage = 0.0
        self.line = ""

    def rebuild(self):
        self.line = " ".join(
            json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in self.elements
        )
        return self.line

    def meta(self):
        return {
            "coverage": round(self.coverage, 3),
            "n_elements": len(self.elements),
            "dropped": self.dropped,
            "clamped": self.clamped,
        }


def _clamp_pos(value, clamped, key):
    """Normalise one geometry field to either a valid `pos_N` token or a plain number.

    The model occasionally emits a bare quoted number (`"height":"394"`) instead of a token.
    `unmap_pos_tokens` only rewrites `pos_N`, so such a value reaches the renderer as a STRING and
    skia raises deep inside `render()` -- which is caught and turns the whole canvas blank. Coercing
    it to an int here keeps it as a raw pixel value, which is what the renderer does with any
    non-discretised coordinate anyway.
    """
    if isinstance(value, str):
        m = _POS.match(value)
        if m:
            n = int(m.group(1))
            if not 0 <= n <= NUM_POS_BINS - 1:
                clamped.append(key)
                return f"pos_{max(0, min(NUM_POS_BINS - 1, n))}"
            return value
        try:
            clamped.append(f"{key}:str->num")
            return int(float(value))
        except (TypeError, ValueError):
            clamped.append(f"{key}:unparseable")
            return "pos_0"
    if isinstance(value, (int, float)):
        return value
    clamped.append(f"{key}:bad-type")
    return "pos_0"


def is_usable_prediction(raw: str, target_ids) -> bool:
    """Did this draw actually place every element of the group?

    The acceptance test for resampling, kept next to the parser so "usable" means exactly what the
    parser can use. It asks for a JSON object per target element, each with an `index` naming one
    of them and all four box fields present -- deliberately not a full sanitisation, because
    clamping an out-of-range coordinate is a repair, while answering in prose is not.

    Missing even one element is a rejection: a candidate that left part of the group out should
    not be competing with candidates that placed everything.
    """
    target = set(target_ids)
    if not target:
        return True
    seen = set()
    for chunk in _OBJ.findall(raw or ""):
        try:
            d = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        idx = d.get("index")
        if not isinstance(idx, int) or idx not in target:
            continue
        if any(k not in d for k in ("left", "top", "width", "height")):
            continue
        seen.add(idx)
    return seen == target


def sanitize_prediction(raw: str, target_ids, record, gt_attrs=None) -> Candidate:
    """Keep only well-formed elements of this group, in the order the model emitted them."""
    target = list(target_ids)
    target_set = set(target)
    dropped, clamped, seen, out = [], [], set(), []
    for chunk in _OBJ.findall(raw or ""):
        try:
            d = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        idx = d.get("index")
        if not isinstance(idx, int):
            continue
        if idx not in target_set:
            dropped.append(idx)
            continue
        if idx in seen:
            continue
        seen.add(idx)
        for k in ("left", "top", "width", "height"):
            if k not in d:
                clamped.append(f"{idx}.{k}:missing")
                d[k] = "pos_0" if k in ("left", "top") else "pos_56"
            d[k] = _clamp_pos(d[k], clamped, f"{idx}.{k}")
        if not record.is_image(idx):
            for a in TEXT_ATTRS:
                if a not in d or d[a] is None:
                    d[a] = (gt_attrs or {}).get(idx, {}).get(a, TEXT_DEFAULTS[a])
        out.append(d)
    cand = Candidate(out, dropped, clamped)
    cand.coverage = len(seen) / max(1, len(target))
    cand.rebuild()
    return cand
