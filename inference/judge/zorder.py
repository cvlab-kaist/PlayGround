"""Design-global z-order for the judge's prompts.

The predictor writes `order` as a rank WITHIN its group, restarting at 0 every turn. That is what
the checkpoint was trained on and what the predictor keeps being shown, but it is useless to the
judge: `order: 0` on a title says nothing about whether the title is above or below the photo
placed two turns ago, and "hidden by another element" is exactly what the judge is asked to
diagnose. So every element JSON in a judge prompt is renumbered to its design-global rank.

group -> global loses nothing: a global rank is the position of an element in the sequence the
renderer draws (each turn's elements sorted by their group rank, turns stacked in order), so
(turn, group rank) determines it uniquely.
"""
from __future__ import annotations

import json
import os
import re

OBJ = re.compile(r"\{[^{}]*\}")


def elements_of(text: str) -> list[dict]:
    out = []
    for m in OBJ.finditer(text or ""):
        try:
            o = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(o.get("index"), int):
            out.append(o)
    return out


def previous_bands(case) -> list[list[dict]]:
    """The elements committed by each turn before this one, oldest first.

    Read per turn rather than from the joined text because the turn boundary IS the band boundary.
    """
    ddir = os.path.join(case.run, case.dirname)
    turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
    out = []
    for t in turns[: case.turn_index]:
        p = os.path.join(ddir, t, "accepted.txt")
        if os.path.exists(p):
            out.append(elements_of(open(p, encoding="utf-8").read()))
    return out


def _order(e: dict) -> int:
    o = e.get("order")
    return o if isinstance(o, int) else 0


def renumber(text: str, mapping: dict[int, int]) -> str:
    """The same elements with `order` replaced. Elements the mapping omits are left alone."""
    def sub(m):
        try:
            o = json.loads(m.group(0))
        except Exception:
            return m.group(0)
        i = o.get("index")
        if not isinstance(i, int) or i not in mapping:
            return m.group(0)
        o["order"] = mapping[i]
        return json.dumps(o, ensure_ascii=False)

    return OBJ.sub(sub, text or "")


def globalise_candidate(case, text: str) -> str:
    """One candidate's elements with `order` rewritten to design-global ranks.

    The candidate is always the LAST band, so it starts after every element committed before.
    """
    offset = sum(len(b) for b in previous_bands(case))
    cand = sorted(elements_of(text), key=_order)
    return renumber(text, {e["index"]: offset + r for r, e in enumerate(cand)})
