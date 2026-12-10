"""One judged turn, read back from the run directory the pipeline is writing.

A case is everything the judge sees at one turn: the plan, the canvas before it, every candidate's
render and element JSON, and the artwork of the elements involved. It is loaded from disk, from the
files the pipeline has just written for the turn, so what the judge is shown is exactly what the
run recorded.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh) if path.endswith(".json") else fh.read()
    except Exception:
        return default


@dataclass
class Candidate:
    k: int
    png: str
    text: str                      # the candidate's element JSON, as committed if chosen
    meta: dict = field(default_factory=dict)


@dataclass
class Case:
    run: str
    dirname: str                   # the design's directory under `run`
    design_id: str
    turn: str                      # "turn_02"
    turn_index: int
    canvas: tuple[int, int]
    plan: dict                     # the `turn_plan` object
    target_ids: list[int]
    render_text: list[str]
    candidates: list[Candidate]
    previous_canvas: str | None    # canvas as it stood before this turn, if any
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.dirname}/{self.turn}"

    def target_lines(self) -> str:
        """`element 16: kind=text, text="..."` / `element 22: kind=image, asset=<image:asset:22>`.

        Image elements carry a real picture slot, the same artwork the predictor is shown, so the
        judge can tell "this element is missing" from "this element is placed but tiny".
        """
        have = dict(self.assets_for(self.target_ids))
        out = []
        for i in self.target_ids:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "":
                out.append(f"element {i}: kind=image, asset=<image:asset:{i}>" if i in have
                           else f"element {i}: kind=image")
            else:
                out.append(f"element {i}: kind=text, text={json.dumps(t, ensure_ascii=False)}")
        return "\n".join(out)

    def previous_accepted(self) -> str:
        """Every element committed BEFORE this turn, read back from each turn's accepted.txt."""
        ddir = os.path.join(self.run, self.dirname)
        turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
        out = []
        for t in turns[: self.turn_index]:
            p = os.path.join(ddir, t, "accepted.txt")
            if os.path.exists(p):
                out.append(open(p, encoding="utf-8").read().strip())
        return "\n".join(x for x in out if x)

    def previous_element_ids(self) -> list[int]:
        """Element indices placed before this turn, in the order they were committed."""
        seen, out = set(), []
        for m in re.finditer(r"\{[^{}]*\}", self.previous_accepted()):
            try:
                o = json.loads(m.group(0))
            except Exception:
                continue
            i = o.get("index")
            if isinstance(i, int) and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def assets_for(self, indices) -> list[tuple[int, str]]:
        """(element index, asset png) for the image elements among `indices`, in that order."""
        paths = self.meta.get("asset_paths") or []
        out = []
        for i in indices:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "" and i < len(paths) and paths[i] and os.path.exists(paths[i]):
                out.append((i, paths[i]))
        return out

    def element_lines(self, indices) -> str:
        """The inventory lines for `indices`, image elements with their artwork slot."""
        have = dict(self.assets_for(indices))
        out = []
        for i in indices:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "":
                out.append(f"element {i}: kind=image, asset=<image:asset:{i}>" if i in have
                           else f"element {i}: kind=image")
            else:
                out.append(f'element {i}: kind=text, text={json.dumps(t, ensure_ascii=False)}')
        return "\n".join(out)


def load_case(run: str, dirname: str, turn: str) -> Case | None:
    ddir = os.path.join(run, dirname)
    tdir = os.path.join(ddir, turn)
    meta = _load(os.path.join(ddir, "meta.json"), {}) or {}
    plan = (_load(os.path.join(tdir, "planner_plan.json"), {}) or {}).get("turn_plan") or {}
    if not plan:
        return None

    per_cand = (_load(os.path.join(tdir, "cand_meta.json"), {}) or {}).get("candidates") or []
    cands, k = [], 0
    while os.path.exists(os.path.join(tdir, f"cand_{k}.png")):
        cands.append(Candidate(
            k=k,
            png=os.path.join(tdir, f"cand_{k}.png"),
            text=_load(os.path.join(tdir, f"cand_{k}.txt"), "") or "",
            meta=per_cand[k] if k < len(per_cand) else {},
        ))
        k += 1
    if not cands:
        return None

    turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
    ti = turns.index(turn)
    prev = None
    if ti > 0:
        p = os.path.join(ddir, turns[ti - 1], "canvas.png")
        prev = p if os.path.exists(p) else None

    canvas = meta.get("canvas") or [0, 0]
    return Case(
        run=run,
        dirname=dirname,
        design_id=meta.get("design_id") or dirname.split("_", 1)[-1],
        turn=turn,
        turn_index=ti,
        canvas=(int(canvas[0]), int(canvas[1])),
        plan=plan,
        target_ids=[int(i) for i in (plan.get("elements") or [])],
        render_text=meta.get("render_text") or [],
        candidates=cands,
        previous_canvas=prev,
        meta=meta,
    )
