"""The judge loop: verify the predictor's candidates, retry with a rewritten instruction, and
force a final choice when no round accepts.

    round 1..max_iterations   prompt 06 (select: N candidates) or 08 (validate: one candidate)
                              -> accept, or retry_with_feedback with a new layout_instruction,
                                 which re-draws the group under that instruction
    no round accepted         prompt 07 picks among the candidate each round ranked first

The prompt templates are `$name` templates. Slots used by 06/07/08:

    $canvas_width $canvas_height          canvas size in px
    $current_group_json                   the turn_plan, pretty-printed
    $current_group_element_lines          the group's elements, image elements with their artwork
    $target_group_elements                the same list (07)
    $previous_element_lines               elements placed before this turn, with their artwork
    $candidate_k_prediction               candidate k's element JSON, `order` made design-global
    $candidate_block                      `[CANDIDATE k]` + its picture, for every candidate (07)
    $previous_canvas_block                `[CANVAS BEFORE THIS TURN]` + its picture (07)
    $n_candidates $max_candidate          N and N-1
    $current_iteration $max_iterations    round counter
    $tool_history                         what earlier rounds decided

Every `<image>` is bound by name to the picture its heading refers to -- `[CANDIDATE 3]` takes
cand_3.png -- never by position.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re

from . import backends, zorder
from .cases import Candidate
from .reply import parse_reply

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
SELECT_PROMPT = "06_choose_and_refine_full_context.txt"
VALIDATE_PROMPT = "08_validate_single_candidate.txt"
FINAL_PROMPT = "07_force_choose_finalists.txt"
MARKER = re.compile(r"<image:([^>]+)>")


def load_prompt(name: str) -> str:
    with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def render_template(template: str, values: dict) -> str:
    """`$name` substitution, longest name first so `$canvas_width` beats `$canvas`."""
    out = template
    for k in sorted(values, key=len, reverse=True):
        out = out.replace(f"${k}", str(values[k]))
    return out


def build_prompt(case, template: str, *, extra_values: dict | None = None
                 ) -> tuple[str, list[str]]:
    """(prompt text, image paths in the order the text asks for them)."""
    registry: dict[str, str] = {}

    prev_block = ""
    if case.previous_canvas:
        registry["prev"] = case.previous_canvas
        prev_block = "[CANVAS BEFORE THIS TURN]\n<image:prev>\n"

    blocks = []
    for c in case.candidates:
        registry[f"cand:{c.k}"] = c.png
        blocks.append(f"[CANDIDATE {c.k}]\n<image:cand:{c.k}>\n")

    # the artwork of every element the prompt lists -- this group's and the ones already placed
    for i, path in case.assets_for(case.previous_element_ids() + case.target_ids):
        registry[f"asset:{i}"] = path

    text = template
    # turn 0 has nothing before it: drop the heading and its slot together
    if not prev_block:
        text = re.sub(r"\n*\[CANVAS BEFORE THIS TURN\]\s*\n\s*<image>\s*", "\n\n", text)
    # drop the blocks of candidates this case does not have (06 spells out five)
    for k in range(len(case.candidates), 16):
        text = re.sub(rf"\n*\[CANDIDATE {k}\][^\[]*", "\n", text)
        text = re.sub(rf"\n*\[PREDICTION[^\]]*CANDIDATE {k}\][^\[]*", "\n", text)
        text = text.replace(f"$candidate_{k}_prediction", "")

    values = {
        "canvas_width": case.canvas[0],
        "canvas_height": case.canvas[1],
        "current_group_json": json.dumps(case.plan, ensure_ascii=False, indent=2),
        "target_group_elements": case.target_lines(),
        "current_group_element_lines": case.element_lines(case.target_ids),
        "previous_element_lines": (case.element_lines(case.previous_element_ids())
                                   or "(nothing placed yet)"),
        "candidate_block": "\n".join(blocks),
        "previous_canvas_block": prev_block,
        "n_candidates": len(case.candidates),
        "max_candidate": len(case.candidates) - 1,
    }
    for c in case.candidates:
        values[f"candidate_{c.k}_prediction"] = zorder.globalise_candidate(case, c.text.strip())
    values.update(extra_values or {})

    text = render_template(text, values)

    # a template that never mentions $previous_canvas_block still gets the picture, first
    if prev_block and "<image:prev>" not in text and "[CANVAS BEFORE THIS TURN]" not in text:
        text = prev_block + "\n" + text

    def bind(m):
        """A bare `<image>` takes the picture of the heading above it."""
        before = text[: m.start()]
        head = None
        for pat, key in ((r"\[CANDIDATE (\d+)\][^\[]*$", "cand"),
                         (r"\[CANVAS BEFORE THIS TURN\][^\[]*$", "prev"),
                         (r"\[ELEMENT (\d+) ASSET\][^\[]*$", "asset")):
            mm = re.search(pat, before, re.DOTALL)
            if mm:
                head = f"{key}:{mm.group(1)}" if mm.groups() else key
                break
        if head is None or head not in registry:
            raise ValueError(f"{case.label}: a bare '<image>' at char {m.start()} has no usable "
                             f"heading above it (resolved to {head!r})")
        return f"<image:{head}>"

    text = re.sub(r"<image>", bind, text)

    images, out, pos = [], [], 0
    for m in MARKER.finditer(text):
        key = m.group(1)
        if key not in registry:
            raise ValueError(f"{case.label}: unknown image marker {m.group(0)}")
        images.append(registry[key])
        out.append(text[pos:m.start()])
        out.append("<image>")
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), images


def run_case(case, template, backend, out_dir, *, retry_runner=None, retry_n=5,
             retry_temperature=1.0, iteration=1, max_iterations=1, tool_history=None,
             artifact_subdir=None, execute_actions=True) -> dict:
    """One judge call. A retry it asks for is executed here when `execute_actions`."""
    extra = {
        "current_iteration": iteration,
        "max_iterations": max_iterations,
        "tool_history": (json.dumps(tool_history, ensure_ascii=False, indent=2)
                         if tool_history else "(none; this is the first judge call)"),
    }
    text, images = build_prompt(case, template, extra_values=extra)
    raw, info = backend.complete(backends.build_parts(text, images))
    decision = parse_reply(raw, len(case.candidates))

    cdir = os.path.join(out_dir, case.dirname, case.turn)
    if artifact_subdir:
        cdir = os.path.join(cdir, artifact_subdir)
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(cdir, "raw.txt"), "w", encoding="utf-8") as fh:
        fh.write(raw)

    chosen = decision["choice"]
    row = {
        "case": case.label,
        "design_id": case.design_id,
        "turn": case.turn,
        "n_candidates": len(case.candidates),
        "choice": chosen,
        "reason": decision["reason"],
        "raw": raw,
        "mode": decision["mode"],
        "action": decision["action"],
        "tool_executed": False,
        "retry_reason": decision["retry_reason"],
        "layout_instruction": decision["layout_instruction"],
        "chosen_png": case.candidates[chosen].png,
        **{k: v for k, v in info.items() if k in ("backend", "model", "seconds", "error",
                                                  "finish_reason", "dropped_fields")},
    }
    if info.get("usage"):
        row["tokens"] = info["usage"].get("total_tokens")
        row["usage"] = info["usage"]

    # `retry_with_feedback` is a claim about the predictor, so the only way to see whether it was
    # right is to ask the predictor again with the rewritten instruction.
    instruction = decision["layout_instruction"]
    if (execute_actions and retry_runner is not None
            and decision["action"] == "retry_with_feedback" and instruction):
        row["retry"] = retry_runner.run(case, instruction, n=retry_n,
                                        temperature=retry_temperature,
                                        out_dir=os.path.join(cdir, "retry"))
        row["tool_executed"] = True
    with open(os.path.join(cdir, "decision.json"), "w", encoding="utf-8") as fh:
        json.dump(row, fh, ensure_ascii=False, indent=2)
    return row


def run_iterative_case(case, template, final_template, backend, out_dir, *, retry_runner,
                       retry_n=5, retry_temperature=1.0, max_iterations=3) -> dict:
    """Validate predictor retries, then force-select among per-iteration winners.

    Each judge call contributes the candidate it ranked first to the final pool. The last allowed
    call is decision-only: unless it accepts, its requested retry is not executed and the
    accumulated winners go straight to the forced final selection.
    """
    current = case
    history, champions, iterations = [], [], []
    accepted = None

    for it in range(1, max_iterations + 1):
        row = run_case(
            current, template, backend, out_dir,
            retry_runner=retry_runner, retry_n=retry_n,
            retry_temperature=retry_temperature, iteration=it,
            max_iterations=max_iterations, tool_history=history,
            artifact_subdir=f"iteration_{it:02d}", execute_actions=it < max_iterations)
        row["input_candidates"] = [
            {"k": c.k, "png": c.png, "text": c.text, "meta": c.meta}
            for c in current.candidates]
        chosen = current.candidates[row["choice"]]
        champions.append(Candidate(len(champions), chosen.png, chosen.text,
                                   meta={**(chosen.meta or {}), "iteration": it,
                                         "source": "judge_choice"}))
        iterations.append(row)
        event = {"iteration": it, "action": row.get("action") or "unparsed",
                 "choice": row["choice"], "reason": row.get("reason") or ""}
        if row.get("layout_instruction"):
            event["layout_instruction"] = row["layout_instruction"]
        history.append(event)

        if row.get("action") == "accept":
            accepted = champions[-1]
            break

        next_candidates = []
        next_plan = dict(current.plan)
        # The rewritten instruction becomes the current plan immediately -- also on the last,
        # decision-only call, so prompt 07 sees the newest plan.
        if row.get("action") == "retry_with_feedback" and row.get("layout_instruction"):
            next_plan["layout_instruction"] = row["layout_instruction"]
        if row.get("action") == "retry_with_feedback" and row.get("retry"):
            rt = row["retry"]
            next_candidates = [Candidate(k, png, txt, meta={
                               **((rt.get("candidate_meta") or [{}] * len(rt["renders"]))[k]),
                               "iteration": it, "source": "retry_with_feedback"})
                               for k, (png, txt) in enumerate(zip(rt["renders"], rt["texts"]))
                               if png]
        if not next_candidates:
            current = dataclasses.replace(current, plan=next_plan)
            break
        current = dataclasses.replace(current, candidates=next_candidates, plan=next_plan)

    final_row = None
    if accepted is None:
        finalists = [dataclasses.replace(c, k=k) for k, c in enumerate(champions)]
        final_case = dataclasses.replace(current, candidates=finalists)
        final_row = run_case(
            final_case, final_template, backend, out_dir, iteration=len(iterations),
            max_iterations=max_iterations, tool_history=history,
            artifact_subdir="final_selection")
        final_row["input_candidates"] = [
            {"k": c.k, "png": c.png, "text": c.text, "meta": c.meta}
            for c in finalists]
        accepted = finalists[final_row["choice"]]

    summary = {
        "case": case.label, "max_iterations": max_iterations, "history": history,
        "iterations": iterations, "forced_final": final_row,
        "accepted_png": accepted.png, "accepted_text": accepted.text,
        "accepted_meta": accepted.meta,
    }
    root = os.path.join(out_dir, case.dirname, case.turn)
    with open(os.path.join(root, "iterative_decision.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary
