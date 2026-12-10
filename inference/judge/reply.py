"""Reading the judge's reply.

Prompts 06 and 08 answer with

    {"choice": k, "reason": "...", "action": "accept"}
    {"choice": k, "reason": "...", "action": "retry_with_feedback",
     "retry_reason": "...", "layout_instruction": "<rewritten instruction>"}

and prompt 07 with `{"choice": k, "reason": "..."}`.
"""
from __future__ import annotations

import re

from common.parsing import _balanced_json


def parse_reply(raw: str, n_candidates: int) -> dict:
    """(choice, reason, action, retry_reason, layout_instruction, mode). Never raises."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    out = {"choice": None, "reason": "", "mode": "unparsed", "action": None,
           "retry_reason": "", "layout_instruction": ""}

    obj = _balanced_json(text)
    if isinstance(obj, dict):
        out["mode"] = "json"
        out["reason"] = str(obj.get("reason") or "")
        c = obj.get("choice")
        try:
            c = int(c)
            # the prompt numbers from 0; exactly n is the one value that can only be 1-based
            out["choice"] = c if 0 <= c < n_candidates else (n_candidates - 1 if c == n_candidates
                                                             else None)
        except (TypeError, ValueError):
            out["choice"] = None
        act = obj.get("action")
        if isinstance(act, str):
            out["action"] = act.strip()
        out["retry_reason"] = str(obj.get("retry_reason") or "")
        li = obj.get("layout_instruction")
        if isinstance(li, str) and li.strip():
            out["layout_instruction"] = li.strip()
    else:
        m = re.search(r'"choice"\s*:\s*(\d+)', text)
        if m:
            c = int(m.group(1))
            out["choice"] = c if 0 <= c < n_candidates else None
            out["mode"] = "regex"

    if out["choice"] is None:
        out["choice"] = 0
        out["mode"] = "fallback" if out["mode"] == "unparsed" else out["mode"] + "_no_choice"
    return out
