"""Client for the planner server (`servers/planner_server.py`)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.http import post_json, wait_for  # noqa: E402


class PlannerClient:
    def __init__(self, url: str = "http://127.0.0.1:18010", timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def ready(self, timeout: float = 1800.0) -> bool:
        return wait_for(f"{self.url}/health", timeout=timeout, label="planner")

    def plan(self, design_id: str, turns: list[dict], *, temperature: float = 0.0,
             max_new_tokens: int = 768) -> str:
        payload = {
            "design_id": design_id,
            "turns": [
                {
                    "user_text": t["user_text"],
                    "images": list(t.get("images") or []),
                    "assistant_text": t.get("assistant_text"),
                }
                for t in turns
            ],
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
        }
        out = post_json(f"{self.url}/plan", payload, timeout=self.timeout)
        if out.get("error"):
            raise RuntimeError(f"planner: {out['error']}")
        return out.get("text", "")
