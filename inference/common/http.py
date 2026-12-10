"""Tiny stdlib HTTP helpers.

Standard-library `urllib`, so the orchestrator needs no HTTP client package.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def post_json(url: str, payload: dict, *, timeout: float = 600.0, retries: int = 2,
              backoff: float = 2.0) -> dict:
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - any transport error is retryable here
            last = exc
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"POST {url} failed after {retries + 1} attempts: {last}")


def get_json(url: str, *, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for(url: str, *, timeout: float = 1800.0, interval: float = 3.0, label: str = "") -> bool:
    """Poll until the endpoint answers. Model load can take minutes, so the default is generous."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            get_json(url, timeout=5.0)
            return True
        except Exception:
            time.sleep(interval)
    print(f"[http] {label or url} not ready after {timeout:.0f}s")
    return False
