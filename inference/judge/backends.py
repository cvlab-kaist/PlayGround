"""The judge's chat endpoint: the OpenAI chat-completions API, called with stdlib `urllib`.

The judge is `gpt-5.6-luna` at reasoning effort `medium`, which is what every judged run used. The
key is read from `OPENAI_API_KEY`.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

MODEL = "gpt-5.6-luna"
REASONING_EFFORT = "medium"
TEMPERATURE = 1.0
# A judge answer is one JSON object. Everything else the budget buys is thinking, and a reasoning
# model that runs out mid-thought returns nothing at all, so this is the answer budget and
# REASONING_HEADROOM is added on top of it for the reasoning.
MAX_TOKENS = 2048
REASONING_HEADROOM = 4096
MAX_SIDE = 768          # long edge of every image sent; keeps a 5-candidate request near 1MB


def data_url(path: str, max_side: int = MAX_SIDE) -> str:
    from common.vision_image import data_url as _impl

    return _impl(path, max_side)


def build_parts(text: str, image_paths: list[str], max_side: int = MAX_SIDE) -> list[dict]:
    """Split the prompt on `<image>` so each picture becomes its own content part, in order.

    The images are interleaved with their labels rather than appended in a block: a model handed N
    unlabelled pictures routinely returns an index that does not match the one it just described.
    """
    parts, chunks = [], text.split("<image>")
    for i, chunk in enumerate(chunks):
        if chunk:
            parts.append({"type": "text", "text": chunk})
        if i < len(image_paths):
            parts.append({"type": "image_url",
                          "image_url": {"url": data_url(image_paths[i], max_side)}})
    return parts


class OpenAIBackend:
    """`complete(parts) -> (text, info)`; never raises."""

    name = "openai"

    def __init__(self, *, timeout: float = 300.0, retries: int = 2,
                 base_url: str = "https://api.openai.com/v1"):
        self.model = MODEL
        self.timeout = timeout
        self.retries = retries
        self.base = base_url.rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("no OpenAI API key: export OPENAI_API_KEY")

    def _payload(self, parts):
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": parts}],
            # the newer models reject `max_tokens`; this name is accepted by both generations
            "max_completion_tokens": MAX_TOKENS + REASONING_HEADROOM,
            # Sent optimistically. A model that accepts only the default rejects it, and
            # `_adapt` drops the field and retries.
            "temperature": TEMPERATURE,
            "reasoning_effort": REASONING_EFFORT,
        }

    @staticmethod
    def _adapt(payload, error_body):
        """Drop whichever optional field this model just refused, or None to give up."""
        low = error_body.lower()
        for field in ("reasoning_effort", "temperature", "top_p"):
            if field in payload and field in low and (
                    "unsupported" in low or "does not support" in low
                    or "only the default" in low):
                out = dict(payload)
                out.pop(field)
                return out
        return None

    def complete(self, parts: list[dict]) -> tuple[str, dict]:
        payload = self._payload(parts)
        last, dropped = None, []
        for attempt in range(self.retries + 1):
            t0 = time.time()
            body = json.dumps(payload).encode("utf-8")
            try:
                req = urllib.request.Request(
                    f"{self.base}/chat/completions", data=body,
                    headers={"Content-Type": "application/json",
                             "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                choice = obj["choices"][0]
                text = choice["message"].get("content") or ""
                usage = obj.get("usage") or {}
                info = {
                    "backend": self.name, "model": self.model,
                    "seconds": round(time.time() - t0, 2),
                    "usage": usage,
                    "finish_reason": choice.get("finish_reason"),
                }
                if dropped:
                    info["dropped_fields"] = dropped
                if not text.strip():
                    # A reasoning model splits max_completion_tokens between thinking and the
                    # answer; if the thinking uses it all, `content` comes back empty.
                    reasoned = (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens")
                    info["error"] = (
                        f"the model returned no text (finish_reason={choice.get('finish_reason')!r}"
                        + (f", {reasoned} reasoning tokens" if reasoned else "") + ")")
                return text, info
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace")
                last = f"HTTP {exc.code}: {raw[:400]}"
                adapted = self._adapt(payload, raw)
                if adapted is not None:
                    dropped += [k for k in payload if k not in adapted]
                    payload = adapted
                    continue        # retry immediately: the request was wrong, not the server
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        return "", {"backend": self.name, "model": self.model, "error": last,
                    "dropped_fields": dropped}
