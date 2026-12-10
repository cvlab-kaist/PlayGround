"""VLM-based evaluation: GPT-5 scores each final render on six criteria (paper Sec. 5.1, App. D.2.1).

    export OPENAI_API_KEY=...
    python evaluation/vlm_eval.py --run runs/ours                    # every <run>/<index>_<id>/final.png
    python evaluation/vlm_eval.py --run runs/ours --summarize-only

Each render is scored once, independently, by `gpt-5-2025-08-07` (Responses API). The judge sees the
prompt in `prompts/vlm_eval.txt`, the render (its PNG bytes, detail high) and the design intention,
and returns for every criterion an integer from 1 to 5 and a one-sentence evidence through a strict
JSON schema. Reasoning effort minimal, at most 900 output tokens, up to 3 retries.

    (i)   layout_composition_rationality        (iv) color_harmony_and_contrast
    (ii)  typography_legibility_and_hierarchy   (v)  visual_style_coherence
    (iii) visible_element_presentation          (vi) design_intention_alignment

The summary reports each criterion's mean and sample standard deviation; typography is averaged only
over designs that contain text, the other five over every scored design. `overall` is the mean of
the six criterion means.

Writes <out>/results.jsonl (one row per design; re-running resumes) and <out>/summary.json, with
<out> = <run>/vlm_eval by default.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "inference"))

from common import paths  # noqa: E402

PROMPT_PATH = os.path.join(HERE, "prompts", "vlm_eval.txt")
PROMPT_SHA256 = "6363213e066257ca2c28c20b7e5d36042fdb7ab994866cad71e18eae19e3aadb"
MODEL = "gpt-5-2025-08-07"
REASONING_EFFORT = "minimal"
IMAGE_DETAIL = "high"
MAX_OUTPUT_TOKENS = 900
MAX_RETRIES = 3
TIMEOUT = 180.0
INTENTION_HEADER = "DESIGN INTENTION — USE ONLY FOR CRITERION 6\n"

SCORE_FIELDS = (
    "layout_composition_rationality",
    "typography_legibility_and_hierarchy",
    "visible_element_presentation",
    "color_harmony_and_contrast",
    "visual_style_coherence",
    "design_intention_alignment",
)
TEXT_ONLY_FIELD = "typography_legibility_and_hierarchy"

_ITEM = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "evidence": {"type": "string"},
    },
    "required": ["score", "evidence"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "json_schema",
    "name": "t2_context_aware_v7_evidence",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": {field: _ITEM for field in SCORE_FIELDS},
                "required": list(SCORE_FIELDS),
                "additionalProperties": False,
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    },
}


def load_prompt() -> str:
    prompt = open(PROMPT_PATH, encoding="utf-8").read()
    if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != PROMPT_SHA256:
        raise SystemExit(f"{PROMPT_PATH} differs from the prompt the paper used")
    return prompt


def find_renders(run_dir: str) -> dict[str, str]:
    """{design_id: final.png} of a run directory written by inference/run_pipeline.py."""
    out = {}
    for name in sorted(os.listdir(run_dir)):
        m = re.match(r"^\d+_(.+)$", name)
        png = os.path.join(run_dir, name, "final.png")
        if m and os.path.isfile(png):
            out[m.group(1)] = png
    return out


def build_request(prompt: str, image_path: str, intention: str) -> dict:
    image_url = "data:image/png;base64," + base64.b64encode(open(image_path, "rb").read()).decode("ascii")
    return {
        "model": MODEL,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": image_url, "detail": IMAGE_DETAIL},
                {"type": "input_text", "text": INTENTION_HEADER + intention},
            ],
        }],
        "reasoning": {"effort": REASONING_EFFORT},
        "text": {"format": SCHEMA},
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
    }


def parse_scores(raw_text: str) -> tuple[dict[str, int], dict[str, str]]:
    value = json.loads(raw_text)
    if not isinstance(value, dict) or set(value) != {"scores"}:
        raise ValueError("response must contain only `scores`")
    items = value["scores"]
    if not isinstance(items, dict) or set(items) != set(SCORE_FIELDS):
        raise ValueError("response has the wrong score fields")
    scores, evidence = {}, {}
    for field in SCORE_FIELDS:
        item = items[field]
        if not isinstance(item, dict) or set(item) != {"score", "evidence"}:
            raise ValueError(f"invalid item for {field}")
        s = item["score"]
        if isinstance(s, bool) or not isinstance(s, int) or not 1 <= s <= 5:
            raise ValueError(f"invalid score for {field}: {s!r}")
        if not isinstance(item["evidence"], str) or not item["evidence"].strip():
            raise ValueError(f"empty evidence for {field}")
        scores[field], evidence[field] = s, item["evidence"].strip()
    return scores, evidence


def score_one(client, prompt: str, design_id: str, image_path: str, intention: str) -> dict:
    request = build_request(prompt, image_path, intention)
    errors = []
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            response = client.responses.create(**request)
            if response.status != "completed":
                raise RuntimeError(f"status {response.status}: {response.incomplete_details}")
            if not response.output_text:
                raise ValueError("no output text")
            scores, evidence = parse_scores(response.output_text)
            return {"design_id": design_id, "status": "ok", "image": image_path, "scores": scores,
                    "evidence": evidence, "model": response.model, "response_id": response.id,
                    "attempts": attempt, "usage": response.usage.model_dump(mode="json")}
        except Exception as exc:  # noqa: BLE001 -- every failure is retried, then recorded
            errors.append(f"{type(exc).__name__}: {exc}"[:500])
            if attempt <= MAX_RETRIES:
                time.sleep(min(30.0, 2.0 ** (attempt - 1)) + random.random())
    return {"design_id": design_id, "status": "error", "image": image_path, "errors": errors}


def summarize(rows: list[dict], has_text: set[str]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    out = {"n_scored": len(ok), "n_failed": len(rows) - len(ok), "criteria": {}}
    for field in SCORE_FIELDS:
        vals = [r["scores"][field] for r in ok
                if field != TEXT_ONLY_FIELD or r["design_id"] in has_text]
        out["criteria"][field] = {
            "n": len(vals),
            "mean": statistics.fmean(vals) if vals else None,
            "std": statistics.stdev(vals) if len(vals) > 1 else None,
        }
    means = [c["mean"] for c in out["criteria"].values() if c["mean"] is not None]
    out["overall"] = statistics.fmean(means) if len(means) == len(SCORE_FIELDS) else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output directory of inference/run_pipeline.py")
    ap.add_argument("--out", help="default: <run>/vlm_eval")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N designs")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.run, "vlm_eval")
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, "results.jsonl")

    test = json.load(open(paths.TEST_JSON, encoding="utf-8"))
    has_text = {e["id"] for e in test if any(t != "" for t in e["render_text"])}
    intentions = {k: v.get("intention")
                  for k, v in json.load(open(paths.METADATA_JSON))["records"].items()}

    done = {}
    if os.path.exists(results_path):
        for line in open(results_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                done[row["design_id"]] = row

    if not a.summarize_only:
        prompt = load_prompt()
        renders = find_renders(a.run)
        todo = [(d, p) for d, p in renders.items() if done.get(d, {}).get("status") != "ok"]
        print(f"{len(renders)} renders, {len(renders) - len(todo)} already scored", flush=True)
        if a.limit:
            todo = todo[: a.limit]
        missing = [d for d, _ in todo if not intentions.get(d)]
        if missing:
            raise SystemExit(f"{len(missing)} designs have no intention, e.g. {missing[:3]}")

        from openai import OpenAI
        client = OpenAI(timeout=TIMEOUT, max_retries=0)
        with open(results_path, "a", encoding="utf-8") as fh, \
                ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(score_one, client, prompt, d, p, intentions[d]) for d, p in todo]
            for n, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                done[row["design_id"]] = row
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if n % 50 == 0 or n == len(futures):
                    print(f"  {n}/{len(futures)}", flush=True)

    summary = summarize(list(done.values()), has_text)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    for i, (field, c) in enumerate(summary["criteria"].items()):
        if c["mean"] is not None:
            print(f"({'i ii iii iv v vi'.split()[i]:>3}) {field:38s} {c['mean']:.3f} ± {c['std'] or 0:.3f}"
                  f"  (n={c['n']})")
    if summary["overall"] is not None:
        print(f"      {'overall':38s} {summary['overall']:.3f}")
    print(f"scored {summary['n_scored']}, failed {summary['n_failed']} -> {out_dir}")


if __name__ == "__main__":
    main()
