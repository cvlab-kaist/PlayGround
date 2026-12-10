"""Retrieval-agent inference: predict each design's functional groups and their coarse regions.

The retrieval agent (Qwen3-VL-8B + LoRA) reads the canvas size and the supplied elements and answers
with `{"groups": [{group_id, role, grouping_reason, group_canvas_region}, ...]}`. Those regions are
the query `retrieval_bundle/run.py` ranks the training pool with to pick each design's Top-5
references.

    # one process per GPU; each takes every world-size-th design
    for r in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$r python retriever/infer_retrieval_agent.py --out-dir runs/retrieval \
          --rank $r --world-size 4 &
    done; wait
    python retriever/infer_retrieval_agent.py --out-dir runs/retrieval --world-size 4 --combine

`--combine` writes `<out-dir>/predictions.json` (the bundle's input) and one source-context file
per design under `<out-dir>/contexts/` (canvas + elements, which the bundle reads for word counts
and text de-duplication).

Decoding is greedy with a 1024-token budget. A few designs never finish -- the decoder loops,
repeating a group until the budget runs out -- so a truncated answer is salvaged: every complete
group before the cut is kept, repeats of a (region, role) already kept and regions that walked off
the canvas are dropped, and the result goes to `prediction_salvaged`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "inference"))

from common import paths  # noqa: E402

PROMPT = os.path.join(HERE, "prompts", "retrieval_agent.txt")
IMAGE_SLOT = "<image>"
MAX_NEW_TOKENS = 1024
_CANVAS = re.compile(r"canvas width (\d+)px, canvas height (\d+)px")


# --------------------------------------------------------------------------- designs and prompts

def load_designs(path: str) -> list[dict]:
    """[{id, canvas: {width, height}, elements: [{index, kind, text|image}]}] from a curated json."""
    out = []
    for entry in json.load(open(path, encoding="utf-8")):
        m = _CANVAS.search(entry["conversations"][0]["value"])
        if not m:
            raise ValueError(f"canvas size not found for {entry['id']}")
        elements = []
        for i, (img, txt) in enumerate(zip(entry["render_image"], entry["render_text"])):
            elements.append({"index": i, "kind": "image", "image": img} if txt == ""
                            else {"index": i, "kind": "text", "text": txt})
        out.append({"id": entry["id"].split("__")[0],
                    "canvas": {"width": int(m.group(1)), "height": int(m.group(2))},
                    "elements": elements})
    return out


def build_prompt(design: dict, template: str) -> tuple[str, list[str]]:
    """(prompt text with `<image>` slots, element image paths in slot order).

    The retrieval agent learned the older element-line format -- `element 0: kind=image,
    asset=<image>` / `element 2: kind=text, text="..."` with the text json-dumped -- and was trained
    with an empty title and intention, which is also what it gets here.
    """
    lines, images = [], []
    for e in design["elements"]:
        if e["kind"] == "image":
            lines.append(f"element {e['index']}: kind=image, asset={IMAGE_SLOT}")
            images.append(e["image"])
        else:
            lines.append(f"element {e['index']}: kind=text, "
                         f"text={json.dumps(e['text'], ensure_ascii=False)}")
    values = {"title": "", "intention": "",
              "canvas_width": str(design["canvas"]["width"]),
              "canvas_height": str(design["canvas"]["height"]),
              "element_lines": "\n".join(lines)}
    text = template
    for name in sorted(values, key=len, reverse=True):   # longest first: $canvas_width first
        text = text.replace(f"${name}", values[name])
    return text, images


# --------------------------------------------------------------------------- salvage

def _groups_from(text: str) -> list[dict]:
    """Every balanced group object in `text`, in order; the cut-off tail does not match."""
    out = []
    for m in re.finditer(r"\{", text):
        depth, i = 0, m.start()
        for j in range(m.start(), len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        o = json.loads(text[i:j + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(o, dict) and "group_id" in o and "group_canvas_region" in o:
                        out.append(o)
                    break
    return [g for g in out if isinstance(g.get("group_canvas_region"), dict)]


def salvage(text: str, width: int, height: int, slack: float = 1.0) -> list[dict]:
    seen, kept = set(), []
    for g in _groups_from(text):
        r = g["group_canvas_region"]
        try:
            left, top = float(r["left"]), float(r["top"])
            w, h = float(r["width"]), float(r["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if left < -slack or top < -slack or left + w > width + slack or top + h > height + slack:
            continue
        key = (tuple(round(float(r.get(k, -1)), 2) for k in ("left", "top", "width", "height")),
               g.get("role"))
        if key in seen:
            continue
        seen.add(key)
        kept.append(g)
    for i, g in enumerate(kept):          # group_id stays 0..N-1
        g["group_id"] = i
    return kept


# --------------------------------------------------------------------------- model

def load_model(model_path: str):
    """Base + trained vision merger + LoRA, merged the way the released runs were.

    The runs used a merged checkpoint written in fp16 on the CPU and loaded in bf16. The same steps
    are taken here: merge in fp16, then load the merged weights into a model built in bf16. Casting
    the merged model with `.to(bfloat16)` instead would also cast its float32 buffers (the rotary
    frequencies), and greedy decoding then parts from the released runs.
    """
    from common import vision_config

    cfg = vision_config.load(model_path)
    os.environ["ALPHA_BG"] = cfg["alpha_bg"]        # read once, when data_utils is imported
    if paths.TRAINING_SRC not in sys.path:
        sys.path.insert(0, paths.TRAINING_SRC)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with open(os.path.join(model_path, "adapter_config.json")) as fh:
        base = json.load(fh)["base_model_name_or_path"]
    processor = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16,
                                                        low_cpu_mem_usage=True)
    sd = torch.load(os.path.join(model_path, "non_lora_state_dict.bin"), map_location="cpu",
                    weights_only=True)
    sd = {(k[len("base_model."):] if k.startswith("base_model.") else k): v for k, v in sd.items()}
    if any(k.startswith("model.model.") for k in sd):
        sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    _missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"merger keys did not match the model: {unexpected[:5]}"
    merged = PeftModel.from_pretrained(model, model_path).merge_and_unload().state_dict()
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="flash_attention_2")
    model.load_state_dict(merged)
    del merged
    model = model.to("cuda").eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return processor, model, cfg


# --------------------------------------------------------------------------- run

def run(args) -> None:
    import torch
    designs = load_designs(args.designs_json)
    template = open(PROMPT, encoding="utf-8").read()
    os.makedirs(os.path.join(args.out_dir, "shards"), exist_ok=True)
    shard = os.path.join(args.out_dir, "shards", f"part-{args.rank:05d}.jsonl")
    done = set()
    if os.path.exists(shard):
        done = {json.loads(line)["index"] for line in open(shard) if line.strip()}
    todo = [i for i in range(len(designs)) if i % args.world_size == args.rank and i not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"rank {args.rank}: {len(designs)} designs, {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    processor, model, cfg = load_model(args.model)
    from common.chat_prompt import build_prompt as chat_prompt
    from dataset.data_utils import get_image_info

    with open(shard, "a", encoding="utf-8") as out:
        for n, i in enumerate(todo, 1):
            d = designs[i]
            t0 = time.time()
            text, images = build_prompt(d, template)
            prompt, images = chat_prompt([{"user_text": text, "images": images}])
            pixel = [get_image_info(os.path.join(args.image_folder, p), cfg["image_min_pixels"],
                                    cfg["image_max_pixels"], None, None, 16) for p in images]
            inputs = processor(text=[prompt], images=pixel or None, padding=True, do_resize=False,
                               return_tensors="pt").to("cuda")
            n_in = inputs["input_ids"].shape[1]
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     use_cache=True, eos_token_id=processor.tokenizer.eos_token_id,
                                     pad_token_id=processor.tokenizer.pad_token_id)
            new = gen[0, n_in:]
            row = {"index": i, "id": d["id"], "status": "ok",
                   "prediction": processor.tokenizer.decode(
                       new, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(),
                   "truncated": int(new.numel()) >= MAX_NEW_TOKENS,
                   "prompt_tokens": int(n_in), "generated_tokens": int(new.numel()),
                   "seconds": round(time.time() - t0, 2)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"rank {args.rank} {n}/{len(todo)} {d['id']} {row['seconds']}s"
                  f"{' TRUNCATED' if row['truncated'] else ''}", flush=True)


def combine(args) -> None:
    designs = load_designs(args.designs_json)
    rows = {}
    for r in range(args.world_size):
        p = os.path.join(args.out_dir, "shards", f"part-{r:05d}.jsonl")
        for line in open(p, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                rows[row["index"]] = row
    missing = [i for i in range(len(designs)) if i not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} designs have no prediction yet, e.g. index {missing[:5]}")
    ctx_dir = os.path.join(args.out_dir, "contexts")
    os.makedirs(ctx_dir, exist_ok=True)
    out = []
    for i, d in enumerate(designs):
        ctx = os.path.join(ctx_dir, f"{d['id']}.json")
        with open(ctx, "w", encoding="utf-8") as fh:
            json.dump({"canvas": d["canvas"], "elements": d["elements"]}, fh, ensure_ascii=False)
        row = rows[i]
        rec = {"index": i, "id": d["id"], "status": "ok", "source_context_path": os.path.abspath(ctx),
               "truncated": row["truncated"], "prediction": row["prediction"]}
        if row["truncated"]:
            rec["prediction_salvaged"] = json.dumps(
                {"groups": salvage(row["prediction"], d["canvas"]["width"], d["canvas"]["height"])},
                ensure_ascii=False)
        out.append(rec)
    path = os.path.join(args.out_dir, "predictions.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"{len(out)} predictions ({sum(r['truncated'] for r in out)} truncated, salvaged) -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-json", default=paths.TEST_JSON,
                    help="curated designs (default: the test split)")
    ap.add_argument("--image-folder", default=paths.ELEMENT_ROOT)
    ap.add_argument("--model", default=os.path.join(paths.MODELS_ROOT, "retrieval_agent"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="at most this many designs (testing)")
    ap.add_argument("--combine", action="store_true",
                    help="merge the shards into predictions.json for retrieval_bundle/run.py")
    args = ap.parse_args()
    combine(args) if args.combine else run(args)


if __name__ == "__main__":
    main()
