"""The Qwen3-VL planner as a small HTTP service.

The service is stateless -- the orchestrator owns the conversation and resends it every turn -- so
it can be restarted mid-run and every request stays replayable from the run log.

Two things matter, or the model silently answers from the wrong distribution:

  * the prompt is a RAW `<|im_start|>` string without a system message (`common.chat_prompt`).
  * the vision merger weights are NOT in the LoRA adapter -- they are in `non_lora_state_dict.bin`.
    They load with `strict=False`, which means a prefix mismatch loads NOTHING and leaves a randomly
    initialised merger that still produces fluent, entirely wrong plans. Hence the hard assert.

`--optimized` changes two things, neither of which changes what the model computes:

  * **the stock Qwen3-VL forward.** The training code installs a forward that, whenever a step has
    no pixels, runs the vision tower on a 1x32x32 dummy grid and adds `0 * mean` of it -- a DDP
    trick so every parameter gets a gradient. At inference that is every decode step. The result is
    multiplied by zero, so the stock forward gives the same logits (exactly in fp32; in bf16 a
    greedy plan can part from the original at a near-tie token).
  * **a per-design prefix cache** (`common.prefix_cache`). The client still sends the whole
    conversation; the server keeps the KV of the last prompt it saw for that `design_id` and
    prefills only the new turn.

    CUDA_VISIBLE_DEVICES=4 python inference/servers/planner_server.py --port 18010 [--optimized]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import paths  # noqa: E402
from common import vision_config  # noqa: E402

# KV kept across designs, in tokens (~141 MiB per 1k on Qwen3-VL-8B)
CACHE_TOKENS = 120_000

_STATE: dict = {}
_LOCK = threading.Lock()
# design_id -> PrefixKV, most recently used last. Bounded by total cached tokens, so a run with many
# designs in flight evicts the oldest instead of running the GPU out of memory.
_CACHE: "collections.OrderedDict[str, object]" = collections.OrderedDict()
_CACHE_CFG = {"enabled": False, "max_tokens": CACHE_TOKENS}


def load_planner(model_path: str, *, optimized: bool, device: str = "cuda"):
    cfg = vision_config.load(model_path)
    if cfg["visual_pooling"]:
        raise ValueError(f"{model_path} was trained with visual pooling, which is not supported")
    _STATE["vision"] = cfg
    print(f"[planner] vision: {vision_config.describe(cfg)}")
    # data_utils reads ALPHA_BG once, at import; this has to be set before that happens
    os.environ["ALPHA_BG"] = cfg["alpha_bg"]

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    if paths.TRAINING_SRC not in sys.path:
        sys.path.insert(0, paths.TRAINING_SRC)
    from model.load_model import load_qwen_vl_generation_model

    def load(name, **kw):
        if optimized:
            print("[planner] stock Qwen3-VL forward")
            return AutoModelForImageTextToText.from_pretrained(name, **kw)
        return load_qwen_vl_generation_model(name, **kw)

    hf_cfg = AutoConfig.from_pretrained(model_path)
    if not os.path.exists(os.path.join(model_path, "adapter_config.json")):
        # a merged full model: the LoRA delta and the trained merger are already in its weights
        print(f"[planner] merged model = {model_path}")
        processor = AutoProcessor.from_pretrained(model_path)
        model = load(model_path, config=hf_cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True,
                     device_map={"": device}, attn_implementation="sdpa").eval()
        return processor, model

    with open(os.path.join(model_path, "adapter_config.json")) as fh:
        base = json.load(fh)["base_model_name_or_path"]
    print(f"[planner] base   = {base}\n[planner] adapter= {model_path}")

    processor = AutoProcessor.from_pretrained(base)
    model = load(base, config=hf_cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True,
                 device_map={"": device}, attn_implementation="sdpa")

    sd = torch.load(os.path.join(model_path, "non_lora_state_dict.bin"), map_location="cpu",
                    weights_only=True)
    sd = {(k[len("base_model."):] if k.startswith("base_model.") else k): v for k, v in sd.items()}
    if any(k.startswith("model.model.") for k in sd):
        sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    _missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"non_lora_state_dict keys did not match the model: {unexpected[:5]}"
    print(f"[planner] vision merger: loaded {len(sd)} tensors, 0 unexpected")

    model = PeftModel.from_pretrained(model, model_path)
    model = model.merge_and_unload().eval()
    print("[planner] LoRA merged, ready")
    return processor, model


_PIXELS: "collections.OrderedDict[tuple, object]" = collections.OrderedDict()


def _image(get_image_info, path, lo, hi):
    """Resized image, once per file: every later turn of a design resends the same element art."""
    try:
        st = os.stat(path)
        key = (path, lo, hi, st.st_size, st.st_mtime_ns)
    except OSError:
        return get_image_info(path, lo, hi, None, None, image_patch_size=16)
    if key in _PIXELS:
        _PIXELS.move_to_end(key)
        return _PIXELS[key]
    img = get_image_info(path, lo, hi, None, None, image_patch_size=16)
    _PIXELS[key] = img
    while len(_PIXELS) > 4096:
        _PIXELS.popitem(last=False)
    return img


def _cached_entry(design_id: str, image_token_id: int):
    from common import prefix_cache
    entry = _CACHE.pop(design_id, None) or prefix_cache.PrefixKV(image_token_id)
    _CACHE[design_id] = entry
    while len(_CACHE) > 1 and sum(e.length for e in _CACHE.values()) > _CACHE_CFG["max_tokens"]:
        _, old = _CACHE.popitem(last=False)
        old.reset()
    return entry


def generate(processor, model, turns, *, max_new_tokens=768, temperature=0.0, top_p=1.0,
             design_id: str = ""):
    import torch
    from dataset.data_utils import get_image_info

    from common.chat_prompt import build_prompt

    prompt, image_paths = build_prompt(turns)
    v = _STATE["vision"]
    lo = v["image_min_pixels"]
    # per-image ceiling: the canvas, the references and the element assets were trained at
    # different resolutions
    pixel_inputs = [_image(get_image_info, p, lo, vision_config.cap_for(p, v)) for p in image_paths]
    inputs = processor(
        text=[prompt], images=pixel_inputs or None, padding=False,
        do_resize=False,  # get_image_info already resized; resizing twice changes the grid
        return_tensors="pt",
    ).to(model.device)
    n_in = inputs["input_ids"].shape[1]
    kw = dict(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=top_p if temperature > 0 else None,
        pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
    )
    cached = None
    with torch.inference_mode():
        out = None
        if _CACHE_CFG["enabled"] and design_id:
            from common import prefix_cache
            entry = _cached_entry(design_id,
                                  processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
            try:
                pos = prefix_cache.mrope_positions(model, inputs)
                sigs = [prefix_cache.image_signature(p) for p in image_paths]
                cached = entry.extend(model, inputs, pos, sigs)["cached"]
                out = entry.generate(model, inputs, pos, 1, **kw)
            except Exception as exc:
                print(f"[planner] prefix cache off for this call ({type(exc).__name__}: {exc})")
                entry.reset()
                cached, out = None, None
        if out is None:
            out = model.generate(**inputs, use_cache=True, **kw)
    text = processor.tokenizer.decode(
        out[0, n_in:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()
    return text, n_in, int(out.shape[1] - n_in), cached


# Defined at module level on purpose: with `from __future__ import annotations` every annotation is
# a string, and FastAPI resolves `req: PlanRequest` against the MODULE globals. A model defined
# inside make_app() is invisible there, and FastAPI silently degrades it to a query parameter.
try:
    from pydantic import BaseModel

    class PlanRequest(BaseModel):
        design_id: str = ""
        turns: list
        max_new_tokens: int = 768
        temperature: float = 0.0
        top_p: float = 1.0
except ImportError:  # only needed when the server actually runs
    PlanRequest = None


def make_app(processor, model, model_path):
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "model": model_path, "device": str(model.device),
                "prefix_cache": dict(_CACHE_CFG, designs=len(_CACHE),
                                     tokens=sum(e.length for e in _CACHE.values()))}

    @app.post("/plan")
    def plan(req: PlanRequest):
        t0 = time.time()
        turns = [t if isinstance(t, dict) else t.model_dump() for t in req.turns]
        with _LOCK:
            try:
                t_lock = time.time()
                text, n_in, n_out, cached = generate(
                    processor, model, turns,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature, top_p=req.top_p,
                    design_id=req.design_id,
                )
            except Exception as exc:  # surface it to the caller instead of dying
                return {"error": f"{type(exc).__name__}: {exc}", "text": ""}
        t_end = time.time()
        print(f"[plan] {req.design_id[:8]} in={n_in} cached={cached} out={n_out} "
              f"queued={t_lock - t0:.1f}s gpu={t_end - t_lock:.1f}s", flush=True)
        return {
            "text": text, "prompt_tokens": n_in, "generated_tokens": n_out,
            "cached_tokens": cached,
            # time spent queued behind other designs' requests vs. on the GPU
            "queued_s": round(t_lock - t0, 2), "elapsed_s": round(t_end - t0, 2),
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=paths.PLANNER_MODEL)
    ap.add_argument("--port", type=int, default=18010)
    ap.add_argument("--optimized", action="store_true",
                    help="stock forward + per-design prefix KV cache (see module docstring)")
    a = ap.parse_args()
    _CACHE_CFG["enabled"] = a.optimized
    print(f"[planner] prefix cache: {_CACHE_CFG}")

    import uvicorn

    processor, model = load_planner(a.model, optimized=a.optimized)
    uvicorn.run(make_app(processor, model, a.model), host="127.0.0.1", port=a.port, workers=1)


if __name__ == "__main__":
    main()
