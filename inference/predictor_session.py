"""The Qwen3-VL predictor, held in-process.

One session per design; it owns the growing conversation, because the k-th `<image>` across the
whole conversation binds to the k-th image and a turn's images can only be committed once its
answer is accepted.

Two things decide what the model is fed:

  * **the prompt string.** `<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n` per turn,
    without a system message (`common.chat_prompt`).
  * **image preprocessing**, which must match the training run. `get_image_info` from the training
    code resizes every image within the checkpoint's `vision_config.json` bounds (element / canvas /
    reference ceilings differ), and the processor is called with `do_resize=False` because resizing
    twice changes the patch grid.

Coordinates come out as raw pixels.

With `prefix_cache=True` (the optimized pipeline) the session keeps the conversation's KV cache
(`common.prefix_cache`): a draw no longer re-encodes every image and re-prefills every earlier turn,
and the draws of a round decode together from one shared prefix. A `gpu_lock` shared by the
sessions of one process lets several designs be in flight while only one of them uses the GPU.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import paths  # noqa: E402
from common import prefix_cache as kvcache  # noqa: E402
from common import prompt_render as pr  # noqa: E402
from common import vision_config  # noqa: E402

PATCH_SIZE = 16


class _GroupPlaced:
    """Stopping criterion: end a draw once it has placed every element of the group.

    A draw that has placed the whole group sometimes keeps going, emitting elements of other groups
    or repeating ones it already placed, until it runs into `max_new_tokens`. Everything after the
    completing object is thrown away anyway (`sanitize_prediction` keeps the first placement of each
    target and drops non-targets), so stopping there changes no candidate, only the time.

    The check reruns `is_usable_prediction` on the decoded draw, and only on a step whose token
    closes an object, so it costs one placement parse per element rather than one per token.
    """

    def __init__(self, tokenizer, n_in: int, target_ids):
        from common import parsing
        self._usable = parsing.is_usable_prediction
        self.tok = tokenizer
        self.n_in = n_in
        self.target = list(target_ids)
        self.hit: set[int] = set()       # rows of the batch this criterion ended

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if not self.target:
            return done
        for b, row in enumerate(input_ids):
            if "}" not in self.tok.decode(row[-1:]):
                continue
            text = self.tok.decode(row[self.n_in:], skip_special_tokens=True)
            if self._usable(text, self.target):
                done[b] = True
                self.hit.add(b)
        return done


def _add_paths():
    if paths.TRAINING_SRC not in sys.path:
        sys.path.insert(0, paths.TRAINING_SRC)


def load_predictor(model_path: str, *, device: str = "cuda"):
    """(processor, model): the base model, the trained vision merger, and the merged LoRA."""
    cfg = vision_config.load(model_path)
    if cfg["visual_pooling"]:
        raise ValueError(f"{model_path} was trained with visual pooling, which is not supported")
    # before `dataset.data_utils` is imported: it reads ALPHA_BG once, at module level
    os.environ["ALPHA_BG"] = cfg["alpha_bg"]
    print(f"[predictor] alpha background: {cfg['alpha_bg']}")
    _add_paths()

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with open(os.path.join(model_path, "adapter_config.json")) as fh:
        base = json.load(fh)["base_model_name_or_path"]

    processor = AutoProcessor.from_pretrained(base)
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)

    # The merger is not in the LoRA adapter. strict=False silently accepts a wrong prefix and
    # leaves the merger randomly initialised, which produces confident nonsense, hence the assert.
    sd = torch.load(os.path.join(model_path, "non_lora_state_dict.bin"), map_location="cpu",
                    weights_only=True)
    sd = {k.replace("base_model.model.", "").replace("base_model.", ""): v for k, v in sd.items()}
    _missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected merger keys: {list(unexpected)[:4]}"
    print(f"[predictor] merger keys loaded: {len(sd)}")

    model = PeftModel.from_pretrained(model, model_path)
    model = model.merge_and_unload().to(device).eval()
    # carried on the model so a session built from it inherits the same preprocessing
    model._vision_config = cfg
    print(f"[predictor] {model_path}\n[predictor] base={base}\n"
          f"[predictor] vision: {vision_config.describe(cfg)}")
    return processor, model


class QwenPredictorSession:
    def __init__(self, model, processor, record, *, first_prompt: str = pr.PREDICTOR_FIRST,
                 prefix_cache: bool = False, gpu_lock=None, oom_fallback: bool = False):
        self.first_prompt = first_prompt   # PREDICTOR_FIRST_NOREF for --no-references
        # decode a batch that runs out of GPU memory again one draw at a time (see _sample_locked)
        self.oom_fallback = oom_fallback
        self.model = model
        self.proc = processor
        self.record = record
        self.vision = dict(model._vision_config)
        self.turns: list[list] = []          # [[user_text, assistant_text, images], ...] committed
        self.images: list[str] = []          # flattened, aligned with the committed <image> slots
        self._pending: tuple | None = None
        self._canvas: str | None = None
        self._image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.prefix_cache = bool(prefix_cache)
        self._kv = kvcache.PrefixKV(self._image_token_id)
        self._gpu_lock = gpu_lock or contextlib.nullcontext()
        self._pixels: dict = {}              # (path, min, max) -> resized image, per design

    def close(self) -> None:
        """Release the cached KV now rather than whenever the session is collected."""
        self._kv.reset()
        self._pixels.clear()

    def _image(self, get_image_info, path: str, lo: int, hi: int):
        """`get_image_info` once per image per design; every later turn sends the same file."""
        key = (path, lo, hi)
        if key not in self._pixels:
            self._pixels[key] = get_image_info(path, lo, hi, None, None, PATCH_SIZE)
        return self._pixels[key]

    # ------------------------------------------------------------------ prompt
    def _build_turn(self, turn_plan: dict, target_ids):
        if not self.turns:
            return pr.predictor_first_turn(self.record, turn_plan, target_ids,
                                           prompt_name=self.first_prompt)
        if self._canvas is None:
            raise RuntimeError("continuation turn requires an accepted canvas")
        return pr.predictor_continue_turn(self.record, turn_plan, target_ids, self._canvas)

    def _prompt(self, user_text: str, turn_images):
        """Whole conversation as one string. Images are passed so build_prompt can check that the
        placeholder count still matches -- the one guard against a silent image/slot misalignment."""
        _add_paths()
        from common.chat_prompt import build_prompt

        turns = [{"user_text": u, "images": im, "assistant_text": a} for u, a, im in self.turns]
        turns.append({"user_text": user_text, "images": list(turn_images)})
        prompt, images = build_prompt(turns)
        assert images == self.images + list(turn_images)
        return prompt

    # ------------------------------------------------------------------ sampling
    @torch.inference_mode()
    def sample(self, turn_plan: dict, target_ids, *, n: int, temperature: float, top_p: float,
               max_new_tokens: int, accept, max_rounds: int, batch: int | None,
               temp_step: float, temp_max: float, stop_on_truncation: bool = False,
               stop_when_placed: bool = False):
        """N candidates, resampling the ones that come back unusable.

        `accept(text) -> bool` decides what counts as usable (a draw that places every element of
        the group); rejected drafts are re-drawn, up to `max_rounds` batches. Retries step the
        temperature up by `temp_step` (capped at `temp_max`), because a failure is a property of
        the TURN more than of the draw: over 6,775 five-candidate turns, 2.8% had all five fail,
        ~230,000x what independent failures would give, so re-drawing at the same temperature
        mostly reproduces it.

        `batch` caps how many draws share one `generate` call, trading time for peak memory. The
        draws are i.i.d. either way, so this costs no fidelity. `None` puts them all in one call.

        Falls back to returning the rejects if the budget runs out, because a turn that stalls
        loses the whole design; the count of what was rejected is returned so the run records it.

        `stop_on_truncation` ends the resampling early when every draw of a round ran into
        `max_new_tokens`: raising the temperature cannot help a group whose placements do not fit
        the budget at all. `stop_when_placed` ends each draw as soon as it has placed the whole
        group (`_GroupPlaced`).
        """
        inputs, sigs, user_text, turn_images = self.prepare(turn_plan, target_ids)
        with self._gpu_lock:
            return self._sample_locked(inputs, sigs, user_text, turn_images, target_ids, n=n,
                                       temperature=temperature, top_p=top_p,
                                       max_new_tokens=max_new_tokens, accept=accept,
                                       max_rounds=max_rounds, batch=batch, temp_step=temp_step,
                                       temp_max=temp_max, stop_on_truncation=stop_on_truncation,
                                       stop_when_placed=stop_when_placed)

    def prepare(self, turn_plan: dict, target_ids):
        """CPU half of `sample`: (processor inputs, image signatures, user text, turn images)."""
        _add_paths()
        from dataset.data_utils import get_image_info

        user_text, turn_images = self._build_turn(turn_plan, target_ids)
        paths_ = self.images + list(turn_images)
        prompt = self._prompt(user_text, turn_images)

        lo = self.vision["image_min_pixels"]
        # per-image ceiling: canvas, references and element assets trained at different sizes
        pixel_inputs = [self._image(get_image_info, p, lo, vision_config.cap_for(p, self.vision))
                        for p in paths_]
        inputs = self.proc(text=[prompt], images=pixel_inputs or None, padding=False,
                           do_resize=False, return_tensors="pt")
        sigs = [kvcache.image_signature(p) for p in paths_] if self.prefix_cache else []
        return inputs, sigs, user_text, list(turn_images)

    def _sample_locked(self, inputs, sigs, user_text, turn_images, target_ids, *, n, temperature,
                       top_p, max_new_tokens, accept, max_rounds, batch, temp_step, temp_max,
                       stop_on_truncation, stop_when_placed):
        """The GPU half of `sample`: everything before it is CPU work another design can overlap."""
        inputs = inputs.to(self.model.device)
        use_cache = self.prefix_cache
        cache_stats = {"cached": 0, "prefilled": None}
        if use_cache:
            try:
                pos = kvcache.mrope_positions(self.model, inputs)
                cache_stats = self._kv.extend(self.model, inputs, pos, sigs)
            except Exception as exc:
                # never worth losing the turn over: drop the cache and prefill the old way
                print(f"[predictor] prefix cache off for this call ({type(exc).__name__}: {exc})")
                self._kv.reset()
                use_cache = False

        n_in = inputs["input_ids"].shape[1]
        eos = self.model.generation_config.eos_token_id
        eos = {e for e in (eos if isinstance(eos, (list, tuple)) else [eos]) if e is not None}
        eos.add(self.proc.tokenizer.eos_token_id)

        def draw_once(k, temp):
            """[(text, truncated)]; truncated = used all max_new_tokens without an end token."""
            nonlocal placed
            crit = _GroupPlaced(self.proc.tokenizer, n_in, target_ids) if stop_when_placed else None
            kw = dict(
                do_sample=temp > 0,
                temperature=temp if temp > 0 else None,
                top_p=top_p if temp > 0 else None,
                pad_token_id=self.proc.tokenizer.pad_token_id or self.proc.tokenizer.eos_token_id,
                max_new_tokens=max_new_tokens,
                stopping_criteria=[crit] if crit else None,
            )
            if use_cache:
                gen = self._kv.generate(self.model, inputs, pos, k, **kw)
            else:
                gen = self.model.generate(**inputs, num_return_sequences=k, use_cache=True, **kw)
            placed += len(crit.hit) if crit else 0
            out = []
            for b, g in enumerate(gen):
                new = g[n_in:].tolist()
                cut = (len(new) >= max_new_tokens and not eos.intersection(new)
                       and not (crit and b in crit.hit))
                out.append((self.proc.tokenizer.decode(new, skip_special_tokens=True).strip(), cut))
            return out

        oom_split = 0                    # generate calls redone one draw at a time after an OOM

        def draw(k, temp):
            """draw_once; with `oom_fallback`, k draws that run out of memory decoding together
            are drawn again one at a time, which keeps the turn instead of failing the design."""
            nonlocal oom_split
            if k == 1 or not self.oom_fallback:
                return draw_once(k, temp)
            try:
                return draw_once(k, temp)
            except torch.cuda.OutOfMemoryError:
                pass                     # outside the handler the failed batch's tensors are free
            torch.cuda.empty_cache()
            oom_split += 1
            print(f"[predictor] out of GPU memory decoding {k} draws together; "
                  f"drawing them one at a time")
            return [x for _ in range(k) for x in draw_once(1, temp)]

        kept, rejected = [], []
        rounds = 0                       # temperature rounds entered, not loop iterations
        draws = 0                        # generate() calls, which is what `batch` splits up
        truncated = 0                    # draws that ran out of max_new_tokens
        placed = 0                       # draws ended by _GroupPlaced
        stopped = False
        for rnd in range(max_rounds):
            need = n - len(kept)
            if need <= 0:
                break
            temp = temperature if rnd == 0 else min(temperature + temp_step * rnd, temp_max)
            rounds += 1
            # the round still produces `need` draws; `batch` only decides how many of them go
            # into one generate call, so acceptance and the retry ladder are unaffected
            todo = need
            round_cut = []
            while todo > 0:
                k = min(todo, batch) if batch else todo
                for text, cut in draw(k, temp):
                    round_cut.append(cut)
                    truncated += cut
                    if accept(text):
                        kept.append(text)
                    else:
                        rejected.append(text)
                todo -= k
                draws += 1
            if rnd and len(kept) < n:
                print(f"[predictor] resample round {rounds} (temp {temp:.2f}): "
                      f"{len(kept)}/{n} usable")
            if stop_on_truncation and len(kept) < n and all(round_cut):
                stopped = True
                print(f"[predictor] all {len(round_cut)} draws of round {rounds} hit "
                      f"max_new_tokens={max_new_tokens}; not resampling")
                break

        stats = {"rejected": len(rejected), "rounds": rounds, "draws": draws,
                 "short": max(0, n - len(kept)), "truncated": truncated,
                 "max_new_tokens": max_new_tokens, "stopped_on_truncation": stopped,
                 "stopped_when_placed": placed, "oom_split": oom_split,
                 # prompt tokens this call took from the cache / prefilled (None: cache not used)
                 "prompt_tokens": n_in, "prefix_cached": cache_stats["cached"],
                 "prefilled": cache_stats["prefilled"]}
        if len(kept) < n:
            # a stalled turn costs the whole design, so fill from the rejects rather than fail;
            # `short` records that these were not clean
            print(f"[predictor] only {len(kept)}/{n} usable after {rounds} rounds, "
                  f"filling {n - len(kept)} from rejects")
            kept += rejected[: n - len(kept)]

        self._pending = (user_text, list(turn_images))
        return kept[:n], user_text, list(turn_images), stats

    def replay(self, turn_plan: dict, target_ids, assistant_text: str, canvas_path: str) -> None:
        """Commit a turn that already happened, without generating it (see --branch-spec)."""
        user_text, turn_images = self._build_turn(turn_plan, target_ids)
        self._pending = (user_text, turn_images)
        self.accept(assistant_text, canvas_path)

    def accept(self, assistant_text: str, canvas_path: str) -> None:
        if self._pending is None:
            raise RuntimeError("accept() without a preceding sample()")
        user_text, turn_images = self._pending
        self.turns.append([user_text, assistant_text, list(turn_images)])
        self.images.extend(turn_images)
        self._canvas = canvas_path
        self._pending = None
