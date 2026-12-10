"""Keep the KV cache of a growing conversation instead of re-prefilling it on every call.

Both agents are called with the WHOLE conversation every time: the predictor once per draw (five
draws a round, a round per judge retry, a turn per group) and the planner once per turn and retry.
Measured on the crello 600 run, a design prefilled 283k predictor tokens (38 draws x 7.4k) to
generate 5.9k, and 41k planner tokens to generate 1.2k -- almost all of it the same prefix again.
This module holds the prefix's KV and prefills only what changed.

What is reused is decided on token ids, not on strings: the longest common prefix with the last
prompt, cut back to the start of any image whose pixels are not known to be the same (same path,
size and mtime) or whose placeholder run the cut would split. Everything after the cut is
prefilled with the exact positions `generate` would have given it, so the model sees the same
sequence it saw before; only the floating-point summation order of the prefill differs.

Positions are the subtle part. Qwen3-VL uses 3-D rotary positions for image tokens, and its
`generate` assumes that whatever follows a cached prefix is plain text (`text_positions +
rope_deltas`). A suffix that contains the new canvas image would get wrong positions that way, so
the full (4, B, S) position ids are built here once -- exactly as `_prepare_position_ids_for_
generation` builds them for a fresh prompt -- and passed explicitly to both the prefill and
`generate`, which then only slices and advances them.
"""
from __future__ import annotations

import copy
import os

import torch


class PrefixMismatch(RuntimeError):
    """The prompt does not have the structure this cache relies on; prefill from scratch."""


def image_signature(path: str) -> tuple:
    st = os.stat(path)
    return (os.path.abspath(path), st.st_size, st.st_mtime_ns)


def mrope_positions(model, inputs) -> torch.Tensor:
    """(4, B, S) position ids for a fresh prompt, as `generate` computes them.

    Row 0 is the text position (used for the causal mask), rows 1-3 the temporal/height/width
    positions from `get_rope_index`. Mirrors `Qwen3VLForConditionalGeneration.
    _prepare_position_ids_for_generation` for an empty cache.
    """
    am = inputs["attention_mask"]
    text = (am.long().cumsum(-1) - 1).masked_fill(am == 0, 0)
    grid = inputs.get("image_grid_thw")
    mm = inputs.get("mm_token_type_ids")
    if grid is not None and mm is not None:
        vision, _ = model.model.get_rope_index(inputs["input_ids"], mm_token_type_ids=mm,
                                               image_grid_thw=grid, attention_mask=am)
    else:
        vision = text.unsqueeze(0).expand(3, -1, -1)
    return torch.cat([text[None], vision], dim=0)


def image_spans(ids: torch.Tensor, image_token_id: int) -> list[tuple[int, int]]:
    """[start, end) of each run of image placeholders in a 1-D id tensor."""
    idx = (ids == image_token_id).nonzero().flatten().tolist()
    spans = []
    for i in idx:
        if spans and spans[-1][1] == i:
            spans[-1][1] = i + 1
        else:
            spans.append([i, i + 1])
    return [tuple(s) for s in spans]


class PrefixKV:
    """KV of the last prompt minus its final token, plus what is needed to tell what still holds.

    The final prompt token is left out on purpose: `generate` must run at least one token to
    produce the first logits, and leaving exactly one keeps every draw starting from the same
    cache without a special case.
    """

    def __init__(self, image_token_id: int):
        self.image_token_id = image_token_id
        self.reset()

    def reset(self) -> None:
        self.ids: torch.Tensor | None = None
        self.sigs: list[tuple] = []
        self.kv = None

    @property
    def length(self) -> int:
        return 0 if self.ids is None else int(self.ids.numel())

    def _reusable(self, ids: torch.Tensor, spans, sigs, target: int) -> int:
        if self.ids is None or self.kv is None:
            return 0
        n = min(self.length, target)
        diff = (self.ids[:n] != ids[:n]).nonzero()
        cut = int(diff[0]) if diff.numel() else n
        for j, (s, e) in enumerate(spans):
            if s >= cut:
                break
            # an image the cut splits, or whose file is not the one the cache saw, is redone whole
            if e > cut or j >= len(self.sigs) or self.sigs[j] != sigs[j]:
                cut = s
                break
        return cut

    @torch.inference_mode()
    def extend(self, model, inputs, pos: torch.Tensor, sigs: list[tuple]) -> dict:
        """Bring the cache to `input_ids[:, :-1]`, prefilling only what is not already there."""
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise PrefixMismatch(f"batch of {ids.shape[0]} prompts")
        row = ids[0]
        target = row.numel() - 1
        grid = inputs.get("image_grid_thw")
        n_img = 0 if grid is None else int(grid.shape[0])
        spans = image_spans(row, self.image_token_id)
        if len(spans) != n_img or len(sigs) != n_img:
            raise PrefixMismatch(f"{len(spans)} placeholder runs, {n_img} grids, {len(sigs)} paths")
        if spans and spans[-1][1] > target:
            raise PrefixMismatch("an image placeholder in the final position")

        cut = self._reusable(row, spans, sigs, target)
        if cut == 0:
            self.kv = None
        else:
            self.kv.crop(cut)
        if target > cut:
            first = next((j for j, (s, _) in enumerate(spans) if s >= cut), n_img)
            pixel_values = grid_suffix = None
            if first < n_img:
                offset = int(grid[:first].prod(-1).sum())
                pixel_values = inputs["pixel_values"][offset:]
                grid_suffix = grid[first:]
            out = model(
                input_ids=ids[:, cut:target],
                attention_mask=inputs["attention_mask"][:, :target],
                position_ids=pos[:, :, cut:target],
                past_key_values=self.kv,
                cache_position=torch.arange(cut, target, device=ids.device),
                pixel_values=pixel_values, image_grid_thw=grid_suffix,
                use_cache=True, logits_to_keep=1,
            )
            self.kv = out.past_key_values
        if self.kv is None or self.kv.get_seq_length() != target:
            got = None if self.kv is None else self.kv.get_seq_length()
            self.reset()
            raise PrefixMismatch(f"cache holds {got} tokens, expected {target}")
        self.ids = row[:target].clone()
        self.sigs = list(sigs)
        return {"cached": cut, "prefilled": target - cut}

    def fork(self, k: int = 1):
        """A cache for one `generate` call of k rows that leaves this one untouched.

        Shallow on purpose: `DynamicLayer.update` concatenates into a NEW tensor, and
        `batch_repeat_interleave` assigns a new one, so the fork's layers stop sharing storage with
        ours the moment they change and nothing here is copied up front.
        """
        fork = copy.copy(self.kv)
        fork.layers = [copy.copy(layer) for layer in self.kv.layers]
        if k > 1:
            fork.batch_repeat_interleave(k)
        return fork

    def generate(self, model, inputs, pos: torch.Tensor, k: int, **gen_kwargs):
        """`model.generate` for k i.i.d. draws continuing from the cached prefix."""
        S = inputs["input_ids"].shape[1]
        if self.length != S - 1:
            raise PrefixMismatch(f"cache at {self.length} tokens for a {S}-token prompt")
        return model.generate(
            input_ids=inputs["input_ids"].repeat(k, 1),
            attention_mask=inputs["attention_mask"].repeat(k, 1),
            position_ids=pos.repeat(1, k, 1),
            past_key_values=self.fork(k),
            use_cache=True,
            **gen_kwargs,
        )
