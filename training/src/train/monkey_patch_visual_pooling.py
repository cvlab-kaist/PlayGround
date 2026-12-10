"""Optional N-token visual pooling for Qwen3.5-VL (gated by --visual_pooling=<N>).

Per image, the REAL pixels go through the full vision encoder + PatchMerger; only the merger
output is then pooled to N tokens:
  - N == 5  (legacy, LLaVA cls_pooling style): [ global-average , 2x2 adaptive_avg_pool2d ]
            = 1 + 4 = 5 tokens.
  - N == k*k (perfect square): k x k adaptive_avg_pool2d of the (h',w') merger grid, NO global.

To keep the three Qwen invariants consistent (image embeds, <|image_pad|> placeholders, mrope
positions) each image uses a LOGICAL grid whose post-merge size is exactly N:
  - N == 5   -> (1, 2, 10)   -> post-merge 1x5  (tokens laid out in a single mrope row)
  - N == k*k -> (1, 2k, 2k)  -> post-merge k x k  (a proper 2D mrope grid: rows AND columns)
The placeholder count in the input is reduced to N per image by `collapse_image_token_runs`.
"""
import os
from typing import Optional, Union

import torch
import transformers.models.qwen3_5.modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast
import transformers.models.qwen3_vl.modeling_qwen3_vl
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModelOutputWithPast
from transformers.cache_utils import Cache
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

from train.monkey_patch_forward import (
    _flatten_vision_features,
    _make_dummy_qwen3_visual_inputs,
    _expand_video_grid_to_frames,
    _get_deepstack_features,
)

# configured by replace_qwen3_5_visual_pooling(<N>); module-global since the patch is process-wide
_POOL_TOKENS = 5
_LOGICAL_GRID = (1, 2, 10)
_MERGE_SIZE = 2          # Qwen3.5 spatial_merge_size; the logical grid is expressed pre-this-merge


def _grid_for(num_tokens, merge_size=_MERGE_SIZE):
    """Logical [t, h, w] whose post-merge token count ((h/merge)*(w/merge)) is exactly num_tokens."""
    if num_tokens == 5:
        return (1, 2, 10)                       # legacy: global + 2x2 -> 1x5 layout
    k = int(round(num_tokens ** 0.5))
    if k * k != num_tokens:
        raise ValueError(f"visual_pooling tokens must be 5 or a perfect square, got {num_tokens}")
    return (1, k * merge_size, k * merge_size)  # post-merge k x k (2D grid)


def _merged_tokens(thw, merge_size):
    """How many tokens this image already has after the PatchMerger."""
    return int(thw[0]) * (int(thw[1]) // merge_size) * (int(thw[2]) // merge_size)


def logical_grids(image_grid_thw, merge_size, num_tokens):
    """Per-image logical grid. An image that is already at or below the budget is passed through
    with its REAL grid -- pooling it up to `num_tokens` would only duplicate values, costing
    placeholders for no information. Only images above the budget get the k x k grid.

    Pure function of the real grid, so the rope-index patch can recompute it without extra state.
    """
    out = []
    for thw in image_grid_thw:
        if _merged_tokens(thw, merge_size) <= num_tokens:
            out.append([int(thw[0]), int(thw[1]), int(thw[2])])
        else:
            out.append(list(_grid_for(num_tokens, merge_size)))
    return out


def pool_image_features(per_image_embeds, image_grid_thw, merge_size, num_tokens=None):
    """per_image_embeds: list of [m_i, C] merger outputs (already split per image).
    Returns flat pooled embeds [num_tokens*N, C] and the per-image logical grid [N, 3].
    num_tokens == 5 -> global + 2x2 (5); num_tokens == k*k -> k x k (no global)."""
    if num_tokens is None:
        num_tokens = _POOL_TOKENS
    use_global = (num_tokens == 5)
    k = 2 if use_global else int(round(num_tokens ** 0.5))
    pooled = []
    for emb, thw in zip(per_image_embeds, image_grid_thw):
        t = int(thw[0]); hp = int(thw[1]) // merge_size; wp = int(thw[2]) // merge_size
        if t * hp * wp <= num_tokens:
            pooled.append(emb)          # already within budget: keep every real token
            continue
        C = emb.shape[-1]
        grid = emb.reshape(t, hp, wp, C).mean(dim=0)             # [hp, wp, C]
        x = grid.permute(2, 0, 1).unsqueeze(0).float()           # [1, C, hp, wp]
        p = torch.nn.functional.adaptive_avg_pool2d(x, (k, k))   # [1, C, k, k]
        p = p.reshape(C, k * k).permute(1, 0).to(emb.dtype)      # [k*k, C] row-major
        if use_global:
            glob = emb.mean(dim=0, keepdim=True)                 # [1, C]  (CLS substitute)
            pooled.append(torch.cat([glob, p], dim=0))           # [5, C]
        else:
            pooled.append(p)                                     # [k*k, C]
    out = torch.cat(pooled, dim=0)
    logical = torch.tensor(logical_grids(image_grid_thw, merge_size, num_tokens),
                           device=out.device, dtype=image_grid_thw.dtype)
    return out, logical


def collapse_image_token_runs(input_ids, image_token_id, target=None, *others):
    """Collapse each maximal run of `image_token_id` in input_ids (1, L) to `target` tokens
    (defaults to the configured _POOL_TOKENS).
    `others` (e.g. attention_mask, mm_token_type_ids) are sliced with the same kept indices.
    Returns input_ids (or a tuple incl. the collapsed others)."""
    if target is None:
        target = _POOL_TOKENS
    ids = input_ids[0].tolist()
    keep, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == image_token_id:
            j = i
            while j < n and ids[j] == image_token_id:
                j += 1
            keep.extend(range(i, i + min(target, j - i)))
            i = j
        else:
            keep.append(i)
            i += 1
    idx = torch.tensor(keep, device=input_ids.device, dtype=torch.long)
    new_input = input_ids[:, idx]
    if not others:
        return new_input
    return (new_input, *[o[:, idx] for o in others])


def _qwen3_5_visual_pooling_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> Union[tuple, Qwen3_5ModelOutputWithPast]:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    if pixel_values is None and pixel_values_videos is None:
        dummy_pixel, dummy_grid = _make_dummy_qwen3_visual_inputs(self.visual)
        image_outputs = self.get_image_features(dummy_pixel, dummy_grid, return_dict=True)
        image_embeds = _flatten_vision_features(image_outputs).to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds += image_embeds.mean() * 0

    if pixel_values is not None:
        image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
        per_image = image_outputs.pooler_output
        if isinstance(per_image, torch.Tensor):
            per_image = [per_image]
        image_embeds, _ = pool_image_features(
            per_image, image_grid_thw, self.visual.spatial_merge_size, _POOL_TOKENS
        )
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
        video_embeds = _flatten_vision_features(video_outputs).to(inputs_embeds.device, inputs_embeds.dtype)
        _, video_mask = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    if position_ids is None:
        rope_video_grid_thw = _expand_video_grid_to_frames(video_grid_thw)
        position_ids = self.compute_3d_position_ids(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,   # patched get_rope_index maps it to the logical grid
            video_grid_thw=rope_video_grid_thw,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
        )

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        **kwargs,
    )
    return Qwen3_5ModelOutputWithPast(**outputs, rope_deltas=self.rope_deltas)


def replace_qwen3_5_visual_pooling(num_tokens=5):
    global _POOL_TOKENS, _LOGICAL_GRID
    _POOL_TOKENS = num_tokens
    _LOGICAL_GRID = _grid_for(num_tokens)   # validates num_tokens (5 or perfect square)

    Model = transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Model
    Model.forward = _qwen3_5_visual_pooling_forward

    # mrope must also see N tokens/image. get_rope_index is called both by our forward
    # (training) and by the generation path (inference), so patch it to map every image's
    # grid to the logical grid (post-merge = N; 1x5 for N=5, k x k for N=k*k). It reads the
    # module-global _LOGICAL_GRID at call time, so re-configuring N before load is honored.
    if not getattr(Model, "_vp_rope_patched", False):
        _orig_get_rope_index = Model.get_rope_index

        def _vp_get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None,
                               video_grid_thw=None, attention_mask=None, **kwargs):
            if image_grid_thw is not None:
                image_grid_thw = torch.tensor(
                    logical_grids(image_grid_thw, _MERGE_SIZE, _POOL_TOKENS),
                    device=image_grid_thw.device, dtype=image_grid_thw.dtype,
                )
            return _orig_get_rope_index(
                self, input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw, attention_mask=attention_mask, **kwargs,
            )

        Model.get_rope_index = _vp_get_rope_index
        Model._vp_rope_patched = True


# ------------------------------------------------------------------------------------------------
# Qwen3-VL variant. Same N-token pooling as Qwen3.5, but Qwen3-VL also injects multi-level
# "deepstack" visual features into the language model at the image-placeholder positions, so those
# must be pooled to the SAME N tokens/image (else deepstack row count != collapsed placeholder count).
# ------------------------------------------------------------------------------------------------
def _pool_deepstack_features(deepstack_list, image_grid_thw, merge_size, num_tokens):
    """Pool each deepstack level tensor [sum_merged_patches, C] to N tokens/image (same layout as
    the main embeds), so it stays aligned with the N collapsed <|image_pad|> placeholders."""
    sizes = [int(t) * (int(h) // merge_size) * (int(w) // merge_size) for t, h, w in image_grid_thw]
    out = []
    for level in deepstack_list:
        chunks = list(torch.split(level, sizes, dim=0))          # per-image [t*hp*wp, C]
        pooled, _ = pool_image_features(chunks, image_grid_thw, merge_size, num_tokens)
        out.append(pooled.to(level.dtype))
    return out




def _dedup_images(pixel_values, image_grid_thw):
    """(first-occurrence indices, per-image -> unique-slot map) for byte-identical images.

    A sample lists the same element asset once in the "all supplied elements" block and again in
    its group's target block, so ~29% of the images in a batch are exact repeats. The vision tower
    is per-image -- verified by holding the batch shape fixed and replacing the other images'
    pixels with zeros/noise, which leaves an image's embedding bit-identical -- so encoding a
    repeat again only reproduces a tensor we already have.

    Grouping is exact, not heuristic: candidates must agree on the grid and on three cheap
    reductions, and are then confirmed with `torch.equal`. The reductions are stacked so the
    device->host sync happens once per batch rather than once per image.

    Encoding fewer images does change the results in the last bf16 digits, because the batch shape
    picks a different GEMM tiling and so a different accumulation order. That is the same class of
    perturbation as any change in batch composition, which varies here anyway.
    """
    if os.environ.get("QWEN_DEDUP_IMAGES", "1").strip() == "0":
        return list(range(image_grid_thw.shape[0])), None
    sizes = [int(t) * int(h) * int(w) for t, h, w in image_grid_thw]
    chunks = torch.split(pixel_values, sizes, dim=0)
    if len(chunks) < 2:
        return list(range(len(chunks))), None
    sig = torch.stack([torch.stack([c.sum(), c[0].sum(), c[-1].sum()]) for c in chunks])
    sig = sig.float().cpu().tolist()
    keep, mapping, buckets = [], [], {}
    for i, ch in enumerate(chunks):
        key = (sizes[i], int(image_grid_thw[i][1]), round(sig[i][0], 3),
               round(sig[i][1], 3), round(sig[i][2], 3))
        slot = None
        for cand in buckets.get(key, ()):
            if torch.equal(chunks[keep[cand]], ch):
                slot = cand
                break
        if slot is None:
            slot = len(keep)
            buckets.setdefault(key, []).append(slot)
            keep.append(i)
        mapping.append(slot)
    if len(keep) == len(chunks):
        return keep, None                      # nothing repeated; keep the original path
    return keep, mapping


def _expand_deepstack(deepstack_list, unique_grid_thw, merge_size, mapping):
    """Re-lay each deepstack level from unique-image order back into full per-image order."""
    sizes = [int(t) * (int(h) // merge_size) * (int(w) // merge_size) for t, h, w in unique_grid_thw]
    out = []
    for level in deepstack_list:
        chunks = list(torch.split(level, sizes, dim=0))
        out.append(torch.cat([chunks[m] for m in mapping], dim=0))
    return out


def _qwen3_vl_visual_pooling_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    **kwargs: Unpack[TransformersKwargs],
) -> Union[tuple, Qwen3VLModelOutputWithPast]:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    image_mask = None
    video_mask = None
    merge_size = self.visual.spatial_merge_size

    if pixel_values is None and pixel_values_videos is None:
        dummy_pixel, dummy_grid = _make_dummy_qwen3_visual_inputs(self.visual)
        image_outputs = self.get_image_features(dummy_pixel, dummy_grid, return_dict=True)
        dummy_deepstack = _get_deepstack_features(image_outputs)
        image_embeds = _flatten_vision_features(image_outputs).to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds += image_embeds.mean() * 0

    if pixel_values is not None:
        # encode each distinct image once; duplicates are re-used, not re-encoded
        keep, mapping = _dedup_images(pixel_values, image_grid_thw)
        if mapping is None:
            enc_pixels, enc_grid = pixel_values, image_grid_thw
        else:
            sizes = [int(t) * int(h) * int(w) for t, h, w in image_grid_thw]
            chunks = torch.split(pixel_values, sizes, dim=0)
            enc_pixels = torch.cat([chunks[i] for i in keep], dim=0)
            enc_grid = image_grid_thw[torch.as_tensor(keep, device=image_grid_thw.device)]
        image_outputs = self.get_image_features(enc_pixels, enc_grid, return_dict=True)
        deepstack_image_embeds = _get_deepstack_features(image_outputs)
        # --- N-token pooling: main merger output + every deepstack level ---
        per_image = image_outputs.pooler_output
        if isinstance(per_image, torch.Tensor):
            per_image = [per_image]
        if mapping is not None:
            per_image = [per_image[m] for m in mapping]
            if deepstack_image_embeds is not None:
                deepstack_image_embeds = _expand_deepstack(
                    deepstack_image_embeds, enc_grid, merge_size, mapping
                )
        image_embeds, _ = pool_image_features(per_image, image_grid_thw, merge_size, _POOL_TOKENS)
        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        if deepstack_image_embeds is not None:
            deepstack_image_embeds = _pool_deepstack_features(
                deepstack_image_embeds, image_grid_thw, merge_size, _POOL_TOKENS
            )
        image_mask, _ = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        # video path is left un-pooled (this task is image-only; pooling video is not implemented)
        video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
        deepstack_video_embeds = _get_deepstack_features(video_outputs)
        video_embeds = _flatten_vision_features(video_outputs).to(inputs_embeds.device, inputs_embeds.dtype)
        _, video_mask = self.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        image_mask = image_mask[..., 0]
        video_mask = video_mask[..., 0]
        visual_pos_masks = image_mask | video_mask
        deepstack_visual_embeds = []
        image_mask_joint = image_mask[visual_pos_masks]
        video_mask_joint = video_mask[visual_pos_masks]
        for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
            embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
            embed_joint[image_mask_joint, :] = img_embed
            embed_joint[video_mask_joint, :] = vid_embed
            deepstack_visual_embeds.append(embed_joint)
    elif image_mask is not None:
        image_mask = image_mask[..., 0]
        visual_pos_masks = image_mask
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        video_mask = video_mask[..., 0]
        visual_pos_masks = video_mask
        deepstack_visual_embeds = deepstack_video_embeds

    if visual_pos_masks is None:
        B, S, H = inputs_embeds.shape
        visual_pos_masks = torch.zeros((B, S), dtype=torch.bool, device=inputs_embeds.device)
        deepstack_visual_embeds = [t.narrow(0, 0, 0) for t in dummy_deepstack]

    if position_ids is None:
        rope_video_grid_thw = _expand_video_grid_to_frames(video_grid_thw)
        position_ids = self.compute_3d_position_ids(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,   # patched get_rope_index maps it to the logical grid
            video_grid_thw=rope_video_grid_thw,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
        )

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **kwargs,
    )
    return Qwen3VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
    )


def replace_qwen3_vl_visual_pooling(num_tokens=5):
    global _POOL_TOKENS, _LOGICAL_GRID
    _POOL_TOKENS = num_tokens
    _LOGICAL_GRID = _grid_for(num_tokens)   # validates num_tokens (5 or perfect square)

    Model = transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLModel
    Model.forward = _qwen3_vl_visual_pooling_forward

    if not getattr(Model, "_vp_rope_patched", False):
        _orig_get_rope_index = Model.get_rope_index

        def _vp_get_rope_index(self, input_ids, mm_token_type_ids, image_grid_thw=None,
                               video_grid_thw=None, attention_mask=None, **kwargs):
            if image_grid_thw is not None:
                image_grid_thw = torch.tensor(
                    logical_grids(image_grid_thw, _MERGE_SIZE, _POOL_TOKENS),
                    device=image_grid_thw.device, dtype=image_grid_thw.dtype,
                )
            return _orig_get_rope_index(
                self, input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw, attention_mask=attention_mask, **kwargs,
            )

        Model.get_rope_index = _vp_get_rope_index
        Model._vp_rope_patched = True
