# Modified from 2U1/Qwen-VL-Series-Finetune @ 46528d0 (Apache-2.0).
# See THIRD_PARTY_NOTICES.md for the changes.
import math
import os
import re
import torch
from functools import lru_cache

from PIL import Image

from transformers import AutoConfig

from qwen_vl_utils import process_vision_info

# qwen_vl_utils.smart_resize rejects images whose long/short side ratio exceeds 200.
# Some crello element images (thin lines/separators) exceed this, so pad them.
_QWEN_MAX_ASPECT_RATIO = 200
_PAD_TARGET_RATIO = 100  # pad extreme images down to this safe ratio

# What goes behind transparent pixels. qwen_vl_utils.to_rgb composites onto WHITE, which loses the
# element entirely when its artwork is also white -- measured on crello, 75 of 168 transparent
# element assets are near-white artwork against only 15 near-black, and several are 100% white over
# 95% transparency. On white those are blank rectangles, so the model cannot tell a white logo from
# a missing element.
#
# ALPHA_BG=checker composites onto GIMP's default mid-tone transparency checkerboard instead, which
# is the only common board symmetric between the extremes (contrast 102 against white artwork and
# 102 against black; a light #FFF+#CCC board scores 0 against white).
#
# IT MUST MATCH THE CHECKPOINT. A model trained under one setting and run under the other is being
# shown pictures it never saw in training. The default stays "white" (upstream behaviour); the
# training scripts set ALPHA_BG=checker and stamp it into vision_config.json next to the weights so
# inference picks the right one up automatically.
_ALPHA_BG = os.environ.get("ALPHA_BG", "white")
_CHECKER = ((153, 153, 153), (102, 102, 102))
_CHECKER_CELLS = 24          # across the long side


def _checkerboard(size, cells=_CHECKER_CELLS):
    from PIL import ImageDraw

    w, h = size
    step = max(4, max(w, h) // max(1, cells))
    board = Image.new("RGB", size, _CHECKER[0])
    draw = ImageDraw.Draw(board)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if (x // step + y // step) % 2:
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=_CHECKER[1])
    return board


def _on_checker(img):
    """RGBA onto the transparency checkerboard, at the source resolution."""
    board = _checkerboard(img.size)
    board.paste(img, mask=img.split()[3])
    return board


def _pad_extreme_aspect(image_path):
    """Return the path unchanged, or a PIL image with the alpha and aspect fixed up.

    Two things can need doing, and the path is returned untouched when neither does:

      * an aspect ratio past what smart_resize accepts, which is padded down to a safe one
      * transparency, when ALPHA_BG asks for something other than to_rgb's white

    Padding preserves the source mode so the padding and the element's own transparent background
    end up the same colour: RGBA is padded with transparent pixels that to_rgb then flattens onto
    white exactly as it flattens the element, and under ALPHA_BG=checker the image is composited
    first so both are the checkerboard.
    """
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            long_side = max(w, h)
            short_side = max(min(w, h), 1)
            needs_bg = _ALPHA_BG == "checker" and img.mode == "RGBA"
            needs_pad = long_side / short_side > _QWEN_MAX_ASPECT_RATIO - 10
            if not needs_bg and not needs_pad:
                return image_path
            img = img.copy()
    except (OSError, ValueError):
        return image_path

    if needs_bg:
        img = _on_checker(img)          # now RGB, and the pad below fills to match
    if not needs_pad:
        return img

    new_short = max(short_side, math.ceil(long_side / _PAD_TARGET_RATIO))
    if w >= h:
        new_w, new_h = w, new_short
    else:
        new_w, new_h = new_short, h

    if img.mode == "RGBA":
        canvas = Image.new("RGBA", (new_w, new_h), (0, 0, 0, 0))
    elif needs_bg:
        canvas = _checkerboard((new_w, new_h))
    else:
        canvas = Image.new("RGB", (new_w, new_h), (255, 255, 255))
        if img.mode != "RGB":
            img = img.convert("RGB")
    canvas.paste(img, ((new_w - w) // 2, (new_h - h) // 2))
    return canvas

from constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_VIDEO_TOKEN,
    LLAVA_IMAGE_TOKEN,
    LLAVA_VIDEO_TOKEN,
    VISION_START_TOKEN,
    VISION_END_TOKEN,
)


def replace_image_tokens(input_string, is_video=False):
    if is_video:
        pattern = r'\n*' + re.escape(LLAVA_VIDEO_TOKEN) + r'\n*'
        replacement = VISION_START_TOKEN + DEFAULT_VIDEO_TOKEN + VISION_END_TOKEN
    else:
        pattern = r'\n*' + re.escape(LLAVA_IMAGE_TOKEN) + r'\n*'
        replacement = VISION_START_TOKEN + DEFAULT_IMAGE_TOKEN + VISION_END_TOKEN

    return re.sub(pattern, replacement, input_string)

def llava_to_openai(conversations, is_video=False):
    role_mapping = {"human": "user", "gpt": "assistant"}

    transformed_data = []
    for conversation in conversations:
        transformed_content = replace_image_tokens(conversation["value"], is_video=is_video)
        transformed_entry = {
            "role": role_mapping.get(conversation["from"], conversation["from"]),
            "content": transformed_content,
        }
        if "reasoning" in conversation:
            transformed_entry["reasoning"] = conversation["reasoning"]
        transformed_data.append(transformed_entry)

    return transformed_data


def truncate_sequence(input_ids, labels, max_length, eos_token_id):
    if input_ids.size(0) > max_length:
        input_ids = input_ids[:max_length-1]
        labels = labels[:max_length-1]

    if eos_token_id is not None:
        input_ids = torch.cat([input_ids, torch.tensor([eos_token_id])])
        labels = torch.cat([labels, torch.tensor([eos_token_id])])

    return input_ids, labels

def pad_sequence(sequences, padding_side='right', padding_value=0):
    """
    Pad a list of sequences to the same length.
    sequences: list of tensors in [seq_len, *] shape
    """
    assert padding_side in ['right', 'left']
    max_size = sequences[0].size()
    trailing_dims = max_size[1:]
    max_len = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    output = sequences[0].new_full((batch_size, max_len) + trailing_dims, padding_value)
    for i, seq in enumerate(sequences):
        length = seq.size(0)
        if padding_side == 'right':
            output.data[i, :length] = seq
        else:
            output.data[i, -length:] = seq
    return output


def get_mm_token_type_ids(inputs, input_ids):
    mm_token_type_ids = inputs.get("mm_token_type_ids")
    if mm_token_type_ids is None:
        return torch.zeros_like(input_ids, dtype=torch.long)
    return mm_token_type_ids.to(dtype=torch.long)


@lru_cache(maxsize=32)
def get_qwen_multimodal_settings(model_id_or_path):
    model_type = AutoConfig.from_pretrained(model_id_or_path).model_type
    if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"}:
        return model_type, 16, True
    return model_type, 14, False


def use_default_system_message(model_type):
    # qwen3 family has no system message by default, but for the layout task we train it
    # with the same system prompt as LLaVA (see SYSTEM_MESSAGE in constants.py).
    return model_type in {
        "qwen2_vl", "qwen2_5_vl",
        "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe",
    }


def chat_template_uses_reasoning_prefill(processor, model_type=None):
    template = getattr(processor, "chat_template", None)
    if not template and hasattr(processor, "tokenizer"):
        template = getattr(processor.tokenizer, "chat_template", None)
    template = template or ""
    supported_model_types = {"qwen3_vl", "qwen3_5", "qwen3_5_moe"}
    if model_type not in supported_model_types:
        return False
    return (
        "reasoning_content" in template
        and "<think>" in template
        and "add_generation_prompt" in template
        and "<|im_start|>assistant" in template
    )


def model_supports_optional_reasoning(model_type):
    return model_type in {"qwen3_5", "qwen3_5_moe"}


def format_assistant_response(
    content,
    reasoning=None,
    *,
    enable_reasoning=False,
    use_reasoning_prefill=False,
    use_closed_think_prefill=False,
):
    if use_closed_think_prefill:
        return "<think>\n\n</think>\n\n", content.lstrip("\n")

    if not enable_reasoning or not isinstance(reasoning, str) or not reasoning.strip():
        return "", content

    reasoning = reasoning.strip("\n")
    content = content.lstrip("\n")

    if use_reasoning_prefill:
        return "<think>\n", f"{reasoning}\n</think>\n\n{content}"

    return "", f"<think>\n{reasoning}\n</think>\n\n{content}"

def get_image_info(image_path, min_pixel, max_pixel, width, height, image_patch_size):
    # Using this because of process_vision_info function
    # Need to fix this in the future
    content = {
        "type": "image",
        "image": _pad_extreme_aspect(image_path),
        "min_pixels": min_pixel,
        "max_pixels": max_pixel
    }

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height
    
    messages = [
        {
            "role": "user", 
            "content": [content]
        }
    ]

    image_input, _ = process_vision_info(messages, image_patch_size=image_patch_size)

    return image_input[0]

def get_video_info(video_path, min_pixels, max_pixels, width, height, fps, image_patch_size, return_video_metadata=False):
    # Using this because of process_vision_info function
    # Need to fix this in the future
    content = {
        "type": "video", 
        "video": video_path,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "fps": fps
    }

    if width is not None and height is not None:
        content["resized_width"] = width
        content["resized_height"] = height
    
    messages = [
        {
            "role": "user", 
            "content": [content]
        }
    ]

    _, video_input, video_kwargs = process_vision_info(
        messages, 
        return_video_kwargs=True, 
        image_patch_size=image_patch_size, 
        return_video_metadata=return_video_metadata
    )

    return video_input[0], video_kwargs

def samples_per_class_from_ids(label_ids, num_classes):
    
    counts = torch.bincount(
        torch.as_tensor(label_ids, dtype=torch.long),
        minlength=num_classes
    )
    
    return counts.tolist()
