"""The raw chat string the Qwen3-VL agents are prompted with.

Built by hand -- `<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n` per turn -- with NO
system message; every reported result was produced this way. (The training code prepends
`SYSTEM_MESSAGE` from `training/src/constants.py`; inference deliberately leaves it out.)
"""
from __future__ import annotations


def build_prompt(turns: list[dict]) -> tuple[str, list[str]]:
    """(prompt, image paths). `turns` is [{user_text, images, assistant_text?}, ...]."""
    from dataset.data_utils import replace_image_tokens

    parts, images = [], []
    for t in turns:
        parts.append("<|im_start|>user\n" + replace_image_tokens(t["user_text"])
                     + "<|im_end|>\n<|im_start|>assistant\n")
        images.extend(t.get("images") or [])
        if t.get("assistant_text") is not None:
            parts.append(t["assistant_text"] + "<|im_end|>\n")
    prompt = "".join(parts)
    n_slots = prompt.count("<|image_pad|>")
    if n_slots != len(images):
        raise ValueError(f"{n_slots} image placeholders but {len(images)} image paths")
    return prompt, images
