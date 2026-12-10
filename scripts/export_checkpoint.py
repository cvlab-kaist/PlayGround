"""Copy the files inference needs out of a training checkpoint, ready to upload.

A checkpoint directory written by training is ~3.3 GB, most of it DeepSpeed state for resuming.
Inference needs ~0.5 GB:

    adapter_config.json  adapter_model.safetensors   the LoRA on the language model
    non_lora_state_dict.bin                          the trained vision merger (NOT in the adapter)
    config.json  processor_config.json  chat_template.jinja  tokenizer.json  tokenizer_config.json
    vision_config.json                               the image preprocessing it was trained with

`vision_config.json` is stamped by the training launcher into the run directory, i.e. the parent of
`checkpoint-N`; it is copied next to the weights here. A checkpoint without one gets the values
given on the command line.

    python scripts/export_checkpoint.py --src outputs/planner/checkpoint-1704 --dst checkpoints/planner
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

FILES = ("adapter_config.json", "adapter_model.safetensors", "non_lora_state_dict.bin",
         "config.json", "processor_config.json", "chat_template.jinja", "tokenizer.json",
         "tokenizer_config.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="checkpoint-N directory")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--image-min-blocks", type=int, default=None,
                    help="only for a checkpoint without vision_config.json")
    ap.add_argument("--image-max-blocks", type=int, default=None,
                    help="only for a checkpoint without vision_config.json")
    ap.add_argument("--alpha-bg", default="checker",
                    help="only for a checkpoint without vision_config.json")
    a = ap.parse_args()

    os.makedirs(a.dst, exist_ok=True)
    for name in FILES:
        src = os.path.join(a.src, name)
        if not os.path.exists(src):
            raise SystemExit(f"missing {src}")
        shutil.copy2(src, os.path.join(a.dst, name))

    stamp = next((p for p in (os.path.join(a.src, "vision_config.json"),
                              os.path.join(os.path.dirname(os.path.normpath(a.src)),
                                           "vision_config.json"))
                  if os.path.exists(p)), None)
    if stamp:
        cfg = json.load(open(stamp))
    else:
        if not (a.image_min_blocks and a.image_max_blocks):
            raise SystemExit("no vision_config.json found; pass --image-min-blocks/--image-max-blocks")
        cfg = {"visual_pooling": 0, "image_min_pixels": a.image_min_blocks * 1024,
               "image_max_pixels": a.image_max_blocks * 1024, "canvas_max_pixels": None,
               "reference_max_pixels": None, "alpha_bg": a.alpha_bg}
    with open(os.path.join(a.dst, "vision_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    total = sum(os.path.getsize(os.path.join(a.dst, f)) for f in os.listdir(a.dst))
    print(f"{a.dst}: {len(os.listdir(a.dst))} files, {total / 2**20:.0f} MiB, vision {cfg}")


if __name__ == "__main__":
    main()
