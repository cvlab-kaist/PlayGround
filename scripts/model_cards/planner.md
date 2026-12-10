---
base_model: Qwen/Qwen3-VL-8B-Instruct
library_name: peft
license: apache-2.0
pipeline_tag: image-text-to-text
---

# PlayGround planner

The planner of [PlayGround](https://github.com/cvlab-kaist/PlayGround). At each turn it reads the canvas rendered so far, the elements
that are still unplaced and five retrieved reference designs, and answers with the next group to
place: its member elements, a role, a rationale and a natural-language `layout_instruction`.

| | |
|---|---|
| Base model | `Qwen/Qwen3-VL-8B-Instruct` |
| Trained parameters | LoRA (r 32, alpha 64, dropout 0.05) on every linear layer of the language model, and the full vision-language merger |
| Frozen | vision tower, embeddings, LM head |
| Data | `sft/planner_train.json`: 18,157 crello training designs, one multi-turn conversation each |
| Schedule | 6 epochs, global batch 64, lr 1e-4 (merger 1e-5), cosine, warmup 3% (checkpoint-1704) |
| Images | element artwork 16-784 blocks of 32x32 px, running canvas up to 1,536, references up to 512; transparent pixels composited onto a grey checkerboard |

Files: `adapter_model.safetensors` (LoRA), `non_lora_state_dict.bin` (the vision merger -- it is
not part of the adapter and must be loaded too), `vision_config.json` (the image preprocessing the
weights were trained with, read back at inference).

Use it through the [repository](https://github.com/cvlab-kaist/PlayGround)'s inference code, which loads the base model, the merger and the
adapter and builds the prompts as a raw chat string without a system message.
