---
base_model: Qwen/Qwen3-VL-8B-Instruct
library_name: peft
license: apache-2.0
pipeline_tag: image-text-to-text
---

# PlayGround retrieval agent

The retrieval agent of [PlayGround](https://github.com/cvlab-kaist/PlayGround). From the canvas size and the supplied elements it
predicts the functional groups the design is likely to form, with a role and a coarse pixel region
for each. Those regions are the query that ranks the training designs to pick the five references
the planner and the predictor are shown.

| | |
|---|---|
| Base model | `Qwen/Qwen3-VL-8B-Instruct` |
| Trained parameters | LoRA (r 32, alpha 64, dropout 0.05) on every linear layer of the language model, and the full vision-language merger |
| Frozen | vision tower, embeddings, LM head |
| Data | `sft/retrieval_agent_train.json`: 18,157 crello training designs, one single-turn sample each |
| Schedule | 5 epochs, global batch 32, lr 1e-4 (merger 1e-5), cosine, warmup 3% (checkpoint-2840) |
| Images | element artwork 192-384 blocks of 32x32 px; transparent pixels composited onto a grey checkerboard |

Files: `adapter_model.safetensors` (LoRA), `non_lora_state_dict.bin` (the vision merger -- it is
not part of the adapter and must be loaded too), `vision_config.json` (the image preprocessing the
weights were trained with).

Use it through the [repository](https://github.com/cvlab-kaist/PlayGround)'s `retriever/infer_retrieval_agent.py`.
