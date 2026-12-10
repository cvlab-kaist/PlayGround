<h1 align="center">Playground: Progressive Layout Generation with Render-Grounded Planning</h1>

<p align="center">
  <a href="https://jefflee0810.github.io/">Jaeho&nbsp;Lee</a> ·
  <a href="http://junhwan26.github.io/">Junhwan&nbsp;Heo</a> ·
  <a href="https://junghyun-james-park.github.io/">Junghyun&nbsp;Park</a> ·
  <a href="https://wjun0830.github.io/">WonJun&nbsp;Moon</a> <br>
  <a href="https://scholar.google.com/citations?hl=ko&user=ycUwZ1MAAAAJ">Eunju&nbsp;Yang</a> ·
  <a href="https://hugeson0235.github.io/">Seungho&nbsp;Jang</a> ·
  <a href="https://github.com/deep-overflow">Seongchan&nbsp;Kim</a> ·
  <a href="https://cvlab.kaist.ac.kr/members">Seungryong&nbsp;Kim</a><sup>†</sup>
</p>

<p align="center">KAIST&nbsp;AI<br><sub>† Corresponding author</sub></p>

<h3 align="center">arXiv 2026</h3>

<h3 align="center">
  <a href="https://arxiv.org/abs/2610.18865">Paper</a> |
  <a href="https://cvlab-kaist.github.io/PlayGround/">Project Page</a> |
  <a href="https://huggingface.co/datasets/Jaeho0810/PlayGround-data">Dataset</a> |
  <a href="#pretrained-weights">Models</a>
</h3>

<p align="center"><img src="assets/qualitative_crello.jpg" width="100%"></p>
<p align="center"><sub>Crello test designs (Figure 4 of the paper): ground truth, FlexDM, LaDeCo, PosterCopilot, VFLM and PlayGround.</sub></p>

PlayGround generates graphic-design layouts with three fine-tuned agents and a GPT judge, planning
**one group of elements at a time** against the canvas actually rendered so far.

```
            elements ──► retrieval agent ──► Top-5 reference designs
                                                     │
  turn t:   planner(conversation) ──► next group + layout instruction
                 │
                 ▼
            predictor(conversation) ──► N candidate placements ──► N renders
                 │
                 ▼
            judge (GPT) ──► accept one / rewrite the instruction and re-draw
                 │
                 ▼
            the chosen canvas is the input of turn t+1  (until every element is placed)
```

| Agent | Model | Input | Output |
|---|---|---|---|
| Retrieval agent | Qwen3-VL-8B + LoRA | canvas size, element inventory | functional groups with coarse regions → Top-5 references from the training set |
| Planner | Qwen3-VL-8B + LoRA | canvas so far, remaining elements, references | next group: members, role, rationale, `layout_instruction` |
| Predictor | Qwen3-VL-8B + LoRA | canvas so far, all elements, references, the plan | pixel box, z-order and typography of every element of the group |
| Judge | `gpt-5.6-luna` (API, not fine-tuned) | canvas before the turn, N candidate renders | pick one; accept, or retry with a rewritten instruction |

## Repository

| Path | What it is |
|---|---|
| `inference/` | the pipeline: `run_pipeline.py`, the predictor (in-process), the planner server, the judge loop, prompts |
| `retriever/` | retrieval-agent inference and the Top-5 ranking (`retrieval_bundle/`) |
| `training/` | supervised fine-tuning of the three agents (a trimmed copy of [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune)) |
| `data_construction/` | the GPT annotation of the training designs, the renders, and the build of the training data |
| `third_party/opencole/` | the OpenCOLE renderer, with text wrapped to its box and five extra font mappings |
| `scripts/` | checkpoint export, data packing and Hugging Face upload |

## Installation

One environment serves inference, the retriever, training and the data construction.

```bash
conda create -n playground python=3.11 -y
conda activate playground
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation      # training and the retrieval agent
```

The base model and the renderer's fonts come from the Hugging Face Hub (downloaded on first use, or
ahead of time):

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
huggingface-cli download cyberagent/opencole --repo-type dataset      # fonts used by the renderer
```

The judge and the data annotation call the OpenAI API: `export OPENAI_API_KEY=...`.

## Data

The data -- curated crello designs, GPT annotations, retrieval files, training conversations and
every image they refer to -- is on the Hugging Face Hub as
[Jaeho0810/PlayGround-data](https://huggingface.co/datasets/Jaeho0810/PlayGround-data), the images packed as
tar shards (about 53 GB in all):

```bash
huggingface-cli download Jaeho0810/PlayGround-data --repo-type dataset --local-dir data
for t in data/images/*.tar; do tar -xf "$t" -C data/images && rm "$t"; done
```

Paths are taken from environment variables (`inference/common/paths.py`); by default everything is
read from `./data` and `./checkpoints`.

```bash
export PLAYGROUND_DATA=/path/to/data            # default: <repo>/data
export PLAYGROUND_MODELS=/path/to/checkpoints   # default: <repo>/checkpoints
```

```
data/
├── annotations/
│   ├── train_curated.json        18,157 curated crello training designs (elements, GT boxes, typography)
│   ├── test_curated.json         2,375 curated crello test designs
│   ├── design_metadata.json      title / intention per design
│   ├── test_text_attrs.json      GT typography of test text elements (fills attributes a draw omits)
│   ├── stage1.json               GPT annotation: functional groups, roles, execution order
│   └── stage2.json               GPT annotation: rationale + layout instruction per group
├── retrieval/
│   ├── retrieval_pool_train.json     the candidate pool the retriever ranks
│   ├── reference_oracle_train.json   Top-5 references of every training design
│   └── test_top5_references.json     Top-5 references of every test design (retriever output)
├── sft/
│   ├── planner_train.json
│   ├── predictor_train.json
│   └── retrieval_agent_train.json
└── images/
    ├── crello_images/<id>/ele_N.png                        element artwork
    ├── crello_images_revised/<id>/layer_4.png              full renders (references, GT)
    └── cumulative/<id>/cumulative_renders/canvas_state_*.png   training canvases
```

Element `i` of a design is drawn from `crello_images/<render_image[i]>`, not from `ele_i.png`: `ele_N`
is crello's own numbering. An element is an image element iff `render_text[i] == ""`.

### Curated crello

The 18,157 training and 2,375 test designs are [crello](https://huggingface.co/datasets/cyberagent/crello)
4.0.0 designs as converted by [elem2design](https://github.com/microsoft/elem2design), which we
curated before annotating them. crello's annotation is noisy as layout ground truth: text boxes are often far
larger than their text (a 480x132 box around 192x87 px of ink), text that overflowed its box was
clipped by crello's editor, blank lines that crello barely shows take a full line in the renderer,
and some text is hidden under artwork drawn after it. Both splits went through the same steps:

1. **Blank lines.** Runs of `\n` are collapsed, per design, to the count that best matches crello's
   preview (5,401 train / 769 test designs changed). No line break is ever added.
2. **Clipped text**, reviewed by hand: it is wrapped inside its box so that all of it shows, unless
   the overflow is part of the design (kept for 596 train / 65 test elements).
3. **Overlapping text.** Every text element is rendered alone to get its ink; all pairwise ink
   overlaps are measured. Shadows, translucent and decorative overlaps are kept, the rest reviewed
   by hand; text hidden under later artwork is found by how much of its ink stays visible.
4. **Manual edits.** 1,508 element edits in 1,045 designs in an interactive editor that re-renders
   on every change: text, font (within crello's fonts), font size, position, z-order, and whether a
   text may overflow its box.
5. **Boxes refitted to the ink.** Width: the smallest width that reproduces the element's line
   breaks, plus 3%. Height: the ink height. Position: render, measure the ink, shift, four times,
   then checked on the integer pixel grid. Line count is preserved for 100% of the text boxes and
   the text lands where it was for 99.96% (train) / 99.99% (test); the median box is 0.90x as wide
   as crello's.
6. **Z-order and renders.** Every element carries an explicit `order`, and every design is
   re-rendered from the curated annotation (`crello_images_revised/<id>/layer_4.png`).

Line breaks are not written into the text -- the number of lines is layout information the models
should not be handed -- so the renderer wraps each text to the width of its box.

## Pretrained weights

| Agent | Hugging Face | Size |
|---|---|---|
| Planner | [Jaeho0810/PlayGround-planner](https://huggingface.co/Jaeho0810/PlayGround-planner) | 484 MB |
| Predictor | [Jaeho0810/PlayGround-predictor](https://huggingface.co/Jaeho0810/PlayGround-predictor) | 484 MB |
| Retrieval agent | [Jaeho0810/PlayGround-retrieval-agent](https://huggingface.co/Jaeho0810/PlayGround-retrieval-agent) | 650 MB |

Each holds the LoRA adapter, the trained vision merger (`non_lora_state_dict.bin`, not part of the
adapter) and `vision_config.json`, the image preprocessing the weights were trained with.

```bash
for a in planner predictor retrieval-agent; do
  huggingface-cli download Jaeho0810/PlayGround-$a --local-dir checkpoints/${a/-/_}
done
```

## Inference

`inference/run_pipeline.py` runs the whole loop on the test designs. The predictor is loaded in the
process on `--predictor-gpu`; the planner is started as its own server on `--planner-gpu` and stopped
when the run ends. Two 48 GB GPUs are enough.

```bash
export OPENAI_API_KEY=...

# the paper's configuration, first 10 test designs
python inference/run_pipeline.py --out-dir runs/ours --first-n 10 \
    --predictor-gpu 0 --planner-gpu 1 --predictor-batch 1

# the same loop, optimized: KV caches in the predictor and the planner, 3 designs in flight
python inference/run_pipeline.py --out-dir runs/ours --optimized --concurrency 3 \
    --predictor-gpu 0 --planner-gpu 1
```

**Standard vs. `--optimized`.** Both ask the models exactly the same things with the same sampling.
The standard pipeline is the one behind the paper's main results: every predictor draw prefills
the whole conversation, and the planner server runs the training forward. `--optimized` keeps each
design's KV cache in the predictor and in the planner across draws, rounds and turns, runs the
planner with the stock forward, and lets several designs share one predictor (`--concurrency`), a
list of planner servers (`--planner-url u1,u2`) and several processes share one design list
(`--claim`). It is about 3x the throughput. The two are distributionally equivalent but not bitwise
identical in bf16, so do not mix them inside one comparison.

Several processes on one output directory, with one shared planner server:

```bash
CUDA_VISIBLE_DEVICES=3 python inference/servers/planner_server.py --port 18010 --optimized &
for g in 0 1 2; do
  python inference/run_pipeline.py --out-dir runs/ours --optimized --concurrency 3 --claim \
      --planner-url http://127.0.0.1:18010 --predictor-gpu $g --run-tag gpu$g &
done
```

### Options

| Option | Default | |
|---|---|---|
| `--out-dir` | (required) | one directory per design, `<index>_<design_id>/` |
| `--ids` / `--cohort` / `--start` / `--first-n` | whole test split | which designs; order is the test json's |
| `--resume` | off | skip designs with a `final.png` |
| `--n` | 5 | predictor candidates per turn |
| `--judge-mode` | `select` | `select`: N candidates per round, ranked by the judge; `validate`: one candidate per round, accept or retry; `none`: one draw, no judge; `random`: N draws, one taken at random |
| `--predictor-batch` | all `--n` at once | draws per `generate` call; lower it to cut peak GPU memory (results are unaffected) |
| `--predictor-temperature` | 1.0 | |
| `--predictor-rounds` / `--predictor-retry-temperature-step` | 10 / 0.15 | re-draws of candidates that do not place the whole group, each round hotter (up to 1.5) |
| `--predictor-max-new-tokens` | 2048 | or `auto`, sized to the group (for very large groups) |
| `--predictor-stop-when-placed` / `--predictor-stop-on-truncation` / `--predictor-oom-fallback` | off | decoding shortcuts for large designs |
| `--planner-retries` / `--planner-retry-temperature` / `--planner-retry-temperature-step` | 10 / 0.7 / 0.05 | re-draws of a plan that does not parse (the first attempt is greedy) |
| `--planner-model` / `--predictor-model` | `$PLAYGROUND_MODELS/{planner,predictor}` | |
| `--planner-url` | launch one | running planner server(s) |
| `--reference-json` | `retrieval/test_top5_references.json` | Top-5 references per design |
| `--text-attrs` | `gt` | what fills a text attribute a draw omits: crello GT, or `default` |
| `--layout-root` + `--asset-root` | | designs from `<layout-root>/<id>/layout.json` with artwork in `<asset-root>/<id>/` (other datasets) |
| `--optimized`, `--concurrency`, `--claim`, `--run-tag` | | see above |

Fixed settings (the values every run used): predictor top-p 0.95; judge `gpt-5.6-luna`, reasoning
effort medium, at most 3 rounds then a forced final choice; text boxes too narrow for their text
are widened before rendering; the renderer wraps text to its box.

Ablations of the paper:

```bash
--no-references                      # no reference designs (and no prompt sections about them)
--reference-json <bottom5.json>      # the least similar references instead of the Top-5
--n 1 --judge-mode validate          # one candidate, judge accepts or retries
--n 1 --judge-mode none              # one candidate, no judge
--n 5 --judge-mode random            # five candidates, one taken at random
--static-plans <plans.json>          # every plan written up front; no planner
--group-plans <groups.json> --planner-model <group-given checkpoint>   # groups supplied, planner writes the instructions
--no-title                           # no document title for the planner
--branch-spec <spec.json>            # continue a finished run from a given turn (error recovery)
```

### Output

```
<out-dir>/
  run_config.json           arguments, models, prompt hashes
  summary.jsonl             one line per design
  <index>_<design_id>/
    final.png  prediction.txt  plans.md  log.json  meta.json
    turn_NN/
      planner_prompt.txt  planner_raw.txt  planner_plan.json
      predictor_prompt.txt  cand_k.raw.txt  cand_k.txt  cand_k.png
      iteration_NN/  final_selection/  judge.json     the judge's prompts, replies and decisions
      accepted.txt  canvas.png                         what this turn committed
```

## Retriever

```bash
# 1. retrieval agent: groups and coarse regions per test design (one process per GPU)
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$r python retriever/infer_retrieval_agent.py --out-dir runs/retrieval \
      --rank $r --world-size 4 &
done; wait
python retriever/infer_retrieval_agent.py --out-dir runs/retrieval --world-size 4 --combine

# 2. rank the training pool and keep five de-duplicated references per design (CPU)
python retriever/retrieval_bundle/run.py --predictions runs/retrieval/predictions.json \
    --pool $PLAYGROUND_DATA/retrieval/retrieval_pool_train.json \
    --output runs/retrieval/test_top5_references.json --audit runs/retrieval/audit.json
```

The score is `0.10 × role-aware group IoU + 0.45 × canvas aspect similarity + 0.45 × word/image
count similarity` over the whole training pool; candidates whose text overlaps the query or an
already chosen reference by 70% or more are skipped (`retriever/retrieval_bundle/FORMULA.md`).
`--dedup-unit text_element` (default) counts overlap in whole text elements, as for the released
references; `word` counts words.

## Training

```bash
# training data from the annotations (already in data/sft/; this rebuilds it)
python data_construction/build_sft_data.py --data-root $PLAYGROUND_DATA

# 4 GPUs each
GPUS=0,1,2,3 bash training/scripts/train_planner.sh            # 6 epochs, DeepSpeed ZeRO-3
GPUS=0,1,2,3 bash training/scripts/train_predictor.sh          # 10 epochs, DeepSpeed ZeRO-3
GPUS=0,1,2,3 bash training/scripts/train_retrieval_agent.sh    # 5 epochs, DDP

# keep what inference needs (LoRA + merger + vision_config.json)
python scripts/export_checkpoint.py --src outputs/planner/checkpoint-1704 --dst checkpoints/planner
python scripts/export_checkpoint.py --src outputs/predictor/checkpoint-2840 --dst checkpoints/predictor
python scripts/export_checkpoint.py --src outputs/retrieval_agent/checkpoint-2840 --dst checkpoints/retrieval_agent
```

All three are Qwen3-VL-8B-Instruct with LoRA (r 32, alpha 64) on the language model and a trainable
vision merger, the vision tower frozen; global batch 64 (retrieval agent 32), lr 1e-4 (merger 1e-5),
cosine schedule. `OUTPUT_DIR`, `DATA_PATH`, `IMAGE_FOLDER` and `REPORT_TO=wandb` can be set in the
environment; extra arguments are passed through to `train_sft.py`.

## Data construction

The training data is built from curated crello designs in three steps.

**1. GPT annotation** (`data_construction/annotation/`). Stage 1 asks `gpt-5.6-luna` to split each
design into functional groups with roles and an execution order, seeing the GT render and every
element. The cumulative canvas after each group is then rendered from the GT boxes. Stage 2 asks,
for each group in order, for a rationale and a natural-language layout instruction, seeing the GT
render and the canvas before and after that group.

```bash
python data_construction/annotation/scripts/openai/pipeline.py all --output outputs/annotation --limit 0
# or step by step: build, run-stage1, retry-stage1-invalid, render, run-stage2, retry-stage2-invalid
```

The results are `<output>/stage1.json` and `<output>/stage2_direct/final/stage2.json` (the released
ones are `data/annotations/stage{1,2}.json`) and the canvases under `<output>/samples/<id>/cumulative_renders/`.
To train on a new annotation, copy the two json files into `data/annotations/` and point
`data/images/cumulative` at `<output>/samples` before building the training data.

**2. Training data.** `data_construction/build_sft_data.py` turns the annotations into the three
agents' conversations with the same prompt functions the inference code uses. Predictor answers are
the GT boxes (cut to the canvas), with `order` the rank within the group and the elements listed in
the order the layout instruction names them.

**3. Test-time inputs.** `data_construction/build_test_text_attrs.py` extracts the GT typography of
the test designs from `cyberagent/crello` (used by `--text-attrs gt`); the Top-5 references come
from the retriever.

## Releasing to the Hugging Face Hub

```bash
huggingface-cli login
python scripts/upload_to_hf.py --namespace <namespace> --models checkpoints         # three model repos
python scripts/pack_data.py --data-root $PLAYGROUND_DATA --out hf_data            # json + image shards
python scripts/upload_to_hf.py --namespace <namespace> --data hf_data --gated      # one dataset repo
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). Third-party code keeps its own
license (`THIRD_PARTY_NOTICES.md`): `training/src/` and `third_party/opencole/` are Apache-2.0,
`inference/common/crello_render.py` is MIT. The data is derived from crello and distributed, like
crello, under
[CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/); the original design templates come from
[create.vista.com](https://create.vista.com) and their use is subject to the
[VistaCreate License Agreements](https://create.vista.com/faq/legal/licensing/license_agreements/).
The weights are adapters of Qwen3-VL-8B-Instruct (Apache-2.0).

## Acknowledgements

The training code is adapted from [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune)
(Apache-2.0), the renderer from [OpenCOLE](https://github.com/CyberAgentAILab/OpenCOLE) (Apache-2.0)
and the crello render helper from [elem2design](https://github.com/microsoft/elem2design) (MIT).
The designs come from the [crello dataset](https://huggingface.co/datasets/cyberagent/crello).
See `THIRD_PARTY_NOTICES.md`.
