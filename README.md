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
  <a href="#data-and-weights">Models</a>
</h3>

<p align="center"><img src="assets/qualitative_crello.jpg" width="100%"></p>
<p align="center"><sub>Crello test designs (Figure 4 of the paper): ground truth, FlexDM, LaDeCo, PosterCopilot, VFLM and PlayGround.</sub></p>

PlayGround generates graphic-design layouts with three fine-tuned Qwen3-VL-8B agents (retrieval
agent, planner, predictor) and a GPT judge, placing one group of elements at a time on the rendered
canvas.

## Installation

```bash
conda create -n playground python=3.11 -y
conda activate playground
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation

huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
huggingface-cli download cyberagent/opencole --repo-type dataset     # renderer fonts
export OPENAI_API_KEY=...                                            # judge and annotation
```

## Data and weights

The data ([Jaeho0810/PlayGround-data](https://huggingface.co/datasets/Jaeho0810/PlayGround-data)) is
our curated version of [crello](https://huggingface.co/datasets/cyberagent/crello) with the GPT
annotations, retrieval files and training conversations.

```bash
huggingface-cli download Jaeho0810/PlayGround-data --repo-type dataset --local-dir data
for t in data/images/*.tar; do tar -xf "$t" -C data/images && rm "$t"; done

for a in planner predictor retrieval-agent; do
  huggingface-cli download Jaeho0810/PlayGround-$a --local-dir checkpoints/${a/-/_}
done
```

| Model | Hugging Face |
|---|---|
| Planner | [Jaeho0810/PlayGround-planner](https://huggingface.co/Jaeho0810/PlayGround-planner) |
| Predictor | [Jaeho0810/PlayGround-predictor](https://huggingface.co/Jaeho0810/PlayGround-predictor) |
| Retrieval agent | [Jaeho0810/PlayGround-retrieval-agent](https://huggingface.co/Jaeho0810/PlayGround-retrieval-agent) |

Data and weights are read from `./data` and `./checkpoints`; set `PLAYGROUND_DATA` and
`PLAYGROUND_MODELS` to use other locations.

## Inference

Runs the full pipeline on the crello test set: the predictor on `--predictor-gpu`, a planner server
on `--planner-gpu` (two 48 GB GPUs).

```bash
# standard pipeline (paper results)
python inference/run_pipeline.py --out-dir runs/ours --first-n 10 --predictor-gpu 0 --planner-gpu 1

# optimized: KV caching and several designs in flight (~3x faster)
python inference/run_pipeline.py --out-dir runs/ours --optimized --concurrency 3 \
    --predictor-gpu 0 --planner-gpu 1
```

To split a run over several GPUs, start one planner server and point several processes at it:

```bash
CUDA_VISIBLE_DEVICES=3 python inference/servers/planner_server.py --port 18010 --optimized &
for g in 0 1 2; do
  python inference/run_pipeline.py --out-dir runs/ours --optimized --concurrency 3 --claim \
      --planner-url http://127.0.0.1:18010 --predictor-gpu $g --run-tag gpu$g &
done
```

| Option | Default | |
|---|---|---|
| `--ids` / `--first-n` / `--start` | all 2,375 test designs | which designs to run |
| `--resume` | off | skip designs that already have a `final.png` |
| `--n` | 5 | predictor candidates per turn |
| `--judge-mode` | `select` | `select`, `validate` (one candidate), `none`, `random` |
| `--predictor-batch` | `--n` | candidates per `generate` call; lower it to save GPU memory |
| `--no-references` | off | run without reference designs |

Each design is written to `<out-dir>/<index>_<design_id>/` (`final.png`, `prediction.txt`, and
per-turn prompts, candidates and judge decisions under `turn_NN/`).

## Evaluation

```bash
python evaluation/vlm_eval.py --run runs/ours        # VLM-based: six criteria scored by GPT-5
python evaluation/rule_metrics.py --run runs/ours    # rule-based: Val, Ove, Ali, IoU, IOPR, ARD, T.Occ, Rea
```

`vlm_eval.py` sends each `final.png` with its design intention to `gpt-5-2025-08-07`, which scores
six criteria from 1 to 5 using the prompt in `evaluation/prompts/vlm_eval.txt`: layout composition,
typography, visible element presentation, color harmony, visual style coherence and design intention
alignment. Typography is averaged only over designs that contain text. `rule_metrics.py` compares
each `prediction.txt` with the curated test designs. Results are written to
`<run>/vlm_eval/summary.json` and `<run>/rule_metrics.json`.

## Retriever

Produces `test_top5_references.json` (already included in the data).

```bash
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$r python retriever/infer_retrieval_agent.py --out-dir runs/retrieval \
      --rank $r --world-size 4 &
done; wait
python retriever/infer_retrieval_agent.py --out-dir runs/retrieval --world-size 4 --combine

python retriever/retrieval_bundle/run.py --predictions runs/retrieval/predictions.json \
    --pool data/retrieval/retrieval_pool_train.json \
    --output runs/retrieval/test_top5_references.json --audit runs/retrieval/audit.json
```

## Training

```bash
python data_construction/build_sft_data.py --data-root data       # optional: rebuild data/sft/

GPUS=0,1,2,3 bash training/scripts/train_planner.sh
GPUS=0,1,2,3 bash training/scripts/train_predictor.sh
GPUS=0,1,2,3 bash training/scripts/train_retrieval_agent.sh

# keep what inference needs (LoRA, vision merger, vision_config.json)
python scripts/export_checkpoint.py --src outputs/planner/checkpoint-1704 --dst checkpoints/planner
python scripts/export_checkpoint.py --src outputs/predictor/checkpoint-2840 --dst checkpoints/predictor
python scripts/export_checkpoint.py --src outputs/retrieval_agent/checkpoint-2840 --dst checkpoints/retrieval_agent
```

## Data construction

Regenerates the GPT annotations (`data/annotations/stage{1,2}.json`) and the training canvases.

```bash
python data_construction/annotation/scripts/openai/pipeline.py all --output outputs/annotation --limit 0
```

To train on a new annotation, copy `outputs/annotation/stage1.json` and
`outputs/annotation/stage2_direct/final/stage2.json` into `data/annotations/`, point
`data/images/cumulative` at `outputs/annotation/samples`, and rebuild the training data with
`build_sft_data.py`.

## License

Code: Apache-2.0. Third-party code keeps its own license (`THIRD_PARTY_NOTICES.md`): adapted from
[Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune),
[OpenCOLE](https://github.com/CyberAgentAILab/OpenCOLE) and
[elem2design](https://github.com/microsoft/elem2design). Data: CDLA-Permissive-2.0, derived from
[crello](https://huggingface.co/datasets/cyberagent/crello); the original templates are subject to
the [VistaCreate License Agreements](https://create.vista.com/faq/legal/licensing/license_agreements/).
