# Shared setup for the three training launchers. Sourced, not run.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${PLAYGROUND_DATA:-$REPO/data}"
# Every image path in the SFT json is relative to this folder; the per-class resolution caps below
# recognise canvases and references by the `cumulative_renders` / `crello_images_revised` parts of
# those paths.
IMAGE_FOLDER="${IMAGE_FOLDER:-$DATA_ROOT/images}"
MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"

GPUS="${GPUS:-0,1,2,3}"
NUM_DEVICES=$(awk -F, '{print NF}' <<< "$GPUS")
REPORT_TO="${REPORT_TO:-none}"          # set to wandb to log there

export PYTHONPATH="$REPO/training/src:${PYTHONPATH:-}"
# image sizes span 16..1536 blocks, so the caching allocator fragments badly without this
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Transparent element artwork is composited onto GIMP's mid-tone transparency checkerboard rather
# than flattened to white, which makes a white logo distinguishable from a missing element (see
# src/dataset/data_utils.py). Inference reads the setting back from the stamp written next to the
# weights, so it does not depend on this variable being exported again.
export ALPHA_BG=checker

# One 32x32 block is one merged visual token.
BLOCK=$((32 * 32))

# What preprocessing these weights saw: written next to the weights and read back by
# inference/common/vision_config.py, because none of it is recoverable from the weights.
stamp_vision_config() {   # <output dir> <min pixels> <element max> <canvas max|null> <reference max|null>
    mkdir -p "$1"
    cat > "$1/vision_config.json" <<JSON
{
  "visual_pooling": 0,
  "image_min_pixels": $2,
  "image_max_pixels": $3,
  "canvas_max_pixels": $4,
  "reference_max_pixels": $5,
  "alpha_bg": "$ALPHA_BG"
}
JSON
}
