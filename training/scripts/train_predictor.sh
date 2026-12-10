#!/bin/bash
# Predictor SFT: Qwen3-VL-8B-Instruct + LoRA (r32/a64) on the language model, trainable vision
# merger, frozen vision tower. 10 epochs, global batch 64, cosine schedule, ZeRO-3 on 4 GPUs.
#
#   GPUS=0,1,2,3 bash training/scripts/train_predictor.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NUM_EPOCHS=10
DATA_PATH="${DATA_PATH:-$DATA_ROOT/sft/predictor_train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/outputs/predictor}"

GLOBAL_BATCH_SIZE=64
BATCH_PER_DEVICE=1
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

# the same per-class resolution ceilings as the planner
IMAGE_MIN_PIXELS=$((16 * BLOCK))
IMAGE_MAX_PIXELS=$((784 * BLOCK))
CANVAS_MAX_PIXELS=$((1536 * BLOCK))
REFERENCE_MAX_PIXELS=$((512 * BLOCK))
stamp_vision_config "$OUTPUT_DIR" $IMAGE_MIN_PIXELS $IMAGE_MAX_PIXELS $CANVAS_MAX_PIXELS $REFERENCE_MAX_PIXELS

cd "$REPO/training"
deepspeed --include "localhost:$GPUS" ${MASTER_PORT:+--master_port $MASTER_PORT} src/train/train_sft.py \
    --use_liger_kernel True \
    --lora_enable True \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --deepspeed scripts/zero3.json \
    --model_id $MODEL_NAME \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir "$OUTPUT_DIR" \
    --run_name predictor \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $IMAGE_MIN_PIXELS \
    --image_max_pixels $IMAGE_MAX_PIXELS \
    --canvas_max_pixels $CANVAS_MAX_PIXELS \
    --reference_max_pixels $REFERENCE_MAX_PIXELS \
    --learning_rate 1e-4 \
    --merger_lr 1e-5 \
    --vision_lr 2e-6 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to "$REPORT_TO" \
    --lazy_preprocess True \
    --save_strategy "epoch" \
    --save_total_limit 5 \
    --dataloader_num_workers 4 \
    "$@"
