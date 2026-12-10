#!/bin/bash
# Retrieval-agent SFT: Qwen3-VL-8B-Instruct + LoRA (r32/a64) on the language model, trainable vision
# merger, frozen vision tower. Single-turn samples answering with group regions in pixels.
# 5 epochs, global batch 32, cosine schedule, plain DDP (torchrun) on 4 GPUs.
#
#   GPUS=0,1,2,3 bash training/scripts/train_retrieval_agent.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NUM_EPOCHS=5
DATA_PATH="${DATA_PATH:-$DATA_ROOT/sft/retrieval_agent_train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/outputs/retrieval_agent}"

GLOBAL_BATCH_SIZE=32
BATCH_PER_DEVICE=1
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

IMAGE_MIN_PIXELS=$((192 * BLOCK))
IMAGE_MAX_PIXELS=$((384 * BLOCK))
stamp_vision_config "$OUTPUT_DIR" $IMAGE_MIN_PIXELS $IMAGE_MAX_PIXELS null null

cd "$REPO/training"
CUDA_VISIBLE_DEVICES="$GPUS" torchrun \
    ${MASTER_PORT:+--rdzv_backend c10d --rdzv_endpoint localhost:$MASTER_PORT} \
    $([ -z "${MASTER_PORT:-}" ] && echo --standalone) \
    --nproc_per_node $NUM_DEVICES \
    src/train/train_sft.py \
    --use_liger_kernel True \
    --lora_enable True \
    --vision_lora False \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --model_id $MODEL_NAME \
    --data_path "$DATA_PATH" \
    --image_folder "$IMAGE_FOLDER" \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger False \
    --bits 16 \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir "$OUTPUT_DIR" \
    --run_name retrieval_agent \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $IMAGE_MIN_PIXELS \
    --image_max_pixels $IMAGE_MAX_PIXELS \
    --learning_rate 1e-4 \
    --merger_lr 1e-5 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --optim adamw_torch \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to "$REPORT_TO" \
    --lazy_preprocess True \
    --save_strategy "epoch" \
    --save_total_limit 10 \
    --dataloader_num_workers 4 \
    --ddp_find_unused_parameters False \
    --seed 42 \
    --data_seed 42 \
    "$@"
