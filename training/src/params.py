# Modified from 2U1/Qwen-VL-Series-Finetune @ 46528d0 (Apache-2.0).
# See THIRD_PARTY_NOTICES.md for the changes.
from dataclasses import dataclass, field
from typing import Optional

try:
    from accelerate.utils import ParallelismConfig as _PC
except Exception:
    class _PC:
        pass

import transformers.training_args as _ta
if not hasattr(_ta, "ParallelismConfig"):
    _ta.ParallelismConfig = _PC

from transformers import TrainingArguments as HFTrainingArguments


@dataclass
class ModelArguments:
    model_id: Optional[str] = field(default="Qwen/Qwen2-VL-7B-Instruct")


@dataclass
class TrainingArguments(HFTrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    # Recorded only: render order is data-driven (use a *_order.json for --data_path).
    # The matching inference flag (--predict_order) renders by the predicted "order" field.
    predict_order: bool = field(default=False)
    # Represent each image with N pooled tokens. 0 = off; 5 = LLaVA-style (global-avg + 2x2);
    # a perfect square N = k*k adaptive pool (k x k 2D mrope grid, no global token).
    visual_pooling: int = field(default=0)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)

    freeze_vision_tower: bool = field(default=False)
    freeze_llm: bool = field(default=False)
    freeze_merger: bool = field(default=False)
    disable_flash_attn2: bool = field(default=False)
    unfreeze_topk_llm: int = 0
    unfreeze_topk_vision: int = 0

    max_seq_length: int = field(
        default=32768, # This is the default value of the qwen2-vl model
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )

    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    vision_lora: bool = False
    use_dora: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    vision_lr: Optional[float] = None
    merger_lr: Optional[float] = None
    lora_namespan_exclude: str = field(default=None, metadata={"help": "List of namespan to exclude for LoRA"})
    num_lora_modules: int = -1
    use_liger_kernel: bool = True

    # Generation-based evaluation settings
    generation_max_new_tokens: int = field(
        default=512,
        metadata={"help": "Maximum number of new tokens to generate during evaluation."}
    )

@dataclass
class DataArguments:
    data_path: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    eval_path: str= field(
        default=None, metadata={"help": "Path to the evaluation data."}
    )
    eval_image_folder: Optional[str] = field(
        default=None, metadata={"help": "Path to the evaluation image data."}
    )
    lazy_preprocess: bool = False
    image_folder: Optional[str] = field(default=None)
    image_min_pixels: Optional[int] = field(default=3136)
    image_max_pixels: Optional[int] = field(default=12845056)
    # Per-class resolution budgets. A conversation mixes pictures that deserve different budgets:
    # the canvas is the working state the model reasons over, the retrieved references are style
    # exemplars glanced at once, and the element cut-outs are mostly tiny. A single cap has to
    # serve all three. These override `image_max_pixels` for paths matching the given substring;
    # leaving them None keeps one uniform cap, which is the previous behaviour exactly.
    canvas_path_pattern: Optional[str] = field(default="cumulative_renders")
    reference_path_pattern: Optional[str] = field(default="crello_images_revised")
    canvas_max_pixels: Optional[int] = field(default=None)
    reference_max_pixels: Optional[int] = field(default=None)
    video_min_pixels: Optional[int] = field(default=100352)
    video_max_pixels: Optional[int] = field(default=602112)
    image_resized_width: int = field(default=None)
    image_resized_height: int = field(default=None)
    video_resized_width: int = field(default=None)
    video_resized_height: int = field(default=None)
    fps: Optional[int] = field(default=None, metadata={"help": "Frames per second for video data."})
    nframes: Optional[int] = field(default=None, metadata={"help": "Number of frames for video data."})
    enable_reasoning: bool = field(
        default=False,
        metadata={"help": "Enable reasoning-field parsing and model-specific <think> prompt formatting when supported."},
    )
    grpo_expand_turns: bool = field(
        default=False,
        metadata={"help": "GRPO only: turn a T-turn conversation into T samples instead of using "
                          "turn 0 alone. Sample (design, t) is prompted with turns 0..t-1 plus "
                          "turn t's user message and must produce turn t's answer, so every turn "
                          "gets its own group and its own advantage. The history is ground truth, "
                          "not the model's own earlier output."},
    )
