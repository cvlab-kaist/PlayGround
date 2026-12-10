# Modified from 2U1/Qwen-VL-Series-Finetune @ 46528d0 (Apache-2.0).
# See THIRD_PARTY_NOTICES.md for the changes.
IGNORE_INDEX = -100

DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"
DEFAULT_VIDEO_TOKEN = "<|video_pad|>"
LLAVA_IMAGE_TOKEN = "<image>"
LLAVA_VIDEO_TOKEN = "<video>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"

# Same system prompt as LLaVA's layout_conv (llava/conversation.py) so Qwen is trained
# with identical task framing. Trailing space kept to match the LLaVA prompt exactly.
SYSTEM_MESSAGE = (
    "You are a very helpful AI assistant. "
    "Your task is to place the given graphic elements to create an aesthetically pleasing, "
    "harmonious, balanced, and visually appealing design. "
    "Please predict the position and size of each element. "
    "For text elements, additionally predict the text-related attributes. "
    "Avoid excessive element overlap and misalignment. "
)

MULTIMODAL_KEYWORDS = [
    "pixel_values",
    "image_grid_thw",
    "video_grid_thw",
    "pixel_values_videos",
    "second_per_grid_ts",
    "mm_token_type_ids",
]
