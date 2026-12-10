# Third-party code and data

This repository includes code from the projects below. Each keeps its own license; files changed
from the original carry a notice at the top.

| Path | Source | License | Changes |
|---|---|---|---|
| `training/src/` | [2U1/Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) @ 46528d0 | Apache-2.0 (`training/LICENSE`) | SFT only (DPO / GRPO / classification removed); per-class image resolution caps; transparent artwork composited onto a checkerboard (`ALPHA_BG=checker`); task system prompt for Qwen3-VL; optional visual pooling (`train/monkey_patch_visual_pooling.py`, new) |
| `third_party/opencole/` | [CyberAgentAILab/OpenCOLE](https://github.com/CyberAgentAILab/OpenCOLE) (`opencole/renderer`, `layoutlib`), as vendored by microsoft/elem2design | Apache-2.0 (`third_party/opencole/LICENSE`) | `opencole/renderer/{auto_line,fonts,renderer}.py`: text wrapped to its box (`auto_line.wrap_to_box`); five extra font-family mappings; opacity not applied |
| `inference/common/crello_render.py` | [microsoft/elem2design](https://github.com/microsoft/elem2design) `dataset/src/crello/util.py` | MIT (below) | reduced to the render path; feature schema read from `crello_features.json` |
| `inference/assets/placeholder.png` | microsoft/elem2design `app/placeholder.png` | MIT (below) | |

Data and models that are used but not included:

| What | Source | License |
|---|---|---|
| Designs (curated, see README) and `inference/common/crello_features.json` (the feature schema) | [cyberagent/crello](https://huggingface.co/datasets/cyberagent/crello) 4.0.0 | [CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/); the original templates come from [create.vista.com](https://create.vista.com) and their use is subject to the [VistaCreate License Agreements](https://create.vista.com/faq/legal/licensing/license_agreements/) |
| Fonts, downloaded at run time | [cyberagent/opencole](https://huggingface.co/datasets/cyberagent/opencole) (renderer), [cyberagent/crello](https://huggingface.co/datasets/cyberagent/crello) 5.1.0 (evaluation) | see the dataset cards |
| Base model | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Apache-2.0 |

## microsoft/elem2design -- MIT License

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
