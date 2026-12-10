---
license: cdla-permissive-2.0
language:
- en
pretty_name: PlayGround data (curated crello)
size_categories:
- 10K<n<100K
source_datasets:
- cyberagent/crello
tags:
- graphic-design
- layout-generation
extra_gated_prompt: >-
  The designs are derived from the crello dataset (cyberagent/crello). The original design
  templates come from create.vista.com (formerly crello.com); their copyrights belong to their
  owners, and using this data requires agreeing to the VistaCreate License Agreements
  (https://create.vista.com/faq/legal/licensing/license_agreements/).
---

# PlayGround data

The data of [PlayGround](https://github.com/cvlab-kaist/PlayGround): 18,157 training and 2,375 test designs from
[crello](https://huggingface.co/datasets/cyberagent/crello) 4.0.0 that we curated, their GPT
annotations, the retrieval files, the training conversations of the three agents, and every image
they refer to.

| Path | What it is |
|---|---|
| `annotations/{train,test}_curated.json` | the curated designs: elements, ground-truth boxes, z-order and typography |
| `annotations/design_metadata.json` | title / intention per design |
| `annotations/test_text_attrs.json` | ground-truth typography of the test text elements |
| `annotations/stage1.json`, `stage2.json` | GPT annotation of the training designs: functional groups, roles and execution order; rationale and layout instruction per group |
| `retrieval/` | the retrieval pool, the Top-5 references of every training design, and of every test design |
| `sft/` | planner, predictor and retrieval-agent training conversations |
| `images/crello_images-*.tar` | element artwork, `crello_images/<id>/ele_N.png` |
| `images/crello_images_revised-*.tar` | full renders of the curated designs, `crello_images_revised/<id>/layer_4.png` |
| `images/cumulative-*.tar` | training canvases, `cumulative/<id>/cumulative_renders/canvas_state_*.png` |

## Download

```bash
huggingface-cli download Jaeho0810/PlayGround-data --repo-type dataset --local-dir data
for t in data/images/*.tar; do tar -xf "$t" -C data/images && rm "$t"; done
export PLAYGROUND_DATA=$PWD/data
```

## Curation

crello stores text boxes that are arbitrary in size, text that the original editor clipped at the
box edge, blank lines that its renderer hardly shows, and z-orders under which text can end up hidden
by later artwork. We normalised blank lines, reviewed clipped and overlapping text by hand, made
1,508 element edits in 1,045 designs (text, font, font size, position, z-order) in an interactive
editor, refitted every text box to its rendered ink, gave every element an explicit z-order, and
re-rendered every design. See the [repository README](https://github.com/cvlab-kaist/PlayGround#curated-crello) for the details.

## License

Derived from [cyberagent/crello](https://huggingface.co/datasets/cyberagent/crello) and distributed,
like crello, under [CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/) (text in `LICENSE`).
The original design templates come from [create.vista.com](https://create.vista.com) (formerly
crello.com); neither we nor the crello distributors own their copyrights, and by using this data you
agree to the [VistaCreate License Agreements](https://create.vista.com/faq/legal/licensing/license_agreements/).
`stage1.json` and `stage2.json` were generated with an OpenAI model.

If you use this data, please also cite crello:

```bibtex
@article{yamaguchi2021canvasvae,
  title={CanvasVAE: Learning to Generate Vector Graphic Documents},
  author={Yamaguchi, Kota},
  journal={ICCV},
  year={2021}
}
```
