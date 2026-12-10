"""Prompt templates and the element-line formats the two trained models expect.

Every format here is reproduced from the SFT data rather than invented: the training data is built
with these same functions (`data_construction/build_sft_data.py`), and
`data_construction/verify_sft_data.py` checks the result against the released training json
byte-for-byte. The formats are easy to get subtly wrong and a
mismatch is silent: the model still answers, just from a distribution it was never trained on.

The three that bite:

  * an element image is shown ONCE, in turn 0, and referred to by id afterwards. Continuation turns
    still print the descriptor -- `{"element_id":1,"type":"image"}` -- but no `<image>` follows it,
    so their only image is the canvas. Emitting a slot there desyncs every later turn's image list.
  * both models use the same element-line syntax now. They did not in the v1 data, where the
    predictor used `element N: kind=image, asset=<image>`; anything still written against that
    format is talking to a model that no longer exists.
  * substitution is longest-name-first `str.replace`, not `string.Template`, so `$canvas_width` is
    consumed before `$canvas` could swallow its prefix

Reproduced from planner_train.json / predictor_train.json (see data_construction/), which is what
the released checkpoints were trained on.
"""
from __future__ import annotations

import json
import os

IMAGE_SLOT = "<image>"

PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")

PLANNER_FIRST = "planning_agent_w_retrieve_multiturn_first.txt"
PLANNER_CONTINUE = "planning_agent_w_retrieve_multiturn_continue.txt"
PREDICTOR_FIRST = "predict_agent_multiturn_first.txt"
PREDICTOR_CONTINUE = "predict_agent_multiturn_continue.txt"

# The retrieval ablation (`--no-references`). Emptying `reference_paths` alone would already
# produce a slot-consistent prompt, because the substitution is `image_slots(len(...))` -- but it
# would leave the templates saying "the five images above" and "the following accepted Top-5
# reference images" with nothing beneath them, which invites the model to invent what it was told
# it could see. These variants are the trained templates with that material DELETED and nothing
# else touched, so the arm differs from the main run in exactly one thing.
# Only the first turn needs one: the continuation templates never mention references.
PLANNER_FIRST_NOREF = "planning_agent_multiturn_first_noref.txt"
PREDICTOR_FIRST_NOREF = "predict_agent_multiturn_first_noref.txt"

# The group-given planner (`--group-plans`): the functional group of every turn is supplied, and the
# planner writes only its rationale and layout instruction, conditioned on the rendered canvas.
# Unlike the main planner, a turn shows the artwork of ITS OWN group's image elements -- every turn,
# after the canvas -- and no inventory.
PLANNER_GROUPGIVEN_FIRST = "planning_agent_groupgiven_first.txt"
PLANNER_GROUPGIVEN_CONTINUE = "planning_agent_groupgiven_continue.txt"

# The title section of the planner's first-turn templates, removed whole by `--no-title`. Only the
# planner ever sees a title; the predictor and judge templates carry none.
TITLE_BLOCK = "[DOCUMENT TITLE]\n$title\n\n"

ROLES = (
    "background block",
    "visual/hero block",
    "title/headline block",
    "content block",
    "support block",
    "decorative block",
)

_CACHE: dict[str, str] = {}


def load_prompt(name: str) -> str:
    if name not in _CACHE:
        path = name if os.path.isabs(name) else os.path.join(PROMPT_DIR, name)
        with open(path, encoding="utf-8") as fh:
            _CACHE[name] = fh.read()
    return _CACHE[name]


def prompt_sha256(name: str) -> str:
    import hashlib

    return hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()


def render_template(template: str, values: dict[str, str]) -> str:
    """`$name` substitution, longest name first (the training data's renderer semantics).

    Deliberately not `string.Template`: the templates contain `$` inside no other construct, and
    longest-first ordering is what makes overlapping names like `$canvas` / `$canvas_width` safe.
    """
    rendered = template
    for name in sorted(values, key=len, reverse=True):
        rendered = rendered.replace(f"${name}", values[name])
    return rendered


def image_slots(n: int) -> str:
    return "\n".join([IMAGE_SLOT] * n)


# --------------------------------------------------------------------------- element lines


def element_lines(indices, texts, *, with_slots: bool) -> str:
    """The one element-line format both models read.

        image, turn 0:      {"element_id":0,"type":"image"} <image>
        image, later turns: {"element_id":0,"type":"image"}
        text, any turn:     {"element_id":2,"type":"text","text":"WE DON'T HAVE\\nANOTHER PLANET"}

    `with_slots` is the whole contract: the artwork is attached once, in turn 0, and every
    later mention is the descriptor alone. A text element never carries a slot -- its content is
    already in the line, json-dumped, so an embedded newline arrives as the two characters `\\n`
    and the inventory stays one line per element.

    Separators are compact (`,` `:` with no spaces) because that is what the training data has;
    json.dumps' default `", "` would differ from every line the models were trained on.
    """
    lines = []
    for i in indices:
        text = texts[i]
        if text == "":
            obj = {"element_id": i, "type": "image"}
            line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            if with_slots:
                line += f" {IMAGE_SLOT}"
        else:
            obj = {"element_id": i, "type": "text", "text": text}
            line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        lines.append(line)
    return "\n".join(lines)


# What a `current group` object contains in the training data. Anything else is the pipeline's own
# bookkeeping.
GROUP_KEYS = ("group_id", "role", "elements", "rationale", "layout_instruction")


def group_context(turn_plan: dict) -> str:
    """`$current_group` -- the plan object, indented, exactly as the predictor saw it in training.

    Filtered to the trained keys rather than passed through: the pipeline attaches fields of its
    own to a plan (`_complete`, say, which tells the planner loop whether to re-draw), and a plan
    serialised whole would carry them into the prompt. Key order follows the training data too.
    """
    return json.dumps({k: turn_plan[k] for k in GROUP_KEYS if k in turn_plan},
                      ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- turn builders


def planner_first_turn(record, *, element_images: bool = True,
                       prompt_name: str = PLANNER_FIRST,
                       title: bool = True) -> tuple[str, list[str]]:
    """(user_text, image_paths) for planner turn 0.

    Image order is positional, not named: the inventory sits above `[REFERENCE DESIGNS]` in the
    template, so element assets must precede the references in the list.

    `title=False` drops the `[DOCUMENT TITLE]` section, header and all, rather than leaving the
    header over a blank line: the run then gives the planner no title, not an empty one.
    """
    template = load_prompt(prompt_name)
    if not title:
        if TITLE_BLOCK not in template:
            raise ValueError(f"{prompt_name}: no {TITLE_BLOCK!r} block to drop")
        template = template.replace(TITLE_BLOCK, "")
    text = render_template(
        template,
        {
            "title": record.title,
            "intention": record.intention,
            "canvas_width": str(record.canvas_width),
            "canvas_height": str(record.canvas_height),
            "element_lines": element_lines(
                record.element_ids, record.render_text, with_slots=element_images
            ),
            "retrieved_examples": image_slots(len(record.reference_paths)),
        },
    )
    images = []
    if element_images:
        images += [record.asset_path(i) for i in record.image_element_ids]
    images += list(record.reference_paths)
    _check_slots(text, images, "planner turn 0")
    return text, images


def planner_continue_turn(record, remaining, canvas_path: str,
                          prompt_name: str = PLANNER_CONTINUE) -> tuple[str, list[str]]:
    text = render_template(
        load_prompt(prompt_name),
        {
            "current_canvas_image": IMAGE_SLOT,
            "remaining_element_lines": element_lines(
                remaining, record.render_text, with_slots=False
            ),
        },
    )
    images = [canvas_path]
    _check_slots(text, images, "planner continuation")
    return text, images


def group_line(group: dict) -> str:
    """`$current_group` of the group-given planner: one compact line, `elements` as supplied."""
    return json.dumps({"group_id": group["group_id"], "role": group["role"],
                       "elements": list(group["elements"])},
                      ensure_ascii=False, separators=(",", ":"))


def groupgiven_first_turn(record, group: dict, *, title: bool = True) -> tuple[str, list[str]]:
    """(user_text, image_paths) for turn 0 of the group-given planner.

    Image order follows the template: the group's element artwork, then the references.
    """
    template = load_prompt(PLANNER_GROUPGIVEN_FIRST)
    if not title:
        if TITLE_BLOCK not in template:
            raise ValueError(f"{PLANNER_GROUPGIVEN_FIRST}: no {TITLE_BLOCK!r} block to drop")
        template = template.replace(TITLE_BLOCK, "")
    text = render_template(
        template,
        {
            "title": record.title,
            "intention": record.intention,
            "canvas_width": str(record.canvas_width),
            "canvas_height": str(record.canvas_height),
            "current_group": group_line(group),
            "current_element_lines": element_lines(group["elements"], record.render_text,
                                                   with_slots=True),
            "retrieved_examples": image_slots(len(record.reference_paths)),
        },
    )
    images = ([record.asset_path(i) for i in group["elements"] if record.is_image(i)]
              + list(record.reference_paths))
    _check_slots(text, images, "group-given planner turn 0")
    return text, images


def groupgiven_continue_turn(record, group: dict, canvas_path: str) -> tuple[str, list[str]]:
    text = render_template(
        load_prompt(PLANNER_GROUPGIVEN_CONTINUE),
        {
            "current_canvas_image": IMAGE_SLOT,
            "current_group": group_line(group),
            "current_element_lines": element_lines(group["elements"], record.render_text,
                                                   with_slots=True),
        },
    )
    images = [canvas_path] + [record.asset_path(i) for i in group["elements"] if record.is_image(i)]
    _check_slots(text, images, "group-given planner continuation")
    return text, images


def predictor_first_turn(record, turn_plan: dict, target_ids,
                         prompt_name: str = PREDICTOR_FIRST) -> tuple[str, list[str]]:
    text = render_template(
        load_prompt(prompt_name),
        {
            "canvas_width": str(record.canvas_width),
            "canvas_height": str(record.canvas_height),
            "all_element_lines": element_lines(
                record.element_ids, record.render_text, with_slots=True
            ),
            "retrieved_examples": image_slots(len(record.reference_paths)),
            "current_group": group_context(turn_plan),
            "target_group_elements": element_lines(
                target_ids, record.render_text, with_slots=True
            ),
        },
    )
    images = (
        [record.asset_path(i) for i in record.image_element_ids]
        + list(record.reference_paths)
        + [record.asset_path(i) for i in target_ids if record.is_image(i)]
    )
    _check_slots(text, images, "predictor turn 0")
    return text, images


def predictor_continue_turn(record, turn_plan: dict, target_ids, canvas_path: str):
    text = render_template(
        load_prompt(PREDICTOR_CONTINUE),
        {
            "current_canvas_state": IMAGE_SLOT,
            "current_group": group_context(turn_plan),
            # the group's artwork was attached in turn 0, so only the descriptor here
            "target_group_elements": element_lines(
                target_ids, record.render_text, with_slots=False
            ),
        },
    )
    images = [canvas_path]
    _check_slots(text, images, "predictor continuation")
    return text, images


def _check_slots(text: str, images: list, where: str) -> None:
    n = text.count(IMAGE_SLOT)
    if n != len(images):
        raise ValueError(f"{where}: {n} '{IMAGE_SLOT}' slots but {len(images)} images")
