"""Strict two-stage grouping/instruction contracts and prompt rendering."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Iterable, Mapping, Sequence

from .errors import PipelineValidationError
from .prompt_files import prompt_sha256, read_prompt
from .role_taxonomy import TWO_STAGE_ROLES

_STAGE1_PROMPT = "STAGE1_grouping.txt"
_STAGE1_MEMBERSHIP_REPAIR_PROMPT = "STAGE1_membership_repair.txt"
_STAGE1_ROLE_REPAIR_PROMPT = "STAGE1_role_repair.txt"
_STAGE1_REFINE_PROMPT = "stage1_refine.txt"
_STAGE2_PROMPT = "STAGE2_instruction.txt"
_STAGE2_TURN_DELTA_PROMPT = "STAGE2_instruction_turn_delta.txt"
STAGE2_CONVERSATION_FORMAT_VERSION = "stage2_compact_history_v1"
STAGE2_COMPACT_HISTORY_REQUEST_MODE = "compact_history"
_STAGE2_SINGLETURN_BENCHMARK_PROMPT = "STAGE2_instruction_singleturn_benchmark.txt"

_REQUIRED_RATIONALE_FIELDS = (
    "why_this_group",
    "why_now",
    "why_this_layout",
)
_REQUIRED_RATIONALE_KEYS = set(_REQUIRED_RATIONALE_FIELDS)
_COORDINATE_PATTERNS = (
    re.compile(
        r"\b(?:bbox|bounding box|coordinate(?!\s+with\b)|coordinates(?!\s+with\b))\b",
        re.I,
    ),
    re.compile(r"\b(?:left|top|width|height|x|y)\s*[:=]\s*-?\d", re.I),
    re.compile(r"\bpos_\d+\b", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:px|pixels?)\b", re.I),
)
_ELEMENT_REF = re.compile(
    r"\(elements?\s+(\d+(?:\s*,\s*\d+)*(?:\s*,?\s*and\s+\d+)?)\)",
    re.I,
)
_GROUP_REF = re.compile(r"\bgroup\s+(\d+)\b", re.I)
_CURRENT_RENDER_MARKER = "<|stage2_current_render|>"
_NEXT_STATE_RENDER_MARKER = "<|stage2_next_state_render|>"
_SOURCE_IMAGE_MARKER = re.compile(r"<\|stage2_source_image_(\d+)\|>")


@dataclass(frozen=True)
class PromptRequest:
    """Model prompt text plus image paths in exact multimodal order."""

    prompt: str
    image_paths: tuple[str, ...]


@dataclass(frozen=True)
class PromptPairIdentity:
    """Stable identity for the ordered Stage 1 / Stage 2 prompt pair."""

    stage1_sha256: str
    stage2_sha256: str
    pair_sha256: str


@dataclass(frozen=True)
class Stage2ConversationIdentity:
    """Stable identity for Stage 2 compact-history prompt semantics."""

    stage2_sha256: str
    stage2_delta_sha256: str
    conversation_format_version: str
    compact_history_sha256: str


def prompt_pair_identity(
    stage1_prompt_path: str | Path | None = None,
    stage2_prompt_path: str | Path | None = None,
) -> PromptPairIdentity:
    """Return SHA-256 identity for the ordered Stage 1 then Stage 2 prompts."""

    stage1_hash = prompt_sha256(
        _STAGE1_PROMPT if stage1_prompt_path is None else stage1_prompt_path
    )
    stage2_hash = prompt_sha256(
        _STAGE2_PROMPT if stage2_prompt_path is None else stage2_prompt_path
    )
    payload = json.dumps(
        {"stage1": stage1_hash, "stage2": stage2_hash},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return PromptPairIdentity(
        stage1_hash, stage2_hash, hashlib.sha256(payload).hexdigest()
    )


def stage2_conversation_identity(
    stage2_prompt_path: str | Path | None = None,
    stage2_delta_prompt_path: str | Path | None = None,
    *,
    conversation_format_version: str = STAGE2_CONVERSATION_FORMAT_VERSION,
) -> Stage2ConversationIdentity:
    """Return identity for compact-history Stage 2 semantics.

    The first-turn prompt, later-turn delta prompt, and durable conversation
    format all affect replay compatibility and therefore the run identity.
    """

    stage2_hash = prompt_sha256(
        _STAGE2_PROMPT if stage2_prompt_path is None else stage2_prompt_path
    )
    delta_hash = prompt_sha256(
        _STAGE2_TURN_DELTA_PROMPT
        if stage2_delta_prompt_path is None
        else stage2_delta_prompt_path
    )
    payload = json.dumps(
        {
            "request_mode": STAGE2_COMPACT_HISTORY_REQUEST_MODE,
            "stage2": stage2_hash,
            "stage2_delta": delta_hash,
            "conversation_format_version": conversation_format_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return Stage2ConversationIdentity(
        stage2_sha256=stage2_hash,
        stage2_delta_sha256=delta_hash,
        conversation_format_version=conversation_format_version,
        compact_history_sha256=hashlib.sha256(payload).hexdigest(),
    )


def parse_strict_json(text: str) -> dict[str, Any]:
    """Parse exactly one JSON object, rejecting fences, prose, arrays, and trailing text."""

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise PipelineValidationError("model output must be one JSON object")
    return parsed


def build_stage1_json_schema(context: Mapping[str, Any]) -> dict[str, Any]:
    """Build the structural decoding schema for a Stage 1 response.

    JSON Schema prevents syntax, key, primitive-type, role-enum, and out-of-domain
    element-ID drift. The semantic validator remains authoritative for invariants
    JSON Schema cannot express cleanly, including exact cross-group partitioning.
    """

    element_ids = sorted(_elements_by_id(context))
    group_id_schema = {
        "type": "integer",
        "minimum": 0,
        "maximum": len(element_ids) - 1,
    }
    element_id_schema = {"type": "integer", "enum": element_ids}
    return {
        "type": "object",
        "properties": {
            "groups": {
                "type": "array",
                "minItems": 1,
                "maxItems": len(element_ids),
                "items": {
                    "type": "object",
                    "properties": {
                        "group_id": group_id_schema,
                        "role": {"type": "string", "enum": list(TWO_STAGE_ROLES)},
                        "elements": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": len(element_ids),
                            "items": element_id_schema,
                        },
                        "grouping_reason": {"type": "string", "minLength": 1},
                    },
                    "required": ["group_id", "role", "elements", "grouping_reason"],
                    "additionalProperties": False,
                },
            },
            "execution_order": {
                "type": "array",
                "minItems": 1,
                "maxItems": len(element_ids),
                "items": {
                    "type": "object",
                    "properties": {
                        "group_id": group_id_schema,
                        "execution_reason": {"type": "string", "minLength": 1},
                    },
                    "required": ["group_id", "execution_reason"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["groups", "execution_order"],
        "additionalProperties": False,
    }


def build_stage1_membership_repair_json_schema(
    context: Mapping[str, Any], invalid_stage1: Mapping[str, Any]
) -> dict[str, Any]:
    """Build an exact-key element-to-group schema for model-directed repair.

    Representing membership as one required property per source element makes
    omission and duplication impossible in the repair response itself. The model,
    rather than a local heuristic, still chooses every element's group.
    """

    element_ids = sorted(_elements_by_id(context))
    group_ids = _stage1_repair_candidate_group_ids(invalid_stage1)
    properties = {
        str(element_id): {"type": "integer", "enum": group_ids}
        for element_id in element_ids
    }
    return {
        "type": "object",
        "properties": {
            "element_to_group": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }
        },
        "required": ["element_to_group"],
        "additionalProperties": False,
    }


def build_stage1_role_repair_json_schema(
    context: Mapping[str, Any], invalid_stage1: Mapping[str, Any]
) -> dict[str, Any]:
    """Build an exact-key group-role schema for background-role repair."""

    _elements_by_id(context)
    group_ids = _stage1_repair_candidate_group_ids(invalid_stage1)
    properties = {
        str(group_id): {"type": "string", "enum": list(TWO_STAGE_ROLES)}
        for group_id in group_ids
    }
    return {
        "type": "object",
        "properties": {
            "group_roles": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }
        },
        "required": ["group_roles"],
        "additionalProperties": False,
    }


def build_stage2_json_schema(
    context: Mapping[str, Any], stage1: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the model-facing structural schema for a Stage 2 response.

    Turn IDs are derived from validated Stage 1 output by
    ``materialize_stage2_output``. The model emits group identity, role, and element
    membership, which are validated against Stage 1 before materialization.
    """

    validated_stage1 = validate_stage1_output(stage1, context)
    groups = validated_stage1["groups"]
    element_ids = sorted(_elements_by_id(context))
    turn_count = len(groups)
    rationale_properties = {
        key: {"type": "string", "minLength": 1} for key in _REQUIRED_RATIONALE_FIELDS
    }
    turn_schema = {
        "type": "object",
        "properties": {
            "group_id": {
                "type": "integer",
                "enum": [int(group["group_id"]) for group in groups],
            },
            "role": {"type": "string", "enum": list(TWO_STAGE_ROLES)},
            "elements": {
                "type": "array",
                "minItems": 1,
                "maxItems": len(element_ids),
                "items": {"type": "integer", "enum": element_ids},
            },
            "rationale": {
                "type": "object",
                "properties": rationale_properties,
                "required": list(_REQUIRED_RATIONALE_FIELDS),
                "additionalProperties": False,
            },
            "layout_instruction": {"type": "string", "minLength": 1},
        },
        "required": [
            "group_id",
            "role",
            "elements",
            "rationale",
            "layout_instruction",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "turn_plans": {
                "type": "array",
                "minItems": turn_count,
                "maxItems": turn_count,
                "items": turn_schema,
            }
        },
        "required": ["turn_plans"],
        "additionalProperties": False,
    }


def build_stage2_turn_json_schema(
    context: Mapping[str, Any], stage1: Mapping[str, Any], turn_id: int
) -> dict[str, Any]:
    """Build a strict model schema for one execution-order Stage 2 request."""

    validated_stage1, group, _ = _stage2_turn_context(context, stage1, turn_id)
    del validated_stage1
    rationale_properties = {
        key: {"type": "string", "minLength": 1} for key in _REQUIRED_RATIONALE_FIELDS
    }
    turn_schema = {
        "type": "object",
        "properties": {
            "group_id": {"type": "integer", "enum": [group["group_id"]]},
            "role": {"type": "string", "enum": [group["role"]]},
            "elements": {
                "type": "array",
                "minItems": len(group["elements"]),
                "maxItems": len(group["elements"]),
                "items": {"type": "integer", "enum": list(group["elements"])},
            },
            "rationale": {
                "type": "object",
                "properties": rationale_properties,
                "required": list(_REQUIRED_RATIONALE_FIELDS),
                "additionalProperties": False,
            },
            "layout_instruction": {"type": "string", "minLength": 1},
        },
        "required": [
            "group_id",
            "role",
            "elements",
            "rationale",
            "layout_instruction",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"turn_plan": turn_schema},
        "required": ["turn_plan"],
        "additionalProperties": False,
    }


def materialize_stage2_output(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the model group contract, derive turn IDs, and validate Stage 2."""

    validated_stage1 = validate_stage1_output(stage1, context)
    if set(response) != {"turn_plans"}:
        raise PipelineValidationError(
            "stage2 model top-level key must be exactly turn_plans"
        )
    model_turns = response["turn_plans"]
    if not isinstance(model_turns, list) or len(model_turns) != len(
        validated_stage1["execution_order"]
    ):
        raise PipelineValidationError(
            "stage2 model output must contain exactly one turn per stage1 group"
        )

    groups_by_id = {
        int(group["group_id"]): group for group in validated_stage1["groups"]
    }
    materialized_turns: list[dict[str, Any]] = []
    for turn_id, (model_turn, order_entry) in enumerate(
        zip(model_turns, validated_stage1["execution_order"], strict=True)
    ):
        if not isinstance(model_turn, Mapping) or set(model_turn) != {
            "group_id",
            "role",
            "elements",
            "rationale",
            "layout_instruction",
        }:
            raise PipelineValidationError(
                "stage2 model turn keys must be exactly group_id, role, elements, "
                "rationale, and layout_instruction"
            )
        group_id = int(order_entry["group_id"])
        group = groups_by_id[group_id]
        if (
            type(model_turn["group_id"]) is not int
            or model_turn["group_id"] != group_id
        ):
            raise PipelineValidationError(
                f"stage2 model turn {turn_id} group_id must match stage1 execution_order"
            )
        if model_turn["role"] != group["role"]:
            raise PipelineValidationError(
                f"stage2 model turn {turn_id} role must match stage1 group role"
            )
        members = _validate_member_list(
            model_turn["elements"],
            f"stage2 model turn {turn_id} elements",
        )
        if members != group["elements"]:
            raise PipelineValidationError(
                f"stage2 model turn {turn_id} elements must exactly equal the Stage1 "
                f"group elements {group['elements']}; received {members}"
            )
        materialized_turns.append(
            {
                "turn_id": turn_id,
                "group_id": model_turn["group_id"],
                "role": model_turn["role"],
                "elements": members,
                "rationale": model_turn["rationale"],
                "layout_instruction": model_turn["layout_instruction"],
            }
        )

    return validate_stage2_output(
        {"turn_plans": materialized_turns},
        context,
        validated_stage1,
    )


def materialize_stage2_turn_output(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    turn_id: int,
) -> dict[str, Any]:
    """Derive one turn ID and validate one model response against execution_order."""

    _, group, _ = _stage2_turn_context(context, stage1, turn_id)
    if set(response) != {"turn_plan"}:
        raise PipelineValidationError(
            "stage2 turn model top-level key must be exactly turn_plan"
        )
    model_turn = response["turn_plan"]
    if not isinstance(model_turn, Mapping) or set(model_turn) != {
        "group_id",
        "role",
        "elements",
        "rationale",
        "layout_instruction",
    }:
        raise PipelineValidationError(
            "stage2 turn model keys must be exactly group_id, role, elements, rationale, "
            "and layout_instruction"
        )
    if (
        type(model_turn["group_id"]) is not int
        or model_turn["group_id"] != group["group_id"]
    ):
        raise PipelineValidationError(
            f"stage2 model turn {turn_id} group_id must match stage1 execution_order"
        )
    if model_turn["role"] != group["role"]:
        raise PipelineValidationError(
            f"stage2 model turn {turn_id} role must match stage1 group role"
        )
    members = _validate_member_list(
        model_turn["elements"], f"stage2 model turn {turn_id} elements"
    )
    if members != group["elements"]:
        raise PipelineValidationError(
            f"stage2 model turn {turn_id} elements must exactly equal the Stage1 group "
            f"elements {group['elements']}; received {members}"
        )
    return validate_stage2_turn_output(
        {
            "turn_id": turn_id,
            "group_id": model_turn["group_id"],
            "role": model_turn["role"],
            "elements": members,
            "rationale": model_turn["rationale"],
            "layout_instruction": model_turn["layout_instruction"],
        },
        context,
        stage1,
        turn_id,
    )


def is_retryable_json_error(exc: BaseException) -> bool:
    """Return whether an exception came from strict JSON parsing/decoding."""

    return isinstance(exc, json.JSONDecodeError)


def is_retryable_stage1_partition_error(exc: BaseException) -> bool:
    """Return whether Stage 1 failed only the exact element-partition invariant."""

    if not isinstance(exc, PipelineValidationError):
        return False
    return str(exc).startswith(
        (
            "stage1 groups must exactly partition all context elements",
            "groups must exactly partition all context elements",
        )
    )


def classify_stage1_repair_error(exc: BaseException) -> str | None:
    """Classify only invariants supported by constrained Stage 1 repair schemas."""

    if not isinstance(exc, PipelineValidationError):
        return None
    reason = str(exc)
    if reason.startswith(
        (
            "stage1 groups must exactly partition all context elements",
            "groups must exactly partition all context elements",
            "stage1 group elements must be a unique non-empty integer list",
        )
    ):
        return "membership"
    if reason.startswith("stage1 must contain at most one background block"):
        return "roles"
    return None


def validate_stage1_membership_repair_output(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    """Validate an exact-key model-selected element-to-group assignment."""

    if set(response) != {"element_to_group"}:
        raise PipelineValidationError(
            "stage1 membership repair top-level key must be exactly element_to_group"
        )
    raw_mapping = response["element_to_group"]
    if not isinstance(raw_mapping, Mapping):
        raise PipelineValidationError(
            "stage1 membership repair mapping must be an object"
        )
    expected_keys = {str(element_id) for element_id in _elements_by_id(context)}
    if set(raw_mapping) != expected_keys:
        missing = sorted(expected_keys - set(raw_mapping), key=int)
        unexpected = sorted(set(raw_mapping) - expected_keys)
        raise PipelineValidationError(
            "stage1 membership repair must contain exactly one key per context element; "
            f"missing keys {missing}; unexpected keys {unexpected}"
        )
    group_ids = set(_stage1_repair_candidate_group_ids(invalid_stage1))
    normalized: dict[str, int] = {}
    for element_key in sorted(expected_keys, key=int):
        group_id = raw_mapping[element_key]
        if type(group_id) is not int:
            raise PipelineValidationError(
                "stage1 membership repair group assignments must be integers"
            )
        if group_id not in group_ids:
            raise PipelineValidationError(
                f"stage1 membership repair references unknown group {group_id}"
            )
        normalized[element_key] = group_id
    return {"element_to_group": normalized}


def apply_stage1_membership_repair(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply only the model's explicit mapping and preserve all other Stage 1 fields.

    This function does not choose membership heuristically. It clears the invalid
    arrays, materializes the model's exact-key mapping in ascending element-ID order,
    then deletes groups the model left unselected. Remaining group IDs and execution
    order references are deterministically reindexed in their original relative order.
    Callers must run the complete Stage 1 validator afterward because a second targeted
    repair (for example roles) may still be required.
    """

    repaired = validate_stage1_membership_repair_output(
        response, context, invalid_stage1
    )
    groups = _stage1_repair_candidate_groups(invalid_stage1)
    members_by_group: dict[int, list[int]] = {
        int(group["group_id"]): [] for group in groups
    }
    for element_key, group_id in repaired["element_to_group"].items():
        members_by_group[group_id].append(int(element_key))
    kept_group_ids = [
        int(group["group_id"])
        for group in groups
        if members_by_group[int(group["group_id"])]
    ]
    old_to_new = {
        old_group_id: new_group_id
        for new_group_id, old_group_id in enumerate(kept_group_ids)
    }
    materialized_groups = [
        {
            "group_id": old_to_new[int(group["group_id"])],
            "role": group["role"],
            "elements": members_by_group[int(group["group_id"])],
            "grouping_reason": group["grouping_reason"],
        }
        for group in groups
        if int(group["group_id"]) in old_to_new
    ]
    raw_execution_order = invalid_stage1.get("execution_order")
    materialized_order: Any = raw_execution_order
    if isinstance(raw_execution_order, list):
        materialized_order = []
        for entry in raw_execution_order:
            if not isinstance(entry, Mapping) or type(entry.get("group_id")) is not int:
                materialized_order.append(entry)
                continue
            old_group_id = int(entry["group_id"])
            if old_group_id not in old_to_new:
                continue
            materialized_entry = dict(entry)
            materialized_entry["group_id"] = old_to_new[old_group_id]
            materialized_order.append(materialized_entry)
    return {
        "groups": materialized_groups,
        "execution_order": materialized_order,
    }


def materialize_stage1_membership_repair(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply a membership repair and require a fully valid Stage 1 result."""

    return validate_stage1_output(
        apply_stage1_membership_repair(response, context, invalid_stage1), context
    )


def validate_stage1_role_repair_output(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    """Validate an exact-key model-selected role for every existing group."""

    _elements_by_id(context)
    if set(response) != {"group_roles"}:
        raise PipelineValidationError(
            "stage1 role repair top-level key must be exactly group_roles"
        )
    raw_roles = response["group_roles"]
    if not isinstance(raw_roles, Mapping):
        raise PipelineValidationError(
            "stage1 role repair group_roles must be an object"
        )
    group_ids = _stage1_repair_candidate_group_ids(invalid_stage1)
    expected_keys = {str(group_id) for group_id in group_ids}
    if set(raw_roles) != expected_keys:
        missing = sorted(expected_keys - set(raw_roles), key=int)
        unexpected = sorted(set(raw_roles) - expected_keys)
        raise PipelineValidationError(
            "stage1 role repair must contain exactly one key per group; "
            f"missing keys {missing}; unexpected keys {unexpected}"
        )
    normalized: dict[str, str] = {}
    for group_key in sorted(expected_keys, key=int):
        role = raw_roles[group_key]
        if role not in TWO_STAGE_ROLES:
            raise PipelineValidationError(
                "stage1 role repair role is outside the closed set"
            )
        normalized[group_key] = str(role)
    background_count = sum(role == "background block" for role in normalized.values())
    if background_count != 1:
        raise PipelineValidationError(
            "stage1 role repair must select exactly one background block; "
            f"found {background_count}"
        )
    return {"group_roles": normalized}


def apply_stage1_role_repair(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply only the model-selected exact-key group-role mapping."""

    repaired = validate_stage1_role_repair_output(response, context, invalid_stage1)
    groups = _stage1_repair_candidate_groups(invalid_stage1)
    materialized_groups = [
        {
            "group_id": int(group["group_id"]),
            "role": repaired["group_roles"][str(group["group_id"])],
            "elements": list(group["elements"]),
            "grouping_reason": group["grouping_reason"],
        }
        for group in groups
    ]
    return {
        "groups": materialized_groups,
        "execution_order": invalid_stage1.get("execution_order"),
    }


def materialize_stage1_role_repair(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    invalid_stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply a role repair and require a fully valid Stage 1 result."""

    return validate_stage1_output(
        apply_stage1_role_repair(response, context, invalid_stage1), context
    )


def build_stage1_prompt_request(
    context: Mapping[str, Any],
    gt_image_path: str | Path,
    prompt_path: str | Path | None = None,
) -> PromptRequest:
    """Render Stage 1 prompt with GT and source assets in prompt order."""

    template = _read_template(prompt_path, _STAGE1_PROMPT)
    substitutions = _common_substitutions(context, interleave_images=True)
    substitutions["gt_image"] = "<image>"
    prompt = _substitute(template, substitutions)
    image_paths = [str(Path(gt_image_path))]
    for element in _ordered_elements(context):
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def build_stage1_refine_prompt_request(
    context: Mapping[str, Any],
    gt_image_path: str | Path,
    current_stage1: Mapping[str, Any],
    prompt_path: str | Path | None = None,
) -> PromptRequest:
    """Render reason-only Stage1 refinement with the fixed reviewed structure."""

    validated_stage1 = validate_stage1_output(current_stage1, context)
    template = _read_template(prompt_path, _STAGE1_REFINE_PROMPT)
    substitutions = _common_substitutions(context, interleave_images=True)
    substitutions.update(
        gt_image="<image>",
        current_stage1=json.dumps(validated_stage1, ensure_ascii=False, indent=2),
    )
    prompt = _substitute(template, substitutions)
    image_paths = [str(Path(gt_image_path))]
    for element in _ordered_elements(context):
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def validate_stage1_reason_refinement(
    baseline: Mapping[str, Any],
    proposed: Mapping[str, Any],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    """Accept a Stage1 result only when reasons are its sole mutable fields."""

    baseline_validated = validate_stage1_output(baseline, context)
    proposed_validated = validate_stage1_output(proposed, context)
    baseline_groups = [
        {
            "group_id": group["group_id"],
            "role": group["role"],
            "elements": group["elements"],
        }
        for group in baseline_validated["groups"]
    ]
    proposed_groups = [
        {
            "group_id": group["group_id"],
            "role": group["role"],
            "elements": group["elements"],
        }
        for group in proposed_validated["groups"]
    ]
    if proposed_groups != baseline_groups:
        raise PipelineValidationError(
            "Stage1 reason refinement cannot change group order, IDs, roles, or membership"
        )
    if [entry["group_id"] for entry in proposed_validated["execution_order"]] != [
        entry["group_id"] for entry in baseline_validated["execution_order"]
    ]:
        raise PipelineValidationError(
            "Stage1 reason refinement cannot change execution order"
        )
    reasons = [group["grouping_reason"] for group in proposed_validated["groups"]]
    reasons.extend(
        entry["execution_reason"] for entry in proposed_validated["execution_order"]
    )
    forbidden = re.compile(
        r"\b(?:GT|oracle|risk grades?|rulebase|manual review|occlusion checks?)\b",
        re.I,
    )
    for reason in reasons:
        if forbidden.search(reason) or any(
            pattern.search(reason) for pattern in _COORDINATE_PATTERNS
        ):
            raise PipelineValidationError(
                "Stage1 refined reasons cannot expose geometry or review-process evidence"
            )
    prior_group_ids: set[int] = set()
    for entry in proposed_validated["execution_order"]:
        referenced = {
            int(value) for value in _GROUP_REF.findall(entry["execution_reason"])
        }
        if not referenced.issubset(prior_group_ids):
            raise PipelineValidationError(
                "Stage1 refined execution reasons may reference only previously rendered groups"
            )
        prior_group_ids.add(int(entry["group_id"]))
    return proposed_validated


def build_stage1_membership_repair_prompt_request(
    context: Mapping[str, Any],
    gt_image_path: str | Path,
    invalid_stage1: Mapping[str, Any],
    validation_error: str,
    prompt_path: str | Path | None = None,
) -> PromptRequest:
    """Render the targeted membership-repair prompt with the original visual evidence."""

    return _build_stage1_repair_prompt_request(
        context=context,
        gt_image_path=gt_image_path,
        invalid_stage1=invalid_stage1,
        validation_error=validation_error,
        prompt_path=prompt_path,
        default_prompt_name=_STAGE1_MEMBERSHIP_REPAIR_PROMPT,
    )


def build_stage1_role_repair_prompt_request(
    context: Mapping[str, Any],
    gt_image_path: str | Path,
    invalid_stage1: Mapping[str, Any],
    validation_error: str,
    prompt_path: str | Path | None = None,
) -> PromptRequest:
    """Render the targeted role-repair prompt with the original visual evidence."""

    return _build_stage1_repair_prompt_request(
        context=context,
        gt_image_path=gt_image_path,
        invalid_stage1=invalid_stage1,
        validation_error=validation_error,
        prompt_path=prompt_path,
        default_prompt_name=_STAGE1_ROLE_REPAIR_PROMPT,
    )


def build_stage2_prompt_request(
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    cumulative_render_paths: Sequence[str | Path],
    prompt_path: str | Path | None = None,
    predictor_controls: Mapping[str, Any] | None = None,
) -> PromptRequest:
    """Render Stage 2 prompt and attach cumulative renders first, then source assets."""

    validated_stage1 = validate_stage1_output(stage1, context)
    expected_render_count = len(validated_stage1["groups"]) + 1
    if len(cumulative_render_paths) != expected_render_count:
        raise PipelineValidationError("stage2 requires exactly N+1 cumulative renders")
    template = _read_template(prompt_path, _STAGE2_SINGLETURN_BENCHMARK_PROMPT)
    substitutions = _common_substitutions(context)
    substitutions.update(
        oracle_decomposition=json.dumps(validated_stage1, ensure_ascii=False, indent=2),
        predictor_controls=_format_predictor_controls(predictor_controls),
    )
    prompt = _substitute(template, substitutions)
    image_paths = [str(Path(path)) for path in cumulative_render_paths]
    for element in _ordered_elements(context):
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def build_stage2_turn_prompt_request(
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    cumulative_render_paths: Sequence[str | Path],
    turn_id: int,
    prompt_path: str | Path | None = None,
    delta_prompt_path: str | Path | None = None,
) -> PromptRequest:
    """Render one Stage 2 turn with adjacent renders and turn-scoped assets.

    Turn 0 receives the complete element inventory so the model can establish
    document-wide semantic context. Later turns receive only their current group.
    Stage 1 grouping metadata remains causally scoped in every turn.
    """

    validated_stage1, group, execution_entry = _stage2_turn_context(
        context, stage1, turn_id
    )
    expected_render_count = len(validated_stage1["groups"]) + 1
    if len(cumulative_render_paths) != expected_render_count:
        raise PipelineValidationError("stage2 requires exactly N+1 cumulative renders")
    template = (
        _read_template(prompt_path, _STAGE2_PROMPT)
        if turn_id == 0
        else _read_template(delta_prompt_path, _STAGE2_TURN_DELTA_PROMPT)
    )
    substitutions = _common_substitutions(context)
    elements_by_id = _elements_by_id(context)
    all_element_ids = sorted(elements_by_id)
    current_element_ids = [int(element_id) for element_id in group["elements"]]
    attached_element_ids = all_element_ids if turn_id == 0 else current_element_ids
    current_group_for_prompt = dict(group)
    current_group_for_prompt["grouping_reason"] = _qualitative_reason_for_prompt(
        str(group["grouping_reason"])
    )
    substitutions.update(
        turn_id=str(turn_id),
        current_group=json.dumps(
            current_group_for_prompt, ensure_ascii=False, indent=2
        ),
        current_execution_reason=json.dumps(
            _qualitative_reason_for_prompt(str(execution_entry["execution_reason"])),
            ensure_ascii=False,
        ),
        current_render_image=_CURRENT_RENDER_MARKER,
        next_state_render_image=_NEXT_STATE_RENDER_MARKER,
        all_element_lines="\n".join(
            _element_lines_for_ids(
                context,
                all_element_ids,
                attached_element_ids=all_element_ids,
            )
        ),
        element_lines="\n".join(
            _element_lines_for_ids(
                context,
                current_element_ids,
                attached_element_ids=attached_element_ids,
            )
        ),
    )
    prompt = _substitute(template, substitutions)
    image_paths = [
        str(Path(cumulative_render_paths[turn_id])),
        str(Path(cumulative_render_paths[turn_id + 1])),
    ]
    for element_id in attached_element_ids:
        element = elements_by_id[int(element_id)]
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def build_stage2_turnby_prompt_request(
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    gt_image_path: str | Path,
    cumulative_render_paths: Sequence[str | Path],
    turn_id: int,
    prompt_path: str | Path,
) -> PromptRequest:
    """Render one independent ``STAGE2_turnby`` request.

    The request carries only the current group's source elements.  Previous groups
    and elements are textual context derived from Stage1 execution order, while GT,
    current state, next state, and current-group image assets are interleaved using
    the same ``<image>`` placeholder convention as Stage1.
    """

    validated_stage1, group, execution_entry = _stage2_turn_context(
        context, stage1, turn_id
    )
    expected_render_count = len(validated_stage1["groups"]) + 1
    if len(cumulative_render_paths) != expected_render_count:
        raise PipelineValidationError("stage2 requires exactly N+1 cumulative renders")
    groups_by_id = {
        int(candidate["group_id"]): candidate
        for candidate in validated_stage1["groups"]
    }
    execution_order = validated_stage1["execution_order"]
    previous_groups: list[dict[str, Any]] = []
    previous_element_ids: list[int] = []
    for prior in execution_order[:turn_id]:
        prior_group = groups_by_id[int(prior["group_id"])]
        previous_groups.append(
            {
                **prior_group,
                "execution_reason": prior["execution_reason"],
            }
        )
        previous_element_ids.extend(int(value) for value in prior_group["elements"])

    current_element_ids = [int(value) for value in group["elements"]]
    substitutions = _common_substitutions(context)
    substitutions.update(
        gt_image="<image>",
        current_render_image="<image>",
        next_state_render_image="<image>",
        previous_groups=(
            json.dumps(previous_groups, ensure_ascii=False, indent=2)
            if previous_groups
            else "None."
        ),
        previous_element_lines=(
            "\n".join(
                _element_lines_for_stage2_turnby(
                    context, previous_element_ids, attach_images=False
                )
            )
            if previous_element_ids
            else "None."
        ),
        current_group=json.dumps(group, ensure_ascii=False, indent=2),
        current_execution_reason=json.dumps(
            _qualitative_reason_for_prompt(str(execution_entry["execution_reason"])),
            ensure_ascii=False,
        ),
        current_element_lines="\n".join(
            _element_lines_for_stage2_turnby(
                context, current_element_ids, attach_images=True
            )
        ),
    )
    prompt = _substitute(_read_template(prompt_path, _STAGE2_PROMPT), substitutions)
    image_paths = [
        str(Path(gt_image_path)),
        str(Path(cumulative_render_paths[turn_id])),
        str(Path(cumulative_render_paths[turn_id + 1])),
    ]
    elements_by_id = _elements_by_id(context)
    for element_id in current_element_ids:
        element = elements_by_id[element_id]
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    if prompt.count("<image>") != len(image_paths):
        raise PipelineValidationError(
            "stage2 turnby image placeholder count does not match image paths"
        )
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def _qualitative_reason_for_prompt(reason: str) -> str:
    """Remove schema/coordinate jargon from fixed Stage1 prose shown to Stage2.

    Stage1 reasons are semantically fixed, but older artifacts may contain technical
    coordinate vocabulary that Stage2 is forbidden to repeat. This prompt-only
    paraphrase preserves the reason while removing that contradictory lexical cue.
    """

    replacements = (
        (re.compile(r"\bbounding box(?:es)?\b", re.I), "placement areas"),
        (re.compile(r"\bbbox(?:es)?\b", re.I), "placement areas"),
        (re.compile(r"\bcoordinates?\b", re.I), "placement details"),
        (re.compile(r"\bpos_\d+\b", re.I), "qualitative placement"),
    )
    result = reason
    for pattern, replacement in replacements:
        result = pattern.sub(replacement, result)
    return result


def stage2_turn_model_response(turn: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a validated materialized turn to the model-facing turn_plan JSON."""

    return {
        "turn_plan": {
            "group_id": turn["group_id"],
            "role": turn["role"],
            "elements": list(turn["elements"]),
            "rationale": dict(turn["rationale"]),
            "layout_instruction": turn["layout_instruction"],
        }
    }


def stage2_turn_assistant_text(turn: Mapping[str, Any]) -> str:
    """Return canonical compact-history assistant JSON text for a validated turn."""

    return json.dumps(
        stage2_turn_model_response(turn),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_stage2_conversation_user_message(
    *, turn_id: int, request: PromptRequest
) -> dict[str, Any]:
    """Build one durable text-first user message with stable local image paths."""

    return {
        "role": "user",
        "turn_id": turn_id,
        "content": [{"type": "text", "text": request.prompt}],
        "image_paths": [str(Path(path)) for path in request.image_paths],
    }


def build_stage2_conversation_assistant_message(
    *, turn_id: int, turn: Mapping[str, Any]
) -> dict[str, Any]:
    """Build one durable assistant message from a validated materialized turn."""

    text = stage2_turn_assistant_text(turn)
    return {
        "role": "assistant",
        "turn_id": turn_id,
        "content": [{"type": "text", "text": text}],
        "turn_plan": stage2_turn_model_response(turn)["turn_plan"],
        "validated_turn": dict(turn),
    }


def build_stage2_conversation(
    *,
    sample_id: str,
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]] = (),
    prompt_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and validate a canonical Stage 2 compact-history conversation."""

    validated_stage1 = validate_stage1_output(stage1, context)
    conversation: dict[str, Any] = {
        "format_version": STAGE2_CONVERSATION_FORMAT_VERSION,
        "request_mode": STAGE2_COMPACT_HISTORY_REQUEST_MODE,
        "sample_id": str(sample_id),
        "execution_order": [
            int(entry["group_id"]) for entry in validated_stage1["execution_order"]
        ],
        "messages": [dict(message) for message in messages],
    }
    if prompt_identity is not None:
        conversation["prompt_identity"] = dict(prompt_identity)
    return validate_stage2_conversation(conversation, context, validated_stage1)


def append_stage2_conversation_turn(
    conversation: Mapping[str, Any],
    *,
    user_message: Mapping[str, Any],
    assistant_turn: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Append one validated user/assistant turn pair to a conversation."""

    messages = [dict(message) for message in conversation.get("messages", [])]
    turn_id = len(messages) // 2
    messages.append(dict(user_message))
    messages.append(
        build_stage2_conversation_assistant_message(
            turn_id=turn_id, turn=assistant_turn
        )
    )
    updated = dict(conversation)
    updated["messages"] = messages
    return validate_stage2_conversation(updated, context, stage1)


def validate_stage2_conversation(
    conversation: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate canonical compact-history conversation structure and turns."""

    validated_stage1 = validate_stage1_output(stage1, context)
    required = {
        "format_version",
        "request_mode",
        "sample_id",
        "execution_order",
        "messages",
    }
    allowed = required | {"prompt_identity"}
    if set(conversation) - allowed or not required.issubset(conversation):
        raise PipelineValidationError(
            "stage2 conversation keys do not match the schema"
        )
    if conversation["format_version"] != STAGE2_CONVERSATION_FORMAT_VERSION:
        raise PipelineValidationError(
            "stage2 conversation format_version is unsupported"
        )
    if conversation["request_mode"] != STAGE2_COMPACT_HISTORY_REQUEST_MODE:
        raise PipelineValidationError(
            "stage2 conversation request_mode must be compact_history"
        )
    if not isinstance(conversation["sample_id"], str) or not conversation["sample_id"]:
        raise PipelineValidationError(
            "stage2 conversation sample_id must be a non-empty string"
        )
    expected_order = [
        int(entry["group_id"]) for entry in validated_stage1["execution_order"]
    ]
    if conversation["execution_order"] != expected_order:
        raise PipelineValidationError(
            "stage2 conversation execution_order does not match Stage1"
        )
    messages = conversation["messages"]
    if not isinstance(messages, list) or len(messages) % 2 != 0:
        raise PipelineValidationError(
            "stage2 conversation messages must be complete user/assistant pairs"
        )
    if len(messages) // 2 > len(expected_order):
        raise PipelineValidationError("stage2 conversation has more turns than Stage1")
    validated_messages: list[dict[str, Any]] = []
    for index, raw_message in enumerate(messages):
        if not isinstance(raw_message, Mapping):
            raise PipelineValidationError(
                "stage2 conversation message must be an object"
            )
        turn_id = index // 2
        expected_role = "user" if index % 2 == 0 else "assistant"
        if (
            raw_message.get("role") != expected_role
            or raw_message.get("turn_id") != turn_id
        ):
            raise PipelineValidationError(
                "stage2 conversation message order or turn_id is invalid"
            )
        content = raw_message.get("content")
        if not isinstance(content, list) or len(content) != 1:
            raise PipelineValidationError(
                "stage2 conversation content must contain one text part"
            )
        text_part = content[0]
        if (
            not isinstance(text_part, Mapping)
            or text_part.get("type") != "text"
            or not isinstance(text_part.get("text"), str)
            or not text_part.get("text", "").strip()
        ):
            raise PipelineValidationError(
                "stage2 conversation content must be text-first"
            )
        if expected_role == "user":
            image_paths = raw_message.get("image_paths")
            if not isinstance(image_paths, list) or not all(
                isinstance(path, str) and path for path in image_paths
            ):
                raise PipelineValidationError(
                    "stage2 conversation user image_paths must be stable path strings"
                )
            validated_messages.append(
                {
                    "role": "user",
                    "turn_id": turn_id,
                    "content": [{"type": "text", "text": text_part["text"]}],
                    "image_paths": list(image_paths),
                }
            )
        else:
            parsed = parse_strict_json(text_part["text"])
            materialized = materialize_stage2_turn_output(
                parsed, context, validated_stage1, turn_id
            )
            if "validated_turn" in raw_message:
                stored = validate_stage2_turn_output(
                    raw_message["validated_turn"], context, validated_stage1, turn_id
                )
                if stored != materialized:
                    raise PipelineValidationError(
                        "stage2 conversation assistant validated_turn does not match text"
                    )
            if (
                "turn_plan" in raw_message
                and raw_message["turn_plan"] != parsed["turn_plan"]
            ):
                raise PipelineValidationError(
                    "stage2 conversation assistant turn_plan does not match text"
                )
            validated_messages.append(
                build_stage2_conversation_assistant_message(
                    turn_id=turn_id, turn=materialized
                )
            )
    validated = {
        key: conversation[key]
        for key in ("format_version", "request_mode", "sample_id", "execution_order")
    }
    if "prompt_identity" in conversation:
        if not isinstance(conversation["prompt_identity"], Mapping):
            raise PipelineValidationError(
                "stage2 conversation prompt_identity must be an object"
            )
        validated["prompt_identity"] = dict(conversation["prompt_identity"])
    validated["messages"] = validated_messages
    return validated


def stage2_conversation_turns(conversation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return validated materialized assistant turns stored in a conversation."""

    turns: list[dict[str, Any]] = []
    for message in conversation.get("messages", []):
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            turn = message.get("validated_turn")
            if isinstance(turn, Mapping):
                turns.append(dict(turn))
    return turns


def validate_stage2_conversation_artifacts(
    conversation: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    *,
    sample_id: str,
    durable_turns: Sequence[Mapping[str, Any]] | None = None,
    final_stage2: Mapping[str, Any] | None = None,
    expected_prompt_identity: Mapping[str, Any] | None = None,
    allow_conversation_prefix: bool = False,
) -> dict[str, Any]:
    """Cross-validate conversation history against durable Stage 2 artifacts."""

    validated_conversation = validate_stage2_conversation(conversation, context, stage1)
    if validated_conversation["sample_id"] != sample_id:
        raise PipelineValidationError(
            "stage2 conversation sample_id does not match the current sample"
        )
    if expected_prompt_identity is not None and validated_conversation.get(
        "prompt_identity"
    ) != dict(expected_prompt_identity):
        raise PipelineValidationError(
            "stage2 conversation prompt_identity does not match the current run"
        )
    conversation_turns = stage2_conversation_turns(validated_conversation)
    if durable_turns is not None:
        validated_durable_turns = [
            validate_stage2_turn_output(turn, context, stage1, turn_id)
            for turn_id, turn in enumerate(durable_turns)
        ]
        expected_turns = (
            validated_durable_turns[: len(conversation_turns)]
            if allow_conversation_prefix
            else validated_durable_turns
        )
        if conversation_turns != expected_turns:
            raise PipelineValidationError(
                "stage2 conversation does not match durable turn checkpoints"
            )
    if final_stage2 is not None:
        validated_final = validate_stage2_output(final_stage2, context, stage1)
        if conversation_turns != validated_final["turn_plans"]:
            raise PipelineValidationError(
                "stage2 conversation does not match the final Stage2 artifact"
            )
    return validated_conversation


def build_stage2_provider_messages_from_conversation(
    conversation: Mapping[str, Any],
    *,
    current_turn_id: int,
    image_url_builder=None,
) -> list[dict[str, Any]]:
    """Serialize compact history for a provider, hydrating only current-turn images.

    Earlier user messages retain only their text part; assistant JSON text remains in
    history. The canonical conversation object is not mutated.
    """

    provider_messages: list[dict[str, Any]] = []
    for raw_message in conversation.get("messages", []):
        if not isinstance(raw_message, Mapping):
            raise PipelineValidationError("stage2 provider message must be an object")
        role = raw_message.get("role")
        turn_id = raw_message.get("turn_id")
        content = raw_message.get("content")
        if role not in {"user", "assistant"} or type(turn_id) is not int:
            raise PipelineValidationError(
                "stage2 provider message role or turn_id is invalid"
            )
        if (
            not isinstance(content, list)
            or len(content) != 1
            or content[0].get("type") != "text"
        ):
            raise PipelineValidationError(
                "stage2 provider messages require canonical text content"
            )
        text = content[0].get("text")
        if not isinstance(text, str):
            raise PipelineValidationError("stage2 provider message text is invalid")
        if role == "assistant":
            provider_messages.append({"role": "assistant", "content": text})
            continue
        if turn_id != current_turn_id:
            historical_text = _SOURCE_IMAGE_MARKER.sub(
                "",
                text.replace(_CURRENT_RENDER_MARKER, "").replace(
                    _NEXT_STATE_RENDER_MARKER, ""
                ),
            )
            provider_messages.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": historical_text}],
                }
            )
            continue
        image_paths = list(raw_message.get("image_paths", []))
        has_current = _CURRENT_RENDER_MARKER in text
        has_next = _NEXT_STATE_RENDER_MARKER in text
        if has_current != has_next:
            raise PipelineValidationError(
                "stage2 prompt must contain both render image markers or neither"
            )
        if has_current:
            if len(image_paths) < 2:
                raise PipelineValidationError(
                    "stage2 marked prompt requires current and next-state images"
                )
            marker_paths = {
                _CURRENT_RENDER_MARKER: image_paths[0],
                _NEXT_STATE_RENDER_MARKER: image_paths[1],
            }
            for match in _SOURCE_IMAGE_MARKER.finditer(text):
                path_index = int(match.group(1)) + 2
                if path_index >= len(image_paths):
                    raise PipelineValidationError(
                        "stage2 source image marker exceeds attached images"
                    )
                marker_paths[match.group(0)] = image_paths[path_index]
            marker_pattern = re.compile(
                "(" + "|".join(re.escape(marker) for marker in marker_paths) + ")"
            )
            provider_content = []
            for part in marker_pattern.split(text):
                if not part:
                    continue
                if part not in marker_paths:
                    provider_content.append({"type": "text", "text": part})
                    continue
                path = marker_paths[part]
                url = image_url_builder(path) if image_url_builder else str(path)
                provider_content.append(
                    {"type": "image_url", "image_url": {"url": url}}
                )
            remaining_image_paths = []
        else:
            provider_content = [{"type": "text", "text": text}]
            remaining_image_paths = image_paths
        for image_path in remaining_image_paths:
            url = (
                image_url_builder(image_path) if image_url_builder else str(image_path)
            )
            provider_content.append({"type": "image_url", "image_url": {"url": url}})
        provider_messages.append({"role": "user", "content": provider_content})
    return provider_messages


def validate_stage1_output(
    response: Mapping[str, Any], context: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate Stage 1 grouping-only output without repairing malformed data."""

    if set(response) != {"groups", "execution_order"}:
        raise PipelineValidationError(
            "stage1 top-level keys must be exactly groups and execution_order"
        )
    groups = response["groups"]
    if not isinstance(groups, list) or not groups:
        raise PipelineValidationError("stage1 groups must be a non-empty list")
    expected_element_ids = set(_elements_by_id(context))
    seen_elements: list[int] = []
    validated_groups: list[dict[str, Any]] = []
    for expected_group_id, group in enumerate(groups):
        if not isinstance(group, Mapping) or set(group) != {
            "group_id",
            "role",
            "elements",
            "grouping_reason",
        }:
            raise PipelineValidationError("stage1 group keys do not match the schema")
        if type(group["group_id"]) is not int or group["group_id"] != expected_group_id:
            raise PipelineValidationError(
                "stage1 group_id must be contiguous in list order"
            )
        if group["role"] not in TWO_STAGE_ROLES:
            raise PipelineValidationError("stage1 group role is outside the closed set")
        members = _validate_member_list(group["elements"], "stage1 group elements")
        if members != sorted(members):
            raise PipelineValidationError(
                "stage1 group elements must be in ascending numerical order"
            )
        reason = group["grouping_reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise PipelineValidationError(
                "stage1 grouping_reason must be a non-empty string"
            )
        seen_elements.extend(members)
        validated_groups.append(
            {
                "group_id": group["group_id"],
                "role": group["role"],
                "elements": members,
                "grouping_reason": reason,
            }
        )
    element_counts = Counter(seen_elements)
    if (
        len(seen_elements) != len(element_counts)
        or set(seen_elements) != expected_element_ids
    ):
        missing = sorted(expected_element_ids - set(element_counts))
        duplicates = sorted(
            element_id for element_id, count in element_counts.items() if count > 1
        )
        unexpected = sorted(set(element_counts) - expected_element_ids)
        raise PipelineValidationError(
            "stage1 groups must exactly partition all context elements; "
            f"missing element IDs {missing}; duplicate element IDs {duplicates}; "
            f"unexpected element IDs {unexpected}"
        )
    background_count = sum(
        group["role"] == "background block" for group in validated_groups
    )
    if background_count > 1:
        raise PipelineValidationError(
            f"stage1 must contain at most one background block; found {background_count}"
        )

    execution_order = response["execution_order"]
    if not isinstance(execution_order, list) or len(execution_order) != len(
        validated_groups
    ):
        raise PipelineValidationError(
            "stage1 execution_order must contain one entry per group"
        )
    seen_groups: list[int] = []
    validated_order: list[dict[str, Any]] = []
    for entry in execution_order:
        if not isinstance(entry, Mapping) or set(entry) != {
            "group_id",
            "execution_reason",
        }:
            raise PipelineValidationError(
                "stage1 execution_order entry keys do not match the schema"
            )
        if type(entry["group_id"]) is not int:
            raise PipelineValidationError(
                "stage1 execution_order group_id must be an integer"
            )
        if entry["group_id"] < 0 or entry["group_id"] >= len(validated_groups):
            raise PipelineValidationError(
                "stage1 execution_order references an unknown group"
            )
        if (
            not isinstance(entry["execution_reason"], str)
            or not entry["execution_reason"].strip()
        ):
            raise PipelineValidationError(
                "stage1 execution_reason must be a non-empty string"
            )
        seen_groups.append(entry["group_id"])
        validated_order.append(
            {
                "group_id": entry["group_id"],
                "execution_reason": entry["execution_reason"],
            }
        )
    if len(seen_groups) != len(set(seen_groups)) or set(seen_groups) != set(
        range(len(validated_groups))
    ):
        raise PipelineValidationError(
            "stage1 execution_order must cover every group exactly once"
        )
    return {"groups": validated_groups, "execution_order": validated_order}


def validate_stage2_output(
    response: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate Stage 2 turn plans against Stage 1 order, roles, members, and causality."""

    validated_stage1 = validate_stage1_output(stage1, context)
    if set(response) != {"turn_plans"}:
        raise PipelineValidationError("stage2 top-level key must be exactly turn_plans")
    turns = response["turn_plans"]
    if not isinstance(turns, list) or len(turns) != len(validated_stage1["groups"]):
        raise PipelineValidationError(
            "stage2 must contain exactly one turn per stage1 group"
        )
    execution_ids = [
        int(item["group_id"]) for item in validated_stage1["execution_order"]
    ]
    seen_groups: list[int] = []
    validated_turns: list[dict[str, Any]] = []
    for turn_id, turn in enumerate(turns):
        validated_turn = _validate_stage2_turn_record(
            turn, context, validated_stage1, turn_id
        )
        seen_groups.append(validated_turn["group_id"])
        validated_turns.append(validated_turn)
    if len(seen_groups) != len(set(seen_groups)) or set(seen_groups) != set(
        execution_ids
    ):
        raise PipelineValidationError(
            "stage2 turn_plans must cover every stage1 group exactly once"
        )
    return {"turn_plans": validated_turns}


def validate_stage2_turn_output(
    turn: Mapping[str, Any],
    context: Mapping[str, Any],
    stage1: Mapping[str, Any],
    turn_id: int,
) -> dict[str, Any]:
    """Validate one materialized Stage 2 turn against its causal visibility boundary."""

    validated_stage1 = validate_stage1_output(stage1, context)
    return _validate_stage2_turn_record(turn, context, validated_stage1, turn_id)


def _read_template(path: str | Path | None, default_name: str) -> str:
    if path is None:
        return read_prompt(default_name)
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"prompt file does not exist: {target}")
    return target.read_text(encoding="utf-8")


def _build_stage1_repair_prompt_request(
    *,
    context: Mapping[str, Any],
    gt_image_path: str | Path,
    invalid_stage1: Mapping[str, Any],
    validation_error: str,
    prompt_path: str | Path | None,
    default_prompt_name: str,
) -> PromptRequest:
    template = _read_template(prompt_path, default_prompt_name)
    substitutions = _common_substitutions(context, interleave_images=True)
    substitutions.update(
        validation_error=validation_error,
        element_ids=json.dumps(sorted(_elements_by_id(context))),
        group_ids=json.dumps(_stage1_repair_candidate_group_ids(invalid_stage1)),
        invalid_stage1=json.dumps(invalid_stage1, ensure_ascii=False, indent=2),
        closed_set_roles=json.dumps(list(TWO_STAGE_ROLES), ensure_ascii=False),
    )
    prompt = _substitute(template, substitutions)
    image_paths = [str(Path(gt_image_path))]
    for element in _ordered_elements(context):
        if _element_kind(element) != "text":
            image_paths.append(str(_require_image_path(element)))
    return PromptRequest(prompt=prompt, image_paths=tuple(image_paths))


def _substitute(template: str, values: Mapping[str, str]) -> str:
    try:
        return Template(template).substitute(values)
    except KeyError as exc:
        raise PipelineValidationError(
            f"unresolved prompt placeholder: ${exc.args[0]}"
        ) from exc


def _common_substitutions(
    context: Mapping[str, Any], *, interleave_images: bool = False
) -> dict[str, str]:
    canvas = _require_canvas(context)
    metadata = context.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise PipelineValidationError(
            "context.metadata must be an object when supplied"
        )
    title = _coalesce_text(
        context.get("title"), metadata.get("title"), default="Not provided."
    )
    intention = _coalesce_text(
        context.get("intention"), metadata.get("intention"), default="Not provided."
    )
    return {
        "canvas": json.dumps(canvas, ensure_ascii=False, sort_keys=True),
        "title": title,
        "intention": intention,
        "element_lines": "\n".join(
            _element_lines(context, interleave_images=interleave_images)
        ),
    }


def _stage2_turn_context(
    context: Mapping[str, Any], stage1: Mapping[str, Any], turn_id: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    validated_stage1 = validate_stage1_output(stage1, context)
    execution_order = validated_stage1["execution_order"]
    if type(turn_id) is not int or turn_id < 0 or turn_id >= len(execution_order):
        raise PipelineValidationError("stage2 turn_id is outside execution_order")
    execution_entry = execution_order[turn_id]
    groups_by_id = {
        int(group["group_id"]): group for group in validated_stage1["groups"]
    }
    group = groups_by_id[int(execution_entry["group_id"])]
    return validated_stage1, group, execution_entry


def _coalesce_text(*values: Any, default: str) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def _require_canvas(context: Mapping[str, Any]) -> dict[str, int | float]:
    canvas = context.get("canvas")
    if not isinstance(canvas, Mapping):
        raise PipelineValidationError("context.canvas must be an object")
    for key in ("width", "height"):
        if (
            key not in canvas
            or not isinstance(canvas[key], (int, float))
            or canvas[key] <= 0
        ):
            raise PipelineValidationError(
                "context.canvas must contain positive width and height"
            )
    return {"width": canvas["width"], "height": canvas["height"]}


def _ordered_elements(context: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    elements = context.get("elements")
    if not isinstance(elements, list) or not elements:
        raise PipelineValidationError("context.elements must be a non-empty list")
    indexed: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    for item in elements:
        if not isinstance(item, Mapping) or type(item.get("index")) is not int:
            raise PipelineValidationError(
                "each context element must have an integer index"
            )
        if int(item["index"]) in seen:
            raise PipelineValidationError("context element indices must be unique")
        seen.add(int(item["index"]))
        indexed.append(item)
    return sorted(indexed, key=lambda item: int(item["index"]))


def _elements_by_id(context: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {int(item["index"]): item for item in _ordered_elements(context)}


def _stage1_repair_candidate_groups(
    invalid_stage1: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Validate fields that a targeted repair is required to preserve."""

    if set(invalid_stage1) != {"groups", "execution_order"}:
        raise PipelineValidationError(
            "stage1 targeted repair requires exact groups and execution_order keys"
        )
    groups = invalid_stage1["groups"]
    if not isinstance(groups, list) or not groups:
        raise PipelineValidationError(
            "stage1 targeted repair requires a non-empty groups list"
        )
    candidates: list[dict[str, Any]] = []
    for expected_group_id, group in enumerate(groups):
        if not isinstance(group, Mapping) or set(group) != {
            "group_id",
            "role",
            "elements",
            "grouping_reason",
        }:
            raise PipelineValidationError(
                "stage1 targeted repair requires structurally valid group objects"
            )
        if type(group["group_id"]) is not int or group["group_id"] != expected_group_id:
            raise PipelineValidationError(
                "stage1 targeted repair requires contiguous group IDs"
            )
        if group["role"] not in TWO_STAGE_ROLES:
            raise PipelineValidationError(
                "stage1 targeted repair requires closed-set group roles"
            )
        raw_members = group["elements"]
        members = list(raw_members) if isinstance(raw_members, list) else []
        reason = group["grouping_reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise PipelineValidationError(
                "stage1 targeted repair requires non-empty grouping reasons"
            )
        candidates.append(
            {
                "group_id": group["group_id"],
                "role": group["role"],
                "elements": members,
                "grouping_reason": reason,
            }
        )
    return candidates


def _stage1_repair_candidate_group_ids(
    invalid_stage1: Mapping[str, Any],
) -> list[int]:
    return [
        int(group["group_id"])
        for group in _stage1_repair_candidate_groups(invalid_stage1)
    ]


def _element_kind(element: Mapping[str, Any]) -> str:
    kind = element.get("kind")
    if kind not in {"image", "text"}:
        raise PipelineValidationError(
            "context element kind must be exactly image or text"
        )
    return str(kind)


def _require_image_path(element: Mapping[str, Any]) -> Path:
    value = element.get("image")
    if not isinstance(value, str) or not value:
        raise PipelineValidationError("image element is missing image path")
    return Path(value)


def _format_predictor_controls(value: Mapping[str, Any] | None) -> str:
    if value:
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    return (
        "Use qualitative placement controls for position, size, crop/fit, overlap avoidance, "
        "and z-order/depth relative to already rendered content. Do not use raw coordinates."
    )


def _element_lines(
    context: Mapping[str, Any], *, interleave_images: bool = False
) -> list[str]:
    rows: list[str] = []
    for element in _ordered_elements(context):
        element_id = int(element["index"])
        record: dict[str, Any] = {
            "element_id": element_id,
            "type": _element_kind(element),
            "bbox": element.get("bbox"),
            "order": element.get("order"),
        }
        if _element_kind(element) == "text":
            record["text"] = str(element.get("text") or "")
        else:
            if interleave_images:
                # The runner replaces this marker with the corresponding source
                # image attachment, preserving the element inventory order.
                record["asset"] = "<image>"
            else:
                record["asset"] = str(element.get("image") or "")
        rows.append(f"- {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
    return rows


def _element_lines_for_ids(
    context: Mapping[str, Any],
    element_ids: Sequence[int],
    *,
    attached_element_ids: Sequence[int],
) -> list[str]:
    elements_by_id = _elements_by_id(context)
    rows: list[str] = []
    source_indices: dict[int, int] = {}
    source_index = 0
    for element_id in attached_element_ids:
        element = elements_by_id[int(element_id)]
        if _element_kind(element) != "text":
            source_indices[int(element_id)] = source_index
            source_index += 1
    for element_id in element_ids:
        element = elements_by_id[int(element_id)]
        if _element_kind(element) == "text":
            text = json.dumps(str(element.get("text") or ""), ensure_ascii=False)
            rows.append(f"element {int(element_id)}: kind=text, text={text}")
        else:
            if int(element_id) not in source_indices:
                raise PipelineValidationError(
                    "image element is missing from the attached source image sequence"
                )
            marker = f"<|stage2_source_image_{source_indices[int(element_id)]}|>"
            rows.append(f"element {int(element_id)}: kind=image, asset={marker}")
    return rows


def _element_lines_for_stage2_turnby(
    context: Mapping[str, Any],
    element_ids: Sequence[int],
    *,
    attach_images: bool,
) -> list[str]:
    """Format a strict element subset for the independent turnby prompt."""

    elements_by_id = _elements_by_id(context)
    rows: list[str] = []
    for element_id in element_ids:
        element = elements_by_id[int(element_id)]
        record: dict[str, Any] = {
            "element_id": int(element_id),
            "type": _element_kind(element),
            "bbox": element.get("bbox"),
            "order": element.get("order"),
        }
        if _element_kind(element) == "text":
            record["text"] = str(element.get("text") or "")
        elif attach_images:
            record["asset"] = "<image>"
        else:
            record["asset"] = "already rendered in CURRENT RENDER"
        rows.append(f"- {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
    return rows


def _validate_member_list(value: Any, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(item) is not int for item in value)
        or len(value) != len(set(value))
    ):
        raise PipelineValidationError(
            f"{label} must be a unique non-empty integer list"
        )
    return list(value)


def _validate_rationale(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != _REQUIRED_RATIONALE_KEYS:
        raise PipelineValidationError("stage2 rationale keys do not match the schema")
    rationale: dict[str, str] = {}
    for key in _REQUIRED_RATIONALE_FIELDS:
        field = value[key]
        if not isinstance(field, str) or not field.strip():
            raise PipelineValidationError(
                "stage2 rationale fields must be non-empty strings"
            )
        rationale[key] = field
    return rationale


def _validate_stage2_turn_record(
    turn: Mapping[str, Any],
    context: Mapping[str, Any],
    validated_stage1: Mapping[str, Any],
    turn_id: int,
) -> dict[str, Any]:
    if not isinstance(turn, Mapping) or set(turn) != {
        "turn_id",
        "group_id",
        "role",
        "elements",
        "rationale",
        "layout_instruction",
    }:
        raise PipelineValidationError("stage2 turn keys do not match the schema")
    execution_ids = [
        int(item["group_id"]) for item in validated_stage1["execution_order"]
    ]
    if turn_id < 0 or turn_id >= len(execution_ids):
        raise PipelineValidationError("stage2 turn_id is outside execution_order")
    groups_by_id = {
        int(group["group_id"]): group for group in validated_stage1["groups"]
    }
    expected_group_id = execution_ids[turn_id]
    expected_group = groups_by_id[expected_group_id]
    if type(turn["turn_id"]) is not int or turn["turn_id"] != turn_id:
        raise PipelineValidationError("stage2 turn_id must be contiguous in order")
    if type(turn["group_id"]) is not int or turn["group_id"] != expected_group_id:
        raise PipelineValidationError(
            "stage2 group_id must match stage1 execution_order"
        )
    if turn["role"] != expected_group["role"]:
        raise PipelineValidationError("stage2 role must match stage1 group role")
    members = _validate_member_list(turn["elements"], "stage2 turn elements")
    if members != expected_group["elements"]:
        raise PipelineValidationError(
            f"stage2 turn {turn_id} elements must exactly equal the Stage1 group elements "
            f"{expected_group['elements']}; received {members}"
        )
    rationale = _validate_rationale(turn["rationale"])
    instruction = turn["layout_instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise PipelineValidationError(
            "stage2 layout_instruction must be a non-empty string"
        )
    current_members = set(members)
    future_members = _future_element_ids(groups_by_id, execution_ids, turn_id)
    rendered_elements: set[int] = set()
    for rendered_group_id in execution_ids[:turn_id]:
        rendered_elements.update(
            int(element_id)
            for element_id in groups_by_id[rendered_group_id]["elements"]
        )
    text_fields = [instruction, *rationale.values()]
    _reject_coordinate_leakage(text_fields)
    referenced = _referenced_element_ids(text_fields)
    illegal_future = referenced & future_members
    if illegal_future:
        raise PipelineValidationError(
            f"stage2 turn {turn_id} text references future unplaced element IDs "
            f"{sorted(illegal_future)}"
        )
    illegal_unknown = referenced - rendered_elements - current_members
    if illegal_unknown:
        raise PipelineValidationError(
            f"stage2 turn {turn_id} text references element IDs outside turn-local visibility "
            f"{sorted(illegal_unknown)}"
        )
    _validate_group_references(text_fields, execution_ids, turn_id)
    _require_current_mentions(instruction, members, turn_id)
    return {
        "turn_id": turn["turn_id"],
        "group_id": turn["group_id"],
        "role": turn["role"],
        "elements": members,
        "rationale": rationale,
        "layout_instruction": instruction,
    }


def _future_element_ids(
    groups_by_id: Mapping[int, Mapping[str, Any]],
    execution_ids: Sequence[int],
    turn_id: int,
) -> set[int]:
    future_ids: set[int] = set()
    for group_id in execution_ids[turn_id + 1 :]:
        future_ids.update(
            int(element_id) for element_id in groups_by_id[group_id]["elements"]
        )
    return future_ids


def _reject_coordinate_leakage(text_fields: Iterable[str]) -> None:
    for text in text_fields:
        for pattern in _COORDINATE_PATTERNS:
            if pattern.search(text):
                raise PipelineValidationError(
                    "stage2 text exposes coordinates, bboxes, pixels, or position tokens"
                )


def _referenced_element_ids(text_fields: Iterable[str]) -> set[int]:
    refs: set[int] = set()
    for text in text_fields:
        for match in _ELEMENT_REF.finditer(text):
            refs.update(
                int(element_id) for element_id in re.findall(r"\d+", match.group(1))
            )
    return refs


def _validate_group_references(
    text_fields: Iterable[str], execution_ids: Sequence[int], turn_id: int
) -> None:
    known = set(execution_ids)
    visible = set(execution_ids[: turn_id + 1])
    refs: set[int] = set()
    for text in text_fields:
        refs.update(int(match.group(1)) for match in _GROUP_REF.finditer(text))
    unknown = refs - known
    if unknown:
        raise PipelineValidationError("stage2 text references unknown groups")
    future = refs - visible
    if future:
        raise PipelineValidationError("stage2 text references future unplaced groups")


def _require_current_mentions(
    instruction: str,
    members: Sequence[int],
    turn_id: int,
) -> None:
    refs = _referenced_element_ids([instruction])
    missing = [element_id for element_id in members if element_id not in refs]
    if missing:
        raise PipelineValidationError(
            f"stage2 turn {turn_id} layout_instruction is missing current element IDs {missing}"
        )
