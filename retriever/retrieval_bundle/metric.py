"""Standalone production retrieval metric with no third-party dependencies.

All group regions must be normalized ``(left, top, width, height)`` coordinates.
Counts use ``(word_count, image_element_count)`` order.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias


Region: TypeAlias = Sequence[float] | Mapping[str, float]
MatchingMode: TypeAlias = Literal["exact", "greedy"]


__all__ = [
    "count_words",
    "tokenize_words",
    "greedy_assignment",
    "maximum_assignment",
    "rectangle_iou",
    "retrieval_metric",
]


def tokenize_words(texts: Sequence[str]) -> list[str]:
    r"""Extract case-sensitive Unicode ``\w+`` words, preserving repetitions."""
    return [word for text in texts for word in re.findall(r"\w+", text, flags=re.UNICODE)]


def count_words(texts: Sequence[str]) -> int:
    r"""Count Unicode ``\w+`` tokens across all text-element strings."""
    return len(tokenize_words(texts))


def _xywh(region: Region) -> tuple[float, float, float, float]:
    if isinstance(region, Mapping):
        values = tuple(float(region[key]) for key in ("left", "top", "width", "height"))
    else:
        if len(region) != 4:
            raise ValueError("a region must contain left, top, width, and height")
        values = tuple(float(value) for value in region)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("region coordinates must be finite")
    if values[2] < 0.0 or values[3] < 0.0:
        raise ValueError("region width and height must be non-negative")
    return values  # type: ignore[return-value]


def rectangle_iou(first: Region, second: Region) -> float:
    """Return IoU for two normalized XYWH rectangles."""
    first_left, first_top, first_width, first_height = _xywh(first)
    second_left, second_top, second_width, second_height = _xywh(second)
    intersection_width = max(
        0.0,
        min(first_left + first_width, second_left + second_width)
        - max(first_left, second_left),
    )
    intersection_height = max(
        0.0,
        min(first_top + first_height, second_top + second_height)
        - max(first_top, second_top),
    )
    intersection = intersection_width * intersection_height
    union = first_width * first_height + second_width * second_height - intersection
    return intersection / union if union > 0.0 else 0.0


def maximum_assignment(weights: Any) -> float:
    """Return the exact maximum-weight one-to-one assignment sum."""
    matrix = [list(map(float, row)) for row in weights]
    if not matrix or not matrix[0]:
        return 0.0
    column_count = len(matrix[0])
    if any(len(row) != column_count for row in matrix):
        raise ValueError("assignment weights must form a rectangular matrix")
    if len(matrix) > column_count:
        matrix = [list(column) for column in zip(*matrix)]

    row_count = len(matrix)
    column_count = len(matrix[0])
    row_potential = [0.0] * (row_count + 1)
    column_potential = [0.0] * (column_count + 1)
    matched_row = [0] * (column_count + 1)
    previous_column = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        matched_row[0] = row
        minimum = [math.inf] * (column_count + 1)
        used = [False] * (column_count + 1)
        column0 = 0
        while True:
            used[column0] = True
            row0 = matched_row[column0]
            delta = math.inf
            column1 = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                current = (
                    1.0
                    - matrix[row0 - 1][column - 1]
                    - row_potential[row0]
                    - column_potential[column]
                )
                if current < minimum[column]:
                    minimum[column] = current
                    previous_column[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(column_count + 1):
                if used[column]:
                    row_potential[matched_row[column]] += delta
                    column_potential[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if matched_row[column0] == 0:
                break
        while True:
            column1 = previous_column[column0]
            matched_row[column0] = matched_row[column1]
            column0 = column1
            if column0 == 0:
                break

    return sum(
        matrix[matched_row[column] - 1][column - 1]
        for column in range(1, column_count + 1)
        if matched_row[column]
    )


def greedy_assignment(weights: Any) -> float:
    """Return deterministic greedy one-to-one assignment sum."""
    matrix = [list(map(float, row)) for row in weights]
    if not matrix or not matrix[0]:
        return 0.0
    column_count = len(matrix[0])
    if any(len(row) != column_count for row in matrix):
        raise ValueError("assignment weights must form a rectangular matrix")
    edges = [
        (weight, row_index, column_index)
        for row_index, row in enumerate(matrix)
        for column_index, weight in enumerate(row)
    ]
    edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    used_rows: set[int] = set()
    used_columns: set[int] = set()
    total = 0.0
    for weight, row_index, column_index in edges:
        if row_index in used_rows or column_index in used_columns:
            continue
        used_rows.add(row_index)
        used_columns.add(column_index)
        total += weight
        if len(used_rows) == min(len(matrix), column_count):
            break
    return total


def _assignment_sum(weights: Any, matching: MatchingMode) -> float:
    if matching == "exact":
        return maximum_assignment(weights)
    if matching == "greedy":
        return greedy_assignment(weights)
    raise ValueError("matching must be exact or greedy")


def retrieval_metric(
    query_group_regions: Sequence[Region],
    candidate_group_regions: Sequence[Region],
    *,
    query_group_roles: Sequence[str],
    candidate_group_roles: Sequence[str],
    query_word_image_counts: tuple[int, int],
    candidate_word_image_counts: tuple[int, int],
    query_canvas_aspect: float,
    candidate_canvas_aspect: float,
    matching: MatchingMode = "exact",
) -> dict[str, float]:
    """Calculate the production 0.10/0.45/0.45 retrieval score.

    Group IoU edges are eligible only when the two group roles are identical.
    Count pairs are ``(word_count, image_element_count)``.
    """
    if not query_group_regions or not candidate_group_regions:
        raise ValueError(
            "query and candidate must each contain at least one group region"
        )
    if (
        len(query_group_roles) != len(query_group_regions)
        or len(candidate_group_roles) != len(candidate_group_regions)
        or any(
            not isinstance(role, str) or not role
            for role in (*query_group_roles, *candidate_group_roles)
        )
    ):
        raise ValueError(
            "group roles must be nonempty strings aligned with group regions"
        )
    if (
        len(query_word_image_counts) != 2
        or len(candidate_word_image_counts) != 2
        or any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in (*query_word_image_counts, *candidate_word_image_counts)
        )
    ):
        raise ValueError("counts must be non-negative (word_count, image_count) pairs")
    if (
        not math.isfinite(query_canvas_aspect)
        or not math.isfinite(candidate_canvas_aspect)
        or query_canvas_aspect <= 0.0
        or candidate_canvas_aspect <= 0.0
    ):
        raise ValueError("canvas aspect ratios must be positive finite numbers")

    iou_matrix = [
        [
            (
                rectangle_iou(query, candidate)
                if query_group_roles[i] == candidate_group_roles[j]
                else 0.0
            )
            for j, candidate in enumerate(candidate_group_regions)
        ]
        for i, query in enumerate(query_group_regions)
    ]
    group_iou_score = _assignment_sum(iou_matrix, matching) / max(
        len(query_group_regions), len(candidate_group_regions)
    )

    kind_denominator = max(
        sum(query_word_image_counts), sum(candidate_word_image_counts)
    )
    word_image_count_score = (
        sum(
            min(query_count, candidate_count)
            for query_count, candidate_count in zip(
                query_word_image_counts,
                candidate_word_image_counts,
                strict=True,
            )
        )
        / kind_denominator
        if kind_denominator
        else 0.0
    )

    canvas_aspect_score = min(query_canvas_aspect, candidate_canvas_aspect) / max(
        query_canvas_aspect, candidate_canvas_aspect
    )
    score = (
        0.10 * group_iou_score
        + 0.45 * canvas_aspect_score
        + 0.45 * word_image_count_score
    )
    return {
        "score": score,
        "group_iou_score": group_iou_score,
        "word_image_count_score": word_image_count_score,
        "canvas_aspect_score": canvas_aspect_score,
    }


# Backward-compatible private alias for older imports; prefer maximum_assignment.
_maximum_assignment = maximum_assignment
