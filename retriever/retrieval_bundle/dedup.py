"""Shared text de-duplication and reference-selection helpers.

Production compares word multisets across all supplied text elements. Exact
text-element matching is available only for validating historical artifacts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .metric import tokenize_words


@dataclass(frozen=True)
class TextSimilarityMetrics:
    """Counts are in the chosen comparison unit (words by default)."""

    text_overlap_count: int
    query_text_count: int
    candidate_text_count: int
    text_similarity: float

    @property
    def denominator_max(self) -> int:
        return max(self.query_text_count, self.candidate_text_count)

    @property
    def denominator_min(self) -> int:
        return min(self.query_text_count, self.candidate_text_count)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "text_overlap_count": self.text_overlap_count,
            "query_text_count": self.query_text_count,
            "candidate_text_count": self.candidate_text_count,
            "text_similarity": self.text_similarity,
        }


@dataclass(frozen=True)
class SelectionDecision:
    design_id: str
    accepted: bool
    rank: int | None
    score_order: int
    exclusion_reason: str | None
    duplicate_of_design_id: str | None
    text_comparison_kind: str
    text_compared_design_id: str
    text_metrics: TextSimilarityMetrics


def _validate_denominator_mode(denominator_mode: str) -> None:
    if denominator_mode not in {"max", "min"}:
        raise ValueError("text denominator must be max or min")


def text_overlap_metrics(
    first: Sequence[str],
    second: Sequence[str],
    *,
    denominator_mode: str = "max",
    comparison_unit: Literal["word", "text_element"] = "word",
) -> TextSimilarityMetrics:
    """Return word-overlap diagnostics; legacy element strings require opt-in."""
    _validate_denominator_mode(denominator_mode)
    if comparison_unit == "word":
        first, second = tokenize_words(first), tokenize_words(second)
    elif comparison_unit != "text_element":
        raise ValueError("comparison unit must be word or text_element")
    first_counter = Counter(first)
    second_counter = Counter(second)
    overlap = sum(min(count, second_counter.get(text, 0)) for text, count in first_counter.items())
    denominator = (max if denominator_mode == "max" else min)(len(first), len(second))
    return TextSimilarityMetrics(
        text_overlap_count=overlap,
        query_text_count=len(first),
        candidate_text_count=len(second),
        text_similarity=overlap / denominator if denominator else 0.0,
    )


def text_multiset_similarity(
    first: Sequence[str],
    second: Sequence[str],
    *,
    denominator_mode: str = "max",
    comparison_unit: Literal["word", "text_element"] = "word",
) -> float:
    """Return word multiset overlap divided by the larger total word count."""
    return text_overlap_metrics(
        first,
        second,
        denominator_mode=denominator_mode,
        comparison_unit=comparison_unit,
    ).text_similarity


def iter_reference_selection(
    query_id: str,
    query_texts: Sequence[str],
    candidates: Iterable[tuple[str, Sequence[str]]],
    *,
    top_k: int = 5,
    threshold: float = 0.7,
    denominator_mode: str = "max",
    compare_selected: bool = True,
    comparison_unit: Literal["word", "text_element"] = "word",
) -> Iterable[SelectionDecision]:
    """Yield accepted and rejected decisions in ranked candidate order.

    Iteration stops immediately after ``top_k`` accepted references, matching the
    viewer trace behavior that includes rejected rows encountered before the last
    accepted reference.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    _validate_denominator_mode(denominator_mode)

    selected: list[tuple[str, Sequence[str]]] = []
    accepted_count = 0
    for score_order, (candidate_id, candidate_texts) in enumerate(candidates, 1):
        query_metrics = text_overlap_metrics(
            query_texts,
            candidate_texts,
            denominator_mode=denominator_mode,
            comparison_unit=comparison_unit,
        )
        metrics = query_metrics
        exclusion_reason = None
        duplicate_of_design_id = None
        text_comparison_kind = "query"
        text_compared_design_id = query_id

        if candidate_id == query_id:
            exclusion_reason = "same_design_id_as_query"
            duplicate_of_design_id = query_id
            text_comparison_kind = "same_design_id"
        elif query_metrics.text_similarity >= threshold:
            exclusion_reason = "text_similar_to_query"
            duplicate_of_design_id = query_id
        elif compare_selected:
            for selected_id, selected_texts in selected:
                selected_metrics = text_overlap_metrics(
                    selected_texts,
                    candidate_texts,
                    denominator_mode=denominator_mode,
                    comparison_unit=comparison_unit,
                )
                if selected_metrics.text_similarity > metrics.text_similarity:
                    metrics = selected_metrics
                    text_comparison_kind = "selected"
                    text_compared_design_id = selected_id
                if selected_metrics.text_similarity < threshold:
                    continue
                exclusion_reason = "text_similar_to_selected"
                duplicate_of_design_id = selected_id
                metrics = selected_metrics
                text_comparison_kind = "selected"
                text_compared_design_id = selected_id
                break

        accepted = exclusion_reason is None
        if accepted:
            accepted_count += 1
            selected.append((candidate_id, candidate_texts))
        yield SelectionDecision(
            design_id=candidate_id,
            accepted=accepted,
            rank=accepted_count if accepted else None,
            score_order=score_order,
            exclusion_reason=exclusion_reason,
            duplicate_of_design_id=duplicate_of_design_id,
            text_comparison_kind=text_comparison_kind,
            text_compared_design_id=text_compared_design_id,
            text_metrics=metrics,
        )
        if accepted_count == top_k:
            break


def select_references(
    query_id: str,
    query_texts: Sequence[str],
    candidates: Iterable[tuple[str, Sequence[str]]],
    *,
    top_k: int = 5,
    threshold: float = 0.7,
    comparison_unit: Literal["word", "text_element"] = "word",
) -> list[str]:
    """Return de-duplicated top-k reference IDs from an already-ranked candidate stream.

    Raises ``ValueError`` when the ranked stream does not contain enough
    non-duplicate references. Call ``iter_reference_selection`` directly when a
    diagnostic trace with partial accepted rows is required.
    """
    selected = [
        decision.design_id
        for decision in iter_reference_selection(
            query_id,
            query_texts,
            candidates,
            top_k=top_k,
            threshold=threshold,
            comparison_unit=comparison_unit,
        )
        if decision.accepted
    ]
    if len(selected) != top_k:
        raise ValueError("insufficient non-duplicate references")
    return selected
