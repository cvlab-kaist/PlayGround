"""CPU-only standalone smoke check for the portable retrieval bundle."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from retrieval_bundle.dedup import select_references
    from retrieval_bundle.metric import retrieval_metric
    from retrieval_bundle.ranker import prepare_rank_inputs, rank_batch
else:
    from .dedup import select_references
    from .metric import retrieval_metric
    from .ranker import prepare_rank_inputs, rank_batch


def main() -> None:
    records: list[dict[str, Any]] = [
        dict(id="query", boxes=[[0.0, 0.0, 1.0, 1.0]],
             roles=["background block"], counts=[2, 1], aspect=1.0),
        dict(id="same", boxes=[[0.0, 0.0, 1.0, 1.0]],
             roles=["background block"], counts=[2, 1], aspect=1.0),
        dict(id="different", boxes=[[0.0, 0.0, 1.0, 1.0]],
             roles=["title/headline block"], counts=[0, 1], aspect=2.0),
    ]
    inputs = prepare_rank_inputs(records)
    ranked = rank_batch(inputs, (0,), stage_one_limit=2)
    scores = {}
    for candidate_index, score in zip(ranked.candidate_indices[0], ranked.scores[0], strict=True):
        candidate = records[int(candidate_index)]
        expected = retrieval_metric(
            records[0]["boxes"], candidate["boxes"],
            query_group_roles=records[0]["roles"],
            candidate_group_roles=candidate["roles"],
            query_word_image_counts=tuple(records[0]["counts"]),
            candidate_word_image_counts=tuple(candidate["counts"]),
            query_canvas_aspect=records[0]["aspect"],
            candidate_canvas_aspect=candidate["aspect"],
        )["score"]
        assert math.isclose(float(score), expected, abs_tol=1e-12)
        scores[candidate["id"]] = expected
    assert math.isclose(scores["same"], 1.0, abs_tol=1e-12)
    assert math.isclose(scores["different"], 0.375, abs_tol=1e-12)
    selected = select_references(
        "query", ["red blue"],
        [("duplicate", ["red blue"]), ("a", ["green"]), ("b", ["blue"])],
        top_k=2,
    )
    assert selected == ["a", "b"]
    print("OK: metric/native parity and word-based deduplication")


if __name__ == "__main__":
    main()
