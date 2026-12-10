"""CPU-only full-pool exact reference generation and publication checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .adapters import load_records
from .dedup import select_references
from .metric import retrieval_metric
from .ranker import prepare_rank_inputs, rank_batch


def build(
    predictions: Path,
    pool: Path,
    output: Path,
    audit: Path,
    *,
    context_root: Path | None = None,
    dedup_unit: str = "text_element",
) -> None:
    paths = [p.resolve() for p in (predictions, pool, output, audit)]
    if len(set(paths)) != len(paths):
        raise ValueError("Input, output and audit paths must be distinct")
    prediction_bytes, pool_bytes = predictions.read_bytes(), pool.read_bytes()
    records, train_count, salvage_ids, clip_ids, context_hashes = load_records(
        prediction_bytes, pool_bytes, context_root=context_root
    )
    n = len(records)
    query_count = n - train_count
    if output.resolve() in {
        Path(p).resolve() for p in context_hashes
    } or audit.resolve() in {Path(p).resolve() for p in context_hashes}:
        raise ValueError("Output must not overwrite source context")
    inputs = prepare_rank_inputs(records)
    result, checked = [], 0
    # Keep ALL candidates, not Top-200: exact Hungarian reranking of the full pool.
    # Test rows are filtered before selection; they cannot displace train candidates.
    for start in range(train_count, n, 16):
        ranking = rank_batch(
            inputs, tuple(range(start, min(start + 16, n))), stage_one_limit=n - 1
        )
        queries, indices, scores = (
            ranking.query_indices,
            ranking.candidate_indices,
            ranking.scores,
        )
        for offset, q in enumerate(queries):
            query = records[q]
            candidates = [records[c] for c in indices[offset] if 0 <= c < train_count]
            if len(candidates) != train_count:
                raise ValueError("Ranking omitted train candidates")
            references = select_references(
                query["id"], query["texts"], ((c["id"], c["texts"]) for c in candidates),
                comparison_unit=dedup_unit,
            )
            # Independently verify all published scores against the standalone metric.
            for c, score in zip(indices[offset], scores[offset], strict=True):
                candidate = records[c]
                if candidate["id"] not in references:
                    continue
                expected = retrieval_metric(
                    query["boxes"],
                    candidate["boxes"],
                    query_group_roles=query["roles"],
                    candidate_group_roles=candidate["roles"],
                    query_word_image_counts=tuple(query["counts"]),
                    candidate_word_image_counts=tuple(candidate["counts"]),
                    query_canvas_aspect=query["aspect"],
                    candidate_canvas_aspect=candidate["aspect"],
                )["score"]
                if not math.isclose(expected, score, abs_tol=1e-12):
                    raise ValueError("Standalone/native score mismatch")
                checked += 1
            result.append(dict(design_id=query["id"], references=references))
        print(f"Ranked {len(result)}/{query_count}", flush=True)
    if checked != query_count * 5:
        raise ValueError("Incomplete score verification")
    if predictions.read_bytes() != prediction_bytes or pool.read_bytes() != pool_bytes:
        raise ValueError("Input changed during ranking")
    for name, digest in context_hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Source context changed during ranking")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    temp = output.with_suffix(".json.tmp")
    temp.write_bytes(payload)
    temp.replace(output)
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(
        json.dumps(
            dict(
                predictions=str(predictions),
                predictions_sha256=hashlib.sha256(prediction_bytes).hexdigest(),
                pool=str(pool),
                pool_sha256=hashlib.sha256(pool_bytes).hexdigest(),
                output=str(output),
                output_sha256=hashlib.sha256(payload).hexdigest(),
                query_count=query_count,
                train_count=train_count,
                reference_count=checked,
                formula="0.10 role-aware group IoU + 0.45 canvas aspect + 0.45 word/image count",
                ranking="full train pool exact role-aware Hungarian; descending score then lexical design_id",
                text_dedup_threshold=0.7,
                text_dedup=("query and pairwise selected; case-sensitive multiset overlap / larger count, "
                            f"unit={dedup_unit}"),
                clipped_query_ids=clip_ids,
                salvaged_query_ids=salvage_ids,
                salvage_note="Uses supplied partial/repaired prediction_salvaged; not a complete raw model output",
                source_context_sha256=context_hashes,
                cpu_only=True,
            ),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
