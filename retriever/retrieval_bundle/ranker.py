"""Shared CPU ranking backend: greedy shortlist followed by exact Hungarian reranking.

Use stage_one_limit=population_size-1 for full exact ranking. Smaller limits
are approximate candidate search, not a different final scoring formula.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .compat import ContractError, sha256_file

_NATIVE_BUILD_LOCK = threading.Lock()
_NATIVE_BUILD_ROOT: tempfile.TemporaryDirectory[str] | None = None
_NATIVE_LIBRARY_PATH: Path | None = None


@dataclass(frozen=True)
class RankInputs:
    lexical_ranks: np.ndarray
    word_counts: np.ndarray
    image_counts: np.ndarray
    group_counts: np.ndarray
    group_roles: np.ndarray
    group_bboxes: np.ndarray
    canvas_aspects: np.ndarray

    @property
    def max_groups(self) -> int:
        return int(self.group_bboxes.shape[1])


@dataclass(frozen=True)
class BatchRanking:
    query_indices: np.ndarray
    candidate_indices: np.ndarray
    scores: np.ndarray


def prepare_rank_inputs(records: Sequence[dict[str, Any]]) -> RankInputs:
    """Pack normalized adapter records; reject unsafe inputs before crossing into C."""
    ids = [r["id"] for r in records]
    if (
        len(ids) < 2
        or any(not isinstance(i, str) or not i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Ranking requires at least two distinct nonempty IDs")
    for r in records:
        if not r["boxes"] or any(
            len(b) != 4 or any(not math.isfinite(v) for v in b) or b[2] < 0 or b[3] < 0
            for b in r["boxes"]
        ):
            raise ValueError("Invalid normalized group rectangles")
        if len(r["roles"]) != len(r["boxes"]) or any(
            not isinstance(role, str) or not role for role in r["roles"]
        ):
            raise ValueError("Group roles must align with rectangles")
        if len(r["counts"]) != 2 or any(
            type(v) is not int or v < 0 or v > 2147483647 for v in r["counts"]
        ):
            raise ValueError("Word/image counts must be two nonnegative int32 values")
        if not math.isfinite(r["aspect"]) or r["aspect"] <= 0:
            raise ValueError("Canvas aspect must be positive and finite")
    n, max_groups = len(records), max(len(r["boxes"]) for r in records)
    lexical_map = {name: i for i, name in enumerate(sorted(ids))}
    role_map = {
        name: i
        for i, name in enumerate(sorted({role for r in records for role in r["roles"]}))
    }
    boxes = np.zeros((n, max_groups, 4), dtype=np.float64)
    roles = np.full((n, max_groups), -1, dtype=np.int32)
    for i, record in enumerate(records):
        boxes[i, : len(record["boxes"])] = record["boxes"]
        roles[i, : len(record["roles"])] = [role_map[role] for role in record["roles"]]
    return RankInputs(
        np.array([lexical_map[name] for name in ids], dtype=np.int32),
        np.array([r["counts"][0] for r in records], dtype=np.int32),
        np.array([r["counts"][1] for r in records], dtype=np.int32),
        np.array([len(r["boxes"]) for r in records], dtype=np.int32),
        roles,
        boxes,
        np.array([r["aspect"] for r in records], dtype=np.float64),
    )


def compile_ranker() -> Path:
    global _NATIVE_BUILD_ROOT, _NATIVE_LIBRARY_PATH

    source = Path(__file__).with_name("ranker.c").resolve()
    digest = sha256_file(source)[:16]
    with _NATIVE_BUILD_LOCK:
        if _NATIVE_LIBRARY_PATH is not None and _NATIVE_LIBRARY_PATH.is_file():
            return _NATIVE_LIBRARY_PATH
        build_root = tempfile.TemporaryDirectory(prefix="postergen-stage1-v2-ranker-")
        os.chmod(build_root.name, 0o700)
        target = Path(build_root.name) / f"stage1_v2_ranker_{digest}.so"
        command = [
            "gcc",
            "-O3",
            "-ffp-contract=off",
            "-fopenmp",
            "-fPIC",
            "-shared",
            str(source),
            "-lm",
            "-o",
            str(target),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            build_root.cleanup()
            raise ContractError(
                "v2_ranker_compile_failed",
                "failed to compile the CPU V2 ranker",
                details={"command": command, "stderr": completed.stderr},
            )
        target.chmod(0o500)
        _NATIVE_BUILD_ROOT = build_root
        _NATIVE_LIBRARY_PATH = target
        return target


def _pointer(value: np.ndarray, c_type: type[ctypes._SimpleCData]) -> object:
    return value.ctypes.data_as(ctypes.POINTER(c_type))


def rank_batch(
    inputs: RankInputs,
    query_indices: tuple[int, ...],
    *,
    stage_one_limit: int = 200,
) -> BatchRanking:
    count = len(inputs.lexical_ranks)
    if any(
        type(value) is not int or value < 0 or value >= count for value in query_indices
    ):
        raise ContractError(
            "invalid_v2_queries", "Query indices must be integers in range"
        )
    for array in (
        inputs.lexical_ranks,
        inputs.word_counts,
        inputs.image_counts,
        inputs.group_counts,
    ):
        if (
            array.dtype != np.int32
            or array.shape != (count,)
            or not array.flags.c_contiguous
        ):
            raise ValueError("Invalid native integer buffer")
    if (
        inputs.group_bboxes.dtype != np.float64
        or inputs.group_bboxes.ndim != 3
        or inputs.group_bboxes.shape[0] != count
        or inputs.group_bboxes.shape[2] != 4
        or not inputs.group_bboxes.flags.c_contiguous
        or not np.isfinite(inputs.group_bboxes).all()
        or np.any(inputs.group_bboxes[:, :, 2:] < 0)
        or inputs.group_roles.dtype != np.int32
        or inputs.group_roles.shape != (count, inputs.max_groups)
        or not inputs.group_roles.flags.c_contiguous
        or np.any(inputs.group_roles < -1)
        or inputs.canvas_aspects.dtype != np.float64
        or inputs.canvas_aspects.shape != (count,)
        or not inputs.canvas_aspects.flags.c_contiguous
        or not np.isfinite(inputs.canvas_aspects).all()
        or np.any(inputs.canvas_aspects <= 0)
        or np.any(inputs.group_counts <= 0)
        or np.any(inputs.group_counts > inputs.max_groups)
        or np.any(inputs.word_counts < 0)
        or np.any(inputs.image_counts < 0)
    ):
        raise ValueError("Invalid native geometry buffer")
    queries = np.ascontiguousarray(np.asarray(query_indices), dtype=np.int32)
    if (
        queries.ndim != 1
        or not len(queries)
        or len(set(int(value) for value in queries)) != len(queries)
        or np.any(queries < 0)
        or np.any(queries >= count)
    ):
        raise ContractError(
            "invalid_v2_queries", "V2 query indices must be unique and in range"
        )
    if (
        isinstance(stage_one_limit, bool)
        or not isinstance(stage_one_limit, int)
        or stage_one_limit <= 0
        or stage_one_limit >= count
    ):
        raise ContractError(
            "invalid_v2_stage_one_limit",
            "stage_one_limit must be positive and smaller than the population",
        )
    output_indices = np.full((len(queries), stage_one_limit), -1, dtype=np.int32)
    output_scores = np.full((len(queries), stage_one_limit), np.nan, dtype=np.float64)
    library = ctypes.CDLL(str(compile_ranker()))
    function = library.rank_stage1_v2_batch
    function.restype = ctypes.c_int32
    int_pointer = ctypes.POINTER(ctypes.c_int32)
    double_pointer = ctypes.POINTER(ctypes.c_double)
    function.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        int_pointer,
        ctypes.c_int32,
        int_pointer,
        int_pointer,
        int_pointer,
        int_pointer,
        int_pointer,
        double_pointer,
        double_pointer,
        ctypes.c_int32,
        int_pointer,
        double_pointer,
    ]
    result = function(
        ctypes.c_int32(count),
        ctypes.c_int32(inputs.max_groups),
        _pointer(queries, ctypes.c_int32),
        ctypes.c_int32(len(queries)),
        _pointer(inputs.lexical_ranks, ctypes.c_int32),
        _pointer(inputs.word_counts, ctypes.c_int32),
        _pointer(inputs.image_counts, ctypes.c_int32),
        _pointer(inputs.group_counts, ctypes.c_int32),
        _pointer(inputs.group_roles, ctypes.c_int32),
        _pointer(inputs.group_bboxes, ctypes.c_double),
        _pointer(inputs.canvas_aspects, ctypes.c_double),
        ctypes.c_int32(stage_one_limit),
        _pointer(output_indices, ctypes.c_int32),
        _pointer(output_scores, ctypes.c_double),
    )
    if result != 0 or not np.isfinite(output_scores).all():
        raise ContractError(
            "v2_native_ranker_failed",
            "CPU V2 native ranker returned an error",
            details=int(result),
        )
    return BatchRanking(queries, output_indices, output_scores)
