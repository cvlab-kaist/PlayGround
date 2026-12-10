#!/usr/bin/env python3
"""Rebuild selected cumulative renders at their existing artifact paths."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_generation_pipeline import (  # noqa: E402
    normalize_input_row,
    validate_stage1_output,
)
from data_generation_pipeline.cumulative_render import (  # noqa: E402
    render_cumulative_groups,
)
from data_generation_pipeline.two_stage_io import atomic_write_json  # noqa: E402


_ROWS: dict[str, dict[str, Any]] = {}
_INPUT_PATH = Path()
_STAGE2_SAMPLE_ROOT = Path()
_RENDER_SAMPLE_ROOT: Path | None = None
_IMAGE_ROOT = Path()
_GT_ROOT = Path()
_RESUME = False
_CANVAS_BACKGROUND_RGBA = (0, 0, 0, 0)


def _safe_sample_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "sample"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_contract(
    *,
    sample_id: str,
    render_dir: Path,
    context: dict[str, Any],
    stage1: dict[str, Any],
) -> tuple[list[int], list[Path], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    group_ids = [int(item["group_id"]) for item in stage1["execution_order"]]
    expected_states = [render_dir / "canvas_state_000_blank.png"] + [
        render_dir / f"canvas_state_{step:03d}_group_{group_id}.png"
        for step, group_id in enumerate(group_ids, start=1)
    ]
    groups_by_id = {int(group["group_id"]): group for group in stage1["groups"]}
    elements_by_id = {
        int(element["index"]): element for element in context["elements"]
    }
    return group_ids, expected_states, groups_by_id, elements_by_id


def _manifest_matches_current(
    path: Path,
    *,
    sample_id: str,
    render_dir: Path,
    context: dict[str, Any],
    stage1: dict[str, Any],
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    group_ids, expected_states, groups_by_id, elements_by_id = _manifest_contract(
        sample_id=sample_id,
        render_dir=render_dir,
        context=context,
        stage1=stage1,
    )
    canvas = context["canvas"]
    if (
        not {
            "sample_id",
            "canvas",
            "render_engine",
            "group_ids",
            "canvas_states",
            "groups",
        }.issubset(payload)
        or payload.get("sample_id") != sample_id
        or payload.get("canvas")
        != {"width": int(canvas["width"]), "height": int(canvas["height"])}
        or payload.get("group_ids") != group_ids
        or payload.get("canvas_states") != [str(path) for path in expected_states]
        or payload.get("canvas_background_rgba", [0, 0, 0, 0])
        != list(_CANVAS_BACKGROUND_RGBA)
        or not all(path.is_file() for path in expected_states)
    ):
        return False

    raw_groups = payload.get("groups")
    if not isinstance(raw_groups, list) or len(raw_groups) != len(group_ids):
        return False
    accumulated: list[int] = []
    for step, (group_id, raw_group) in enumerate(
        zip(group_ids, raw_groups, strict=True), start=1
    ):
        if not isinstance(raw_group, dict):
            return False
        expected_members = sorted(
            int(value) for value in groups_by_id[group_id]["elements"]
        )
        raw_elements = raw_group.get("elements")
        if not isinstance(raw_elements, list) or any(
            not isinstance(element, dict) or type(element.get("element_id")) is not int
            for element in raw_elements
        ):
            return False
        actual_members = sorted(int(element["element_id"]) for element in raw_elements)
        for raw_element in raw_elements:
            source_element = elements_by_id[int(raw_element["element_id"])]
            if source_element.get("kind") != "text":
                continue
            rendered_raster = raw_element.get("rendered_raster")
            if (
                not isinstance(rendered_raster, str)
                or not rendered_raster.endswith("_re.png")
                or not Path(rendered_raster).is_file()
            ):
                return False
        expected_draw_order = sorted(
            expected_members,
            key=lambda element_id: (
                float(elements_by_id[element_id].get("order", element_id)),
                element_id,
            ),
        )
        accumulated.extend(expected_draw_order)
        if (
            raw_group.get("step") != step
            or raw_group.get("group_id") != group_id
            or actual_members != expected_members
            or raw_group.get("canvas_state") != str(expected_states[step])
            or (
                "effective_draw_order" in raw_group
                and raw_group["effective_draw_order"] != accumulated
            )
        ):
            return False
    return True


def _reusable_prefix_steps(
    path: Path,
    *,
    sample_id: str,
    render_dir: Path,
    context: dict[str, Any],
    stage1: dict[str, Any],
) -> int:
    if not path.is_file():
        return 0
    try:
        payload = _load_json(path)
    except (OSError, json.JSONDecodeError):
        return 0
    group_ids, expected_states, groups_by_id, _ = _manifest_contract(
        sample_id=sample_id,
        render_dir=render_dir,
        context=context,
        stage1=stage1,
    )
    canvas = context["canvas"]
    raw_group_ids = payload.get("group_ids")
    raw_states = payload.get("canvas_states")
    raw_groups = payload.get("groups")
    if (
        payload.get("sample_id") != sample_id
        or payload.get("canvas")
        != {"width": int(canvas["width"]), "height": int(canvas["height"])}
        or not isinstance(raw_group_ids, list)
        or not isinstance(raw_states, list)
        or not isinstance(raw_groups, list)
        or not expected_states[0].is_file()
        or not raw_states
        or raw_states[0] != str(expected_states[0])
        or payload.get("canvas_background_rgba", [0, 0, 0, 0])
        != list(_CANVAS_BACKGROUND_RGBA)
    ):
        return 0
    prefix = 0
    for step, group_id in enumerate(group_ids, start=1):
        if step > len(raw_group_ids) or step >= len(raw_states) or step > len(raw_groups):
            break
        raw_group = raw_groups[step - 1]
        if not isinstance(raw_group, dict):
            break
        raw_elements = raw_group.get("elements")
        if not isinstance(raw_elements, list) or any(
            not isinstance(element, dict) or type(element.get("element_id")) is not int
            for element in raw_elements
        ):
            break
        expected_members = sorted(
            int(value) for value in groups_by_id[group_id]["elements"]
        )
        actual_members = sorted(int(element["element_id"]) for element in raw_elements)
        if (
            raw_group_ids[step - 1] != group_id
            or raw_states[step] != str(expected_states[step])
            or not expected_states[step].is_file()
            or raw_group.get("step") != step
            or raw_group.get("group_id") != group_id
            or raw_group.get("canvas_state") != str(expected_states[step])
            or actual_members != expected_members
        ):
            break
        prefix = step
    return prefix


def _render_one(sample_id: str) -> dict[str, Any]:
    started = time.time()
    try:
        safe_id = _safe_sample_id(sample_id)
        compact_sample_dir = _STAGE2_SAMPLE_ROOT / safe_id
        normalized = normalize_input_row(
            _ROWS[sample_id],
            input_base=_INPUT_PATH.parent,
            crello_image_root=_IMAGE_ROOT,
            crello_gt_root=_GT_ROOT,
        )
        stage1 = validate_stage1_output(
            _load_json(compact_sample_dir / "stage1.json"), normalized.context
        )
        if _RENDER_SAMPLE_ROOT is None:
            render_pointer = _load_json(compact_sample_dir / "render.json")
            expected_render_dir = Path(render_pointer["render_dir"]).resolve()
            expected_manifest = Path(render_pointer["manifest_path"]).resolve()
            output_sample_root = expected_render_dir.parents[1]
        else:
            render_pointer = None
            output_sample_root = _RENDER_SAMPLE_ROOT
            expected_render_dir = (
                output_sample_root / safe_id / "cumulative_renders"
            ).resolve()
            expected_manifest = expected_render_dir / "render_manifest.json"
        if _RESUME and _manifest_matches_current(
            expected_manifest,
            sample_id=sample_id,
            render_dir=expected_render_dir,
            context=normalized.context,
            stage1=stage1,
        ):
            return {
                "sample_id": sample_id,
                "status": "skipped_existing",
                "render_dir": str(expected_render_dir),
                "elapsed_seconds": round(time.time() - started, 3),
            }

        preserve_prefix_steps = (
            _reusable_prefix_steps(
                expected_manifest,
                sample_id=sample_id,
                render_dir=expected_render_dir,
                context=normalized.context,
                stage1=stage1,
            )
            if _RESUME
            else 0
        )
        result = render_cumulative_groups(
            sample_id=sample_id,
            context=normalized.context,
            stage1=stage1,
            output_dir=output_sample_root,
            input_base=_INPUT_PATH.parent,
            preserve_prefix_steps=preserve_prefix_steps,
            canvas_background_rgba=_CANVAS_BACKGROUND_RGBA,
        )
        if result.render_dir.resolve() != expected_render_dir:
            raise RuntimeError(
                f"render path changed: {result.render_dir} != {expected_render_dir}"
            )
        if render_pointer is None:
            expected_states = [
                expected_render_dir / "canvas_state_000_blank.png",
                *(
                    expected_render_dir
                    / f"canvas_state_{step:03d}_group_{item['group_id']}.png"
                    for step, item in enumerate(stage1["execution_order"], start=1)
                ),
            ]
        else:
            expected_states = [
                Path(value).resolve() for value in render_pointer["canvas_states"]
            ]
        actual_states = [path.resolve() for path in result.canvas_states]
        if actual_states != expected_states:
            raise RuntimeError("canvas-state paths changed during in-place rerender")
        if result.manifest_path.resolve() != expected_manifest:
            raise RuntimeError("manifest path changed during in-place rerender")
        expected_state_set = set(expected_states)
        for stale_path in expected_render_dir.glob("canvas_state_*.png"):
            if stale_path.resolve() not in expected_state_set:
                stale_path.unlink()
        if _RENDER_SAMPLE_ROOT is not None:
            sample_output = _RENDER_SAMPLE_ROOT / safe_id
            atomic_write_json(sample_output / "stage1.json", stage1)
            atomic_write_json(
                sample_output / "render.json",
                {
                    "canvas_states": [str(path) for path in expected_states],
                    "group_ids": [
                        int(item["group_id"]) for item in stage1["execution_order"]
                    ],
                    "manifest_path": str(expected_manifest),
                    "render_dir": str(expected_render_dir),
                },
            )
        if not _manifest_matches_current(
            result.manifest_path,
            sample_id=sample_id,
            render_dir=expected_render_dir,
            context=normalized.context,
            stage1=stage1,
        ):
            raise RuntimeError("rendered manifest failed the corrected-order contract")
        return {
            "sample_id": sample_id,
            "status": (
                "completed_missing_suffix"
                if preserve_prefix_steps
                else "rendered_complete"
            ),
            "render_dir": str(result.render_dir),
            "canvas_state_count": len(result.canvas_states),
            "preserved_prefix_steps": preserve_prefix_steps,
            "elapsed_seconds": round(time.time() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 - preserve per-sample batch failures
        return {
            "sample_id": sample_id,
            "status": "failed",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - started, 3),
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--stage2-output-dir", type=Path, required=True)
    parser.add_argument(
        "--render-output-dir",
        type=Path,
        help="Optional run root whose samples/ directory receives corrected renders.",
    )
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--crello-image-root", type=Path, required=True)
    parser.add_argument("--crello-gt-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--canvas-background",
        choices=("transparent", "white"),
        default="transparent",
        help="Explicit base canvas used for every cumulative state.",
    )
    return parser.parse_args()


def main() -> int:
    global _ROWS, _INPUT_PATH, _STAGE2_SAMPLE_ROOT, _RENDER_SAMPLE_ROOT
    global _IMAGE_ROOT, _GT_ROOT, _RESUME, _CANVAS_BACKGROUND_RGBA

    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    _INPUT_PATH = args.input.resolve()
    _STAGE2_SAMPLE_ROOT = args.stage2_output_dir.resolve() / "samples"
    _RENDER_SAMPLE_ROOT = (
        args.render_output_dir.resolve() / "samples"
        if args.render_output_dir is not None
        else None
    )
    _IMAGE_ROOT = args.crello_image_root.resolve()
    _GT_ROOT = args.crello_gt_root.resolve()
    _RESUME = bool(args.resume)
    _CANVAS_BACKGROUND_RGBA = (
        (255, 255, 255, 255)
        if args.canvas_background == "white"
        else (0, 0, 0, 0)
    )
    rows = _load_json(_INPUT_PATH)
    _ROWS = {str(row["id"]): row for row in rows}
    sample_ids = [
        line.strip() for line in args.ids.read_text().splitlines() if line.strip()
    ]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("--ids contains duplicates")
    missing = [sample_id for sample_id in sample_ids if sample_id not in _ROWS]
    if missing:
        raise ValueError(f"IDs absent from input: {missing[:5]}")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results: list[dict[str, Any]] = []
    context = multiprocessing.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        for index, result in enumerate(
            pool.imap_unordered(_render_one, sample_ids, chunksize=1), start=1
        ):
            results.append(result)
            if index % 50 == 0 or index == len(sample_ids):
                success = sum(item["status"] != "failed" for item in results)
                print(
                    f"{index}/{len(sample_ids)} success={success} "
                    f"failed={index - success} elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

    order = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    results.sort(key=lambda item: order[item["sample_id"]])
    report_path = args.report_dir / "in_place_rerender_results.jsonl"
    with report_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    failures = [result for result in results if result["status"] == "failed"]
    summary = {
        "input": str(_INPUT_PATH),
        "stage2_output_dir": str(args.stage2_output_dir.resolve()),
        "render_output_dir": (
            str(args.render_output_dir.resolve())
            if args.render_output_dir is not None
            else None
        ),
        "ids": str(args.ids.resolve()),
        "requested": len(sample_ids),
        "rendered_complete": sum(
            result["status"] == "rendered_complete" for result in results
        ),
        "completed_missing_suffix": sum(
            result["status"] == "completed_missing_suffix" for result in results
        ),
        "skipped_existing": sum(
            result["status"] == "skipped_existing" for result in results
        ),
        "failed": len(failures),
        "workers": args.workers,
        "elapsed_seconds": round(time.time() - started, 3),
        "report": str(report_path),
        "pid": os.getpid(),
    }
    (args.report_dir / "in_place_rerender_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
