#!/usr/bin/env python3
"""Coordinate Stage1 grouping, cumulative rendering, and Stage2 planning."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1  # noqa: E402

REPO_ROOT = stage1.REPO_ROOT
PIPELINE = stage1.PIPELINE
STAGE2_DIRECT_SCRIPT = Path(__file__).with_name("stage2.py")
RENDER_SCRIPT = PIPELINE / "scripts/rerender_cumulative_groups_in_place.py"
DEFAULT_STAGE2_PROMPT = PIPELINE / "prompts/STAGE2_turnby.txt"


def render(args: argparse.Namespace) -> None:
    report = stage1._read_json(args.output / "stage1_direct/validation_report.json")
    manifest = stage1._read_json(args.output / "manifest.json")
    if report.get("valid") != len(manifest["sample_ids"]) or report.get("invalid"):
        raise RuntimeError("Stage1 is incomplete; cumulative rendering is blocked")
    report_dir = args.output / "cumulative_render_report"
    command = [
        sys.executable,
        str(RENDER_SCRIPT),
        "--input",
        str(args.input),
        "--stage2-output-dir",
        str(args.output),
        "--render-output-dir",
        str(args.output),
        "--ids",
        str(args.output / "sample_ids.txt"),
        "--crello-image-root",
        str(args.asset_root),
        "--crello-gt-root",
        str(args.gt_root),
        "--workers",
        str(args.render_workers),
        "--report-dir",
        str(report_dir),
        "--canvas-background",
        "white",
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    summary = stage1._read_json(report_dir / "in_place_rerender_summary.json")
    if summary.get("failed") != 0 or summary.get("rendered_complete") != len(
        manifest["sample_ids"]
    ):
        raise RuntimeError(f"cumulative render did not complete freshly: {summary}")


def _stage2_command(args: argparse.Namespace, command_name: str) -> list[str]:
    command = [
        sys.executable,
        str(STAGE2_DIRECT_SCRIPT),
        command_name,
        "--stage1-run",
        str(args.output),
        "--output-root",
        str(args.output / "stage2_direct"),
        "--api-key-env",
        args.api_key_env,
        "--offset",
        str(args.offset),
        "--input",
        str(args.input),
        "--prompt",
        str(args.stage2_prompt),
        "--metadata",
        str(args.metadata),
        "--asset-root",
        str(args.asset_root),
        "--gt-root",
        str(args.gt_root),
        "--env-file",
        str(args.env_file),
        "--model",
        args.model,
        "--image-max-side",
        str(args.stage2_image_max_side),
        "--max-completion-tokens",
        str(args.max_completion_tokens),
        "--concurrency",
        str(args.concurrency),
        "--timeout",
        str(args.timeout),
        "--attempts",
        str(args.attempts),
    ]
    if args.limit is not None:
        command.extend(("--limit", str(args.limit)))
    if command_name == "all" and args.rebuild:
        command.append("--rebuild")
    return command


def run_stage2(args: argparse.Namespace) -> None:
    # Also supplies the aggregate when resuming an older per-sample-only run.
    stage1.materialize_stage1(args)
    subprocess.run(_stage2_command(args, "all"), cwd=REPO_ROOT, check=True)


def retry_stage2_invalid(args: argparse.Namespace) -> None:
    # The Stage2 runner skips valid turns and retries invalid raw responses once.
    subprocess.run(_stage2_command(args, "run"), cwd=REPO_ROOT, check=True)
    subprocess.run(_stage2_command(args, "materialize"), cwd=REPO_ROOT, check=True)

    subprocess.run(_stage2_command(args, "merge"), cwd=REPO_ROOT, check=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=(
        "build", "run-stage1", "retry-stage1-invalid", "render",
        "run-stage2", "retry-stage2-invalid", "all",
    ))
    stage1.add_arguments(result)
    result.add_argument("--stage2-prompt", type=Path, default=DEFAULT_STAGE2_PROMPT)
    result.add_argument("--stage2-image-max-side", type=int, default=512)
    result.add_argument("--render-workers", type=int, default=8)
    return result


def main() -> None:
    args = parser().parse_args()
    stage1.prepare_args(args)
    args.stage2_prompt = args.stage2_prompt.resolve()
    if args.render_workers <= 0:
        raise ValueError("render-workers must be positive")
    if args.command == "all":
        stage1.build(args)
        stage1.run_stage1(args)
        render(args)
        run_stage2(args)
        return
    {
        "build": stage1.build,
        "run-stage1": stage1.run_stage1,
        "retry-stage1-invalid": stage1.retry_stage1_invalid,
        "render": render,
        "run-stage2": run_stage2,
        "retry-stage2-invalid": retry_stage2_invalid,
    }[args.command](args)


if __name__ == "__main__":
    main()
