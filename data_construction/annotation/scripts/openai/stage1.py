#!/usr/bin/env python3
"""Generate and validate Stage1 grouping through the regular OpenAI API."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ANNOTATION = Path(__file__).resolve().parents[2]       # data_construction/annotation
REPO_ROOT = ANNOTATION.parents[1]
PIPELINE = ANNOTATION
DATA_ROOT = Path(os.environ.get("PLAYGROUND_DATA") or REPO_ROOT / "data")
DEFAULT_INPUT = DATA_ROOT / "annotations/train_curated.json"
DEFAULT_STAGE1_PROMPT = PIPELINE / "prompts/STAGE1_grouping.txt"
DEFAULT_METADATA = DATA_ROOT / "annotations/design_metadata.json"
DEFAULT_ASSET_ROOT = DATA_ROOT / "images/crello_images"
DEFAULT_GT_ROOT = DATA_ROOT / "images/crello_images_revised"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/annotation"

sys.path.insert(0, str(PIPELINE / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import api_helpers as runner  # noqa: E402
from data_generation_pipeline.input_adapter import normalize_input_row  # noqa: E402
from data_generation_pipeline.two_stage_io import atomic_write_json  # noqa: E402
from data_generation_pipeline.two_stage_contract import (  # noqa: E402
    build_stage1_json_schema,
    build_stage1_prompt_request,
    validate_stage1_output,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _archive_existing(path: Path) -> None:
    if not path.exists():
        return
    archive_root = path.parent / f"{path.name}_archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    destination = archive_root / stamp
    suffix = 1
    while destination.exists():
        destination = archive_root / f"{stamp}_{suffix}"
        suffix += 1
    path.rename(destination)


def _api_key(env_file: Path, api_key_env: str) -> str:
    runner._load_env_file(env_file)
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"{api_key_env} is missing from environment or {env_file}")
    return key


def _api_request(
    key: str, body: dict[str, Any], *, timeout: int, attempts: int
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = RuntimeError(
                f"OpenAI API HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
            )
        except Exception as exc:  # bounded retry covers transient transport errors
            last_error = exc
        if attempt < attempts:
            time.sleep(min(2 ** (attempt - 1), 8))
    assert last_error is not None
    raise last_error


def _build_stage1_requests(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows = runner._load_rows(args.input)
    selected = rows[args.offset:] if args.limit is None else rows[args.offset : args.offset + args.limit]
    if not selected:
        raise ValueError(
            "no input rows selected "
            f"(offset={args.offset}, limit={args.limit})"
        )
    metadata = runner._load_metadata_records(
        args.metadata if args.metadata.exists() else None
    )
    requests: list[dict[str, Any]] = []
    sample_ids: list[str] = []
    for row in selected:
        normalized = normalize_input_row(
            row,
            input_base=args.input.parent.resolve(),
            crello_image_root=args.asset_root,
            crello_gt_root=args.gt_root,
        )
        context, _ = runner._enrich_context_metadata(
            dict(normalized.context), metadata.get(normalized.sample_id)
        )
        prompt_request = build_stage1_prompt_request(
            context, normalized.gt_image, args.prompt
        )
        image_urls = [
            runner._image_data_url(Path(path), max_side=args.image_max_side)
            for path in prompt_request.image_paths
        ]
        messages = runner._user_message(prompt_request.prompt, image_urls)
        body = runner._completion_payload(
            "openai",
            args.model,
            messages,
            args.max_completion_tokens,
            json_schema=build_stage1_json_schema(context),
            json_schema_name="stage1_grouping",
        )
        if args.reasoning_effort is not None:
            body["reasoning_effort"] = args.reasoning_effort
        requests.append(
            {
                "custom_id": normalized.sample_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
        )
        sample_ids.append(normalized.sample_id)
    return requests, sample_ids


def build(args: argparse.Namespace) -> None:
    if args.output.exists():
        if not args.rebuild:
            raise RuntimeError(
                f"output already exists: {args.output}; use --rebuild or another --output"
            )
        _archive_existing(args.output)
    args.output.mkdir(parents=True)
    requests, sample_ids = _build_stage1_requests(args)
    request_path = args.output / "stage1_requests.jsonl"
    with request_path.open("w", encoding="utf-8") as handle:
        for item in requests:
            handle.write(
                json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    (args.output / "sample_ids.txt").write_text(
        "".join(f"{sample_id}\n" for sample_id in sample_ids), encoding="utf-8"
    )
    _write_json(
        args.output / "manifest.json",
        {
            "transport": "openai_chat_completions_direct",
            "api_key_env": args.api_key_env,
            "model": args.model,
            "input": str(args.input),
            "input_sha256": _sha256(args.input),
            "prompt": str(args.prompt),
            "prompt_sha256": _sha256(args.prompt),
            "stage1_prompt": str(args.prompt),
            "stage1_prompt_sha256": _sha256(args.prompt),
            "offset": args.offset,
            "limit": args.limit,
            "request_count": len(requests),
            "sample_ids": sample_ids,
            "image_max_side": args.image_max_side,
            "max_completion_tokens": args.max_completion_tokens,
            "reasoning_effort": args.reasoning_effort or "default",
        },
    )
    print(f"built Stage1 direct requests={len(requests)} output={args.output}")


def _stage1_requests(args: argparse.Namespace) -> list[dict[str, Any]]:
    path = args.output / "stage1_requests.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"build Stage1 first: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _input_rows_by_id(input_path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("id", row.get("design_id"))): row
        for row in runner._load_rows(input_path)
    }


def _validated_canonical_stage1_ids(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    input_rows: dict[str, dict[str, Any]],
) -> set[str]:
    valid: set[str] = set()
    for sample_id in manifest["sample_ids"]:
        canonical = args.output / "samples" / sample_id / "stage1.json"
        if not canonical.is_file():
            continue
        try:
            normalized = normalize_input_row(
                input_rows[sample_id],
                input_base=args.input.parent.resolve(),
                crello_image_root=args.asset_root,
                crello_gt_root=args.gt_root,
            )
            validate_stage1_output(_read_json(canonical), normalized.context)
            valid.add(sample_id)
        except Exception:
            # An invalid checkpoint is not complete. Keep it for materialization/audit;
            # transport will resend only when no raw response is available.
            continue
    return valid


def _pending_stage1_requests(
    requests: list[dict[str, Any]],
    raw_dir: Path,
    valid_canonical_ids: set[str],
) -> list[dict[str, Any]]:
    return [
        item
        for item in requests
        if item["custom_id"] not in valid_canonical_ids
        and not (raw_dir / f"{item['custom_id']}.json").is_file()
    ]


def run_stage1_transport(args: argparse.Namespace) -> None:
    manifest = _read_json(args.output / "manifest.json")
    if manifest["stage1_prompt_sha256"] != _sha256(args.prompt):
        raise RuntimeError("Stage1 request prompt hash differs from current prompt")
    authorized_api_key_envs = {
        manifest.get("api_key_env"),
        *manifest.get("fallback_api_key_envs", []),
    }
    if args.api_key_env not in authorized_api_key_envs:
        raise RuntimeError(
            f"API key field is not authorized by built manifest: {args.api_key_env}"
        )
    key = _api_key(args.env_file, args.api_key_env)
    requests = _stage1_requests(args)
    raw_dir = args.output / "stage1_direct/raw"
    error_dir = args.output / "stage1_direct/errors"
    raw_dir.mkdir(parents=True, exist_ok=True)
    error_dir.mkdir(parents=True, exist_ok=True)
    input_rows = _input_rows_by_id(args.input)
    valid_canonical_ids = _validated_canonical_stage1_ids(args, manifest, input_rows)
    pending = _pending_stage1_requests(requests, raw_dir, valid_canonical_ids)
    failures: list[dict[str, str]] = []
    completed = len(requests) - len(pending)
    print(
        f"Stage1 direct start requests={len(requests)} resumed={completed} "
        f"validated_checkpoints={len(valid_canonical_ids)} pending={len(pending)} "
        f"concurrency={args.concurrency}",
        flush=True,
    )

    def execute(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return item["custom_id"], _api_request(
            key, item["body"], timeout=args.timeout, attempts=args.attempts
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:
        future_map = {executor.submit(execute, item): item for item in pending}
        for future in concurrent.futures.as_completed(future_map):
            item = future_map[future]
            custom_id = item["custom_id"]
            try:
                _, response = future.result()
                _write_json(raw_dir / f"{custom_id}.json", response)
                (error_dir / f"{custom_id}.json").unlink(missing_ok=True)
            except Exception as exc:
                failure = {"custom_id": custom_id, "error": str(exc)}
                failures.append(failure)
                _write_json(error_dir / f"{custom_id}.json", failure)
            completed += 1
            if completed % 10 == 0 or completed == len(requests):
                print(
                    f"Stage1 direct progress={completed}/{len(requests)} "
                    f"transport_failures={len(failures)}",
                    flush=True,
                )
    _write_json(
        args.output / "stage1_direct/transport_report.json",
        {
            "request_count": len(requests),
            "raw_response_count": len(list(raw_dir.glob("*.json"))),
            "validated_checkpoint_count": len(valid_canonical_ids),
            "failures": failures,
        },
    )
    if failures:
        raise SystemExit(2)


def materialize_stage1(args: argparse.Namespace) -> None:
    manifest = _read_json(args.output / "manifest.json")
    input_rows = _input_rows_by_id(args.input)
    valid_checkpoints = _validated_canonical_stage1_ids(args, manifest, input_rows)
    valid: list[str] = []
    invalid: list[dict[str, str]] = []
    raw_dir = args.output / "stage1_direct/raw"
    for sample_id in manifest["sample_ids"]:
        canonical = args.output / "samples" / sample_id / "stage1.json"
        if sample_id in valid_checkpoints:
            valid.append(sample_id)
            continue
        try:
            row = input_rows[sample_id]
            normalized = normalize_input_row(
                row,
                input_base=args.input.parent.resolve(),
                crello_image_root=args.asset_root,
                crello_gt_root=args.gt_root,
            )
            response = _read_json(raw_dir / f"{sample_id}.json")
            content = response["choices"][0]["message"]["content"]
            candidate = json.loads(content) if isinstance(content, str) else content
            validated = validate_stage1_output(candidate, normalized.context)
            _write_json(canonical, validated)
            valid.append(sample_id)
        except Exception as exc:
            canonical.unlink(missing_ok=True)
            invalid.append({"custom_id": sample_id, "error": str(exc)})
    report = {
        "transport": "openai_chat_completions_direct",
        "api_key_env": args.api_key_env,
        "request_count": len(manifest["sample_ids"]),
        "valid": len(valid),
        "valid_sample_ids": valid,
        "invalid": invalid,
    }
    _write_json(args.output / "stage1_direct/validation_report.json", report)
    print(
        f"Stage1 materialized valid={len(valid)}/{len(manifest['sample_ids'])} invalid={len(invalid)}"
    )
    if invalid:
        raise SystemExit(2)
    # Stage2 fingerprints the validated aggregate as its immutable Stage1 input.
    atomic_write_json(args.output / "stage1.json", [
        {"design_id": sample_id, **_read_json(args.output / "samples" / sample_id / "stage1.json")}
        for sample_id in valid
    ])


def run_stage1(args: argparse.Namespace) -> None:
    failed = False
    try:
        run_stage1_transport(args)
    except SystemExit:
        failed = True
    try:
        materialize_stage1(args)
    except SystemExit:
        failed = True
    if failed:
        raise SystemExit(2)


def retry_stage1_invalid(args: argparse.Namespace) -> None:
    report = _read_json(args.output / "stage1_direct/validation_report.json")
    manifest = _read_json(args.output / "manifest.json")
    custom_ids = sorted(
        str(item["custom_id"])
        for item in report.get("invalid", [])
        if isinstance(item, dict) and item.get("custom_id")
    )
    if not custom_ids:
        print("no invalid Stage1 responses to retry")
        return
    archive = args.output / "stage1_direct/retry_raw" / time.strftime("%Y%m%d_%H%M%S")
    archive.mkdir(parents=True, exist_ok=False)
    raw_dir = args.output / "stage1_direct/raw"
    for custom_id in custom_ids:
        source = raw_dir / f"{custom_id}.json"
        if source.is_file():
            source.rename(archive / source.name)
    _write_json(
        archive / "retry_manifest.json",
        {
            "reason": "strict_semantic_validation_failure",
            "payload_changed": (
                manifest.get("reasoning_resume", {}).get("previous_request_effort")
                != manifest.get("reasoning_effort")
            ),
            "reasoning_effort": manifest.get("reasoning_effort", "default"),
            "previous_request_effort": manifest.get("reasoning_resume", {}).get(
                "previous_request_effort"
            ),
            "custom_ids": custom_ids,
            "attempt_limit": 1,
        },
    )
    run_stage1(args)


def add_arguments(result: argparse.ArgumentParser) -> None:
    """Add Stage1/input/API options reused by the orchestration CLI."""
    result.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    result.add_argument("--prompt", type=Path, default=DEFAULT_STAGE1_PROMPT)
    result.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    result.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    result.add_argument("--gt-root", type=Path, default=DEFAULT_GT_ROOT)
    result.add_argument("--env-file", type=Path, default=PIPELINE / ".env",
                        help="optional dotenv file; the key may also just be exported")
    result.add_argument("--api-key-env", default="OPENAI_API_KEY")
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--offset", type=int, default=0)
    result.add_argument(
        "--limit", type=int, default=50, help="use 0 for all remaining rows"
    )
    result.add_argument("--model", default="gpt-5.6-luna")
    result.add_argument("--image-max-side", type=int, default=640)
    result.add_argument("--max-completion-tokens", type=int, default=4096)
    result.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default="medium",
        help="OpenAI reasoning_effort for Stage1 (the released annotations used medium).",
    )
    result.add_argument("--concurrency", type=int, default=8)
    result.add_argument("--timeout", type=int, default=600)
    result.add_argument("--attempts", type=int, default=3)
    result.add_argument("--rebuild", action="store_true")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=(
        "build", "run-stage1", "retry-stage1-invalid", "materialize", "all",
    ))
    add_arguments(result)
    return result


def prepare_args(args: argparse.Namespace) -> None:
    for field in ("input", "prompt", "metadata", "asset_root", "gt_root", "env_file", "output"):
        setattr(args, field, getattr(args, field).resolve())
    if args.limit == 0:
        args.limit = None
    if args.offset < 0 or args.limit is not None and args.limit < 0:
        raise ValueError("offset and limit must be nonnegative")
    if args.concurrency <= 0 or args.attempts <= 0:
        raise ValueError("concurrency and attempts must be positive")


def main() -> None:
    args = parser().parse_args()
    prepare_args(args)
    if args.command == "all":
        build(args)
        run_stage1(args)
        return
    {
        "build": build,
        "run-stage1": run_stage1,
        "retry-stage1-invalid": retry_stage1_invalid,
        "materialize": materialize_stage1,
    }[args.command](args)


if __name__ == "__main__":
    main()
