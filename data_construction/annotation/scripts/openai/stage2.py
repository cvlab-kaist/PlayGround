#!/usr/bin/env python3
"""Generate, resume, validate, and merge Stage2 planning via the regular API."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from string import Template
from typing import Any, Mapping

ANNOTATION = Path(__file__).resolve().parents[2]       # data_construction/annotation
REPO_ROOT = ANNOTATION.parents[1]
PIPELINE = ANNOTATION
DATA_ROOT = Path(os.environ.get("PLAYGROUND_DATA") or REPO_ROOT / "data")
sys.path[:0] = [str(PIPELINE / "src"), str(Path(__file__).resolve().parent)]

import api_helpers as runner  # noqa: E402
from data_generation_pipeline.input_adapter import normalize_input_row  # noqa: E402
from data_generation_pipeline.two_stage_contract import (  # noqa: E402
    build_stage2_turn_json_schema,
    build_stage2_turnby_prompt_request,
    materialize_stage2_turn_output,
    validate_stage1_output,
    validate_stage2_output,
    validate_stage2_turn_output,
)

DEFAULT_STAGE1_RUN = REPO_ROOT / "outputs/annotation"
DEFAULT_INPUT = DATA_ROOT / "annotations/train_curated.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs/annotation/stage2_direct"
DEFAULT_PROMPT = PIPELINE / "prompts/STAGE2_turnby.txt"
DEFAULT_VALIDATION_RETRY_PROMPT = PIPELINE / "prompts/STAGE2_turnby_validation_retry.txt"
DEFAULT_METADATA = DATA_ROOT / "annotations/design_metadata.json"
DEFAULT_ASSET_ROOT = DATA_ROOT / "images/crello_images"
DEFAULT_GT_ROOT = DATA_ROOT / "images/crello_images_revised"
DEFAULT_ENV_FILE = PIPELINE / ".env"
FORMAT_VERSION = 3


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


def _api(
    key: str,
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    raw_response: bool = False,
    timeout: int = 180,
) -> Any:
    request_headers = {"Authorization": f"Bearer {key}"}
    request_headers.update(headers or {})
    request = urllib.request.Request(
        url, data=data, method=method, headers=request_headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            if raw_response:
                return raw
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"OpenAI API HTTP {exc.code}: "
            f"{exc.read().decode('utf-8', errors='replace')}"
        ) from exc


def _contexts(args: argparse.Namespace) -> dict[str, Any]:
    rows = runner._load_rows(args.input)
    metadata = runner._load_metadata_records(args.metadata)
    contexts: dict[str, Any] = {}
    for row in rows:
        normalized = normalize_input_row(
            row,
            input_base=args.input.parent.resolve(),
            crello_image_root=args.asset_root,
            crello_gt_root=args.gt_root,
        )
        context, matched = runner._enrich_context_metadata(
            dict(normalized.context), metadata.get(normalized.sample_id)
        )
        contexts[normalized.sample_id] = (context, normalized.gt_image, matched)
    return contexts


def _hash_object(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _archive(path: Path) -> None:
    if not path.exists():
        return
    root = path.parent / f"{path.name}_archive"
    root.mkdir(parents=True, exist_ok=True)
    target = root / time.strftime("%Y%m%d_%H%M%S")
    suffix = 1
    while target.exists():
        target = root / f"{time.strftime('%Y%m%d_%H%M%S')}_{suffix}"
        suffix += 1
    path.rename(target)


def _input_ids(args: argparse.Namespace) -> list[str]:
    ids = []
    for position, row in enumerate(runner._load_rows(args.input)):
        value = row.get("id", row.get("design_id")) if isinstance(row, Mapping) else None
        if not isinstance(value, (str, int)) or not str(value):
            raise ValueError(f"input row {position} has no id")
        ids.append(str(value))
    if len(ids) != len(set(ids)):
        raise ValueError("input contains duplicate ids")
    return ids


def _selected_ids(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    all_ids = _input_ids(args)
    selected = all_ids[args.offset:] if args.limit is None else all_ids[args.offset : args.offset + args.limit]
    if not selected:
        raise ValueError("no Stage2 samples selected")
    return all_ids, selected


def _load_key(path: Path, name: str) -> str:
    if os.environ.get(name, "").strip():
        return os.environ[name].strip()
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if separator and key.strip() == name:
            value = value.strip().strip("\"'")
            if value:
                return value
            break
    raise RuntimeError(f"{name} is not configured in the environment or {path}")


def _identity(args: argparse.Namespace) -> dict[str, Any]:
    stage1 = args.stage1_run / "stage1.json"
    if not stage1.is_file():
        raise FileNotFoundError(stage1)
    return {
        "format_version": FORMAT_VERSION,
        "transport": "openai_chat_completions_direct_lazy",
        "model": args.model,
        "reasoning_effort": args.reasoning_effort or "default",
        "image_max_side": args.image_max_side,
        "max_completion_tokens": args.max_completion_tokens,
        "input": str(args.input),
        "input_sha256": _sha256(args.input),
        "prompt": str(args.prompt),
        "prompt_sha256": _sha256(args.prompt),
        "stage1_run": str(args.stage1_run),
        "stage1_sha256": _sha256(stage1),
        "offset": args.offset,
        "limit": args.limit,
    }


def _manifest(args: argparse.Namespace) -> dict[str, Any]:
    path = args.output_root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"build Stage2 first: {path}")
    manifest = _read_json(path)
    identity = _identity(args)
    if manifest.get("identity") != identity or manifest.get("run_fingerprint") != _hash_object(identity):
        raise RuntimeError("Stage2 input/prompt/Stage1/config changed; run build --rebuild")
    return manifest


def _sample_inputs(
    args: argparse.Namespace, contexts: Mapping[str, Any], sample_id: str
) -> tuple[dict[str, Any], dict[str, Any], str, list[str], bool]:
    if sample_id not in contexts:
        raise ValueError(f"input context missing: {sample_id}")
    context, gt, matched = contexts[sample_id]
    sample_dir = args.stage1_run / "samples" / sample_id
    stage1 = validate_stage1_output(_read_json(sample_dir / "stage1.json"), context)
    render = _read_json(sample_dir / "render.json")
    states = render.get("canvas_states")
    expected_groups = [int(item["group_id"]) for item in stage1["execution_order"]]
    if not isinstance(states, list) or len(states) != len(expected_groups) + 1:
        raise ValueError(f"render state count mismatch: {sample_id}")
    if render.get("group_ids") != expected_groups:
        raise ValueError(f"render group order mismatch: {sample_id}")
    paths = [str(gt), *(str(item) for item in states)]
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return context, stage1, str(gt), paths[1:], bool(matched)


def _record(sample_id: str, turn_id: int, group_id: int) -> dict[str, Any]:
    return {
        "custom_id": f"{sample_id}__turn_{turn_id:03d}__group_{group_id}",
        "sample_id": sample_id,
        "turn_id": turn_id,
        "group_id": group_id,
    }


def _required_retry_mentions(validation_error: str) -> str:
    match = re.search(r"missing current element IDs \[([^]]+)]", validation_error)
    if match is None:
        return "No additional literal element reference was identified."
    element_ids = re.findall(r"\d+", match.group(1))
    mentions = ", ".join(f"`(element {element_id})`" for element_id in element_ids)
    return f"The regenerated layout_instruction must contain these literal references: {mentions}."


def build(args: argparse.Namespace) -> None:
    output = args.output_root
    if output.exists():
        if not args.rebuild:
            manifest = _manifest(args)
            print(f"build resume samples={manifest['sample_count']} requests={manifest['request_count']}")
            return
        _archive(output)
    output.mkdir(parents=True)
    all_ids, selected = _selected_ids(args)
    contexts = _contexts(args)
    records: list[dict[str, Any]] = []
    metadata_matches = 0
    for position, sample_id in enumerate(selected, 1):
        _, stage1, _, _, matched = _sample_inputs(args, contexts, sample_id)
        metadata_matches += int(matched)
        records.extend(
            _record(sample_id, turn_id, int(entry["group_id"]))
            for turn_id, entry in enumerate(stage1["execution_order"])
        )
        if position % 1000 == 0:
            print(f"build validated={position}/{len(selected)}", flush=True)
    identity = _identity(args)
    _write_json(output / "turn_manifest.json", {"records": records})
    _write_json(output / "manifest.json", {
        "identity": identity,
        "run_fingerprint": _hash_object(identity),
        "api_key_env": args.api_key_env,
        "all_sample_count": len(all_ids),
        "sample_count": len(selected),
        "sample_ids": selected,
        "request_count": len(records),
        "metadata_match_count": metadata_matches,
        "request_materialization": "lazy_per_turn",
    })
    print(f"built samples={len(selected)} requests={len(records)} lazy=true")


def _request(
    args: argparse.Namespace,
    record: Mapping[str, Any],
    contexts: Mapping[str, Any],
    cache: dict[str, Any],
    validation_error: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    sample_id, turn_id = str(record["sample_id"]), int(record["turn_id"])
    if sample_id not in cache:
        cache[sample_id] = _sample_inputs(args, contexts, sample_id)
    context, stage1, gt, states, _ = cache[sample_id]
    prompt = build_stage2_turnby_prompt_request(context, stage1, gt, states, turn_id, args.prompt)
    if prompt.prompt.count("<image>") != len(prompt.image_paths):
        raise ValueError(f"prompt/image mismatch: {record['custom_id']}")
    image_urls = [runner._image_data_url(Path(path), max_side=args.image_max_side) for path in prompt.image_paths]
    body = runner._completion_payload(
        "openai", args.model, runner._user_message(prompt.prompt, image_urls),
        args.max_completion_tokens,
        json_schema=build_stage2_turn_json_schema(context, stage1, turn_id),
        json_schema_name="stage2_turn_plan",
    )
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    effective_prompt = prompt.prompt
    if validation_error is not None:
        retry_text = Template(
            args.validation_retry_prompt.read_text(encoding="utf-8")
        ).substitute(
            validation_error=validation_error,
            required_element_mentions=_required_retry_mentions(validation_error),
        )
        body["messages"][0]["content"].append({"type": "text", "text": retry_text})
        effective_prompt = f"{effective_prompt}\n\n{retry_text}"
    meta = {
        **dict(record),
        "image_paths": list(prompt.image_paths),
        "prompt_image_count": prompt.prompt.count("<image>"),
        "prompt_sha256": hashlib.sha256(effective_prompt.encode()).hexdigest(),
        "validation_retry_error": validation_error,
    }
    return {"custom_id": record["custom_id"], "body": body}, meta, context, stage1


def inspect_requests(args: argparse.Namespace) -> None:
    manifest = _manifest(args)
    records = _read_json(args.output_root / "turn_manifest.json")["records"]
    contexts, summaries = _contexts(args), []
    cache: dict[str, Any] = {}
    for record in records[: args.inspect_turns]:
        request, meta, _, _ = _request(args, record, contexts, cache)
        summaries.append({
            **meta,
            "model": request["body"]["model"],
            "reasoning_effort": request["body"].get("reasoning_effort", "default"),
            "message_count": len(request["body"]["messages"]),
            "response_format_type": request["body"]["response_format"]["type"],
        })
    path = args.output_root / "inspection/request_summary.json"
    _write_json(path, {"run_fingerprint": manifest["run_fingerprint"], "api_called": False, "turns": summaries})
    print(f"inspected turns={len(summaries)} api_called=false path={path}")


def _candidate(response: Mapping[str, Any]) -> Any:
    content = response["choices"][0]["message"]["content"]
    return json.loads(content) if isinstance(content, str) else content


def _turn_from_response(response: Mapping[str, Any], context: Mapping[str, Any], stage1: Mapping[str, Any], turn_id: int) -> dict[str, Any]:
    return materialize_stage2_turn_output(_candidate(response), context, stage1, turn_id)


def _valid_turn(path: Path, context: Mapping[str, Any], stage1: Mapping[str, Any], turn_id: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return validate_stage2_turn_output(_read_json(path), context, stage1, turn_id)
    except Exception:
        return None


def _paths(output: Path, record: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    custom_id, sample_id, turn_id = str(record["custom_id"]), str(record["sample_id"]), int(record["turn_id"])
    return (
        output / "raw" / f"{custom_id}.json",
        output / "samples" / sample_id / "turns" / f"turn_{turn_id:03d}.json",
        output / "request_meta" / f"{custom_id}.json",
    )


def _post(key: str, request: Mapping[str, Any], timeout: int, attempts: int) -> dict[str, Any]:
    error = None
    for attempt in range(attempts):
        try:
            return _api(
                key, "https://api.openai.com/v1/chat/completions", method="POST",
                data=json.dumps(request["body"]).encode(),
                headers={"Content-Type": "application/json"}, timeout=timeout,
            )
        except Exception as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2**attempt, 8))
    assert error is not None
    raise error


def run(args: argparse.Namespace) -> None:
    manifest, output = _manifest(args), args.output_root
    records = _read_json(output / "turn_manifest.json")["records"]
    contexts, cache = _contexts(args), {}
    for sample_id in manifest["sample_ids"]:
        cache[sample_id] = _sample_inputs(args, contexts, sample_id)
    pending, resumed = [], 0
    for record in records:
        _, turn_path, _ = _paths(output, record)
        context, stage1, _, _, _ = cache[str(record["sample_id"])]
        if _valid_turn(turn_path, context, stage1, int(record["turn_id"])) is None:
            pending.append(record)
        else:
            resumed += 1
    key = _load_key(args.env_file, args.api_key_env)
    print(
        "direct start "
        f"requests={len(records)} resumed_valid={resumed} pending={len(pending)} "
        f"concurrency={args.concurrency}",
        flush=True,
    )
    failures, source_counts, completed = [], {"api": 0, "raw_resume": 0}, resumed

    def execute(record: Mapping[str, Any]) -> str:
        raw_path, turn_path, meta_path = _paths(output, record)
        sample_id, turn_id, custom_id = str(record["sample_id"]), int(record["turn_id"]), str(record["custom_id"])
        context, stage1, _, _, _ = cache[sample_id]
        validation_error = None
        if raw_path.is_file():
            try:
                _write_json(turn_path, _turn_from_response(_read_json(raw_path), context, stage1, turn_id))
                return "raw_resume"
            except Exception as exc:
                validation_error = str(exc)
                archive = output / "invalid_raw" / custom_id
                archive.mkdir(parents=True, exist_ok=True)
                raw_path.rename(archive / f"{time.time_ns()}.json")
        request, meta, _, _ = _request(
            args, record, contexts, cache, validation_error=validation_error
        )
        _write_json(meta_path, meta)
        response = _post(key, request, args.timeout, args.attempts)
        _write_json(raw_path, response)
        _write_json(turn_path, _turn_from_response(response, context, stage1, turn_id))
        return "api"

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(execute, record): record for record in pending}
        for future in concurrent.futures.as_completed(futures):
            record = futures[future]
            try:
                source_counts[future.result()] += 1
            except Exception as exc:
                failure = {"custom_id": record["custom_id"], "error": str(exc)}
                failures.append(failure)
                _write_json(output / "errors" / f"{record['custom_id']}.json", failure)
            completed += 1
            if completed % 10 == 0 or completed == len(records):
                print(f"direct progress={completed}/{len(records)} failures={len(failures)}", flush=True)
    _write_json(output / "transport_report.json", {
        "run_fingerprint": manifest["run_fingerprint"], "request_count": len(records),
        "completed_before_run": resumed, "source_counts": source_counts, "failures": failures,
    })
    if failures:
        raise SystemExit(2)


def materialize(args: argparse.Namespace) -> None:
    manifest, output = _manifest(args), args.output_root
    records = _read_json(output / "turn_manifest.json")["records"]
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_sample.setdefault(str(record["sample_id"]), []).append(record)
    contexts, complete, incomplete, invalid, valid_count = _contexts(args), [], [], [], 0
    for sample_id in manifest["sample_ids"]:
        context, stage1, _, _, _ = _sample_inputs(args, contexts, sample_id)
        turns = {}
        for record in by_sample[sample_id]:
            raw_path, turn_path, _ = _paths(output, record)
            turn_id = int(record["turn_id"])
            turn = _valid_turn(turn_path, context, stage1, turn_id)
            if turn is None and raw_path.is_file():
                try:
                    turn = _turn_from_response(_read_json(raw_path), context, stage1, turn_id)
                    _write_json(turn_path, turn)
                except Exception as exc:
                    invalid.append({"custom_id": record["custom_id"], "error": str(exc)})
            if turn is not None:
                turns[turn_id], valid_count = turn, valid_count + 1
        expected = len(stage1["execution_order"])
        if set(turns) != set(range(expected)):
            incomplete.append({"sample_id": sample_id, "expected_turns": expected, "valid_turn_ids": sorted(turns)})
            continue
        stage2 = validate_stage2_output({"turn_plans": [turns[i] for i in range(expected)]}, context, stage1)
        _write_json(output / "samples" / sample_id / "stage2.json", stage2)
        complete.append(sample_id)
    report = {
        "run_fingerprint": manifest["run_fingerprint"], "request_count": len(records),
        "valid_turns": valid_count, "invalid": invalid,
        "complete_samples": complete, "incomplete_samples": incomplete,
    }
    _write_json(output / "validation_report.json", report)
    print(f"materialized valid_turns={valid_count}/{len(records)} complete_samples={len(complete)}/{len(manifest['sample_ids'])} invalid={len(invalid)}")
    if invalid or incomplete:
        raise SystemExit(2)


def merge(args: argparse.Namespace) -> None:
    manifest = _manifest(args)
    _, ids = _selected_ids(args)
    if manifest["sample_ids"] != ids:
        raise RuntimeError("Stage2 sample selection differs from its manifest")
    contexts = _contexts(args)
    staging = args.output_root / f".final_staging_{time.time_ns()}"
    staging.mkdir(parents=True)
    aggregate = []
    try:
        for position, sample_id in enumerate(ids, 1):
            source = args.output_root / "samples" / sample_id / "stage2.json"
            context, stage1, _, _, _ = _sample_inputs(args, contexts, sample_id)
            stage2 = validate_stage2_output(_read_json(source), context, stage1)
            sample_dir = staging / "samples" / sample_id
            _write_json(sample_dir / "stage2.json", stage2)
            for name in ("stage1.json", "render.json", "cumulative_renders"):
                target, link = args.stage1_run / "samples" / sample_id / name, sample_dir / name
                link.symlink_to(target.resolve(), target_is_directory=target.is_dir())
            aggregate.append({"design_id": sample_id, **stage2})
            if position % 1000 == 0:
                print(f"merge validated={position}/{len(ids)}", flush=True)
        _write_json(staging / "stage2.json", aggregate)
        _write_json(staging / "manifest.json", {
            "format_version": FORMAT_VERSION, "sample_count": len(ids),
            "request_count": manifest["request_count"], "sample_ids": ids,
            "run_fingerprint": manifest["run_fingerprint"],
            "stage1_run": str(args.stage1_run), "stage1_sha256": _sha256(args.stage1_run / "stage1.json"),
            "input": str(args.input), "input_sha256": _sha256(args.input),
            "prompt": str(args.prompt), "prompt_sha256": _sha256(args.prompt),
        })
        final = args.output_root / "final"
        _archive(final)
        staging.rename(final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"merged samples={len(ids)} output={args.output_root / 'final'}")

def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("command", choices=("build", "inspect", "run", "materialize", "all", "merge"))
    result.add_argument("--stage1-run", type=Path, default=DEFAULT_STAGE1_RUN)
    result.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    result.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    result.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    result.add_argument(
        "--validation-retry-prompt", type=Path, default=DEFAULT_VALIDATION_RETRY_PROMPT
    )
    result.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    result.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    result.add_argument("--gt-root", type=Path, default=DEFAULT_GT_ROOT)
    result.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    result.add_argument("--api-key-env", default="OPENAI_API_KEY")
    result.add_argument("--model", default="gpt-5.6-luna")
    result.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    result.add_argument("--image-max-side", type=int, default=512)
    result.add_argument("--max-completion-tokens", type=int, default=4096)
    result.add_argument("--offset", type=int, default=0)
    result.add_argument("--limit", type=int)
    result.add_argument("--concurrency", type=int, default=3)
    result.add_argument("--timeout", type=int, default=600)
    result.add_argument("--attempts", type=int, default=3)
    result.add_argument("--inspect-turns", type=int, default=1)
    result.add_argument("--rebuild", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    for field in (
        "stage1_run", "input", "output_root", "prompt", "validation_retry_prompt",
        "metadata", "asset_root", "gt_root", "env_file",
    ):
        setattr(args, field, getattr(args, field).resolve())
    if args.offset < 0 or args.limit is not None and args.limit <= 0:
        raise ValueError("invalid offset/limit")
    if min(args.concurrency, args.attempts, args.inspect_turns) <= 0:
        raise ValueError("concurrency, attempts and inspect-turns must be positive")
    if args.command == "all":
        build(args)
        run(args)
        materialize(args)
        merge(args)
    else:
        {"build": build, "inspect": inspect_requests, "run": run, "materialize": materialize, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
