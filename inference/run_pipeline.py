"""Orchestrator: planner -> predictor (N samples) -> judge, one group per turn.

    python inference/run_pipeline.py --out-dir runs/ours --first-n 10
    python inference/run_pipeline.py --out-dir runs/ours --optimized --concurrency 3 --claim

turn t:  the planner picks the next group of elements and writes a layout instruction for it,
         the predictor draws N candidate placements of that group, every candidate is rendered
         onto the current canvas, and the judge (GPT) picks one -- or rewrites the instruction and
         has the predictor draw again. The chosen canvas is the next turn's input.

The predictor runs in this process; the planner is its own HTTP server, launched here unless
`--planner-url` points at a running one. Every turn writes its exact inputs and outputs under
`<out-dir>/<index>_<design_id>/turn_NN/`, so any turn can be inspected without rerunning a model.

Two ways to run the same loop:

  standard     the pipeline as used for the paper's main results: every predictor draw prefills
               the whole conversation, the planner server runs the training forward.
  --optimized  the same models, prompts and sampling, with the hardware used better: the predictor
               and the planner keep each design's KV cache across draws, rounds and turns, the
               planner runs the stock forward, `--concurrency K` keeps K designs in flight in one
               process (they share the predictor through a lock), `--planner-url` takes several
               servers, and `--claim` lets several processes share one design list. Results are
               distributionally equivalent, not bitwise identical (bf16 rounding differs with the
               cache), so do not mix the two inside one comparison.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import random
import shutil
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _select_predictor_gpu(argv):
    """Pin this process to the predictor's GPU before anything imports torch."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return                                  # caller pinned it; respect that
    for i, a in enumerate(argv):
        if a == "--predictor-gpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if a.startswith("--predictor-gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = a.split("=", 1)[1]
            return
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


_select_predictor_gpu(sys.argv)

from common import design_data, parsing, paths, wrap_fit  # noqa: E402
from common import prompt_render as pr  # noqa: E402
from common.render_util import chunk, render_prediction  # noqa: E402
from judge import backends as judge_backends  # noqa: E402
from judge import cases as judge_cases  # noqa: E402
from judge import loop as judge_loop  # noqa: E402
from planner_client import PlannerClient  # noqa: E402

PREDICTOR_TOP_P = 0.95
PREDICTOR_RETRY_TEMPERATURE_MAX = 1.5
PLANNER_RETRY_TEMPERATURE_MAX = 1.2
JUDGE_MAX_ITERATIONS = 3
RANDOM_SEED = 0

# Which judge prompts each mode sends; recorded in run_config.json.
JUDGE_PROMPTS = {
    "select": [judge_loop.SELECT_PROMPT, judge_loop.FINAL_PROMPT],
    "validate": [judge_loop.VALIDATE_PROMPT, judge_loop.FINAL_PROMPT],
    "none": [],
    "random": [],
}


class _TaggedStream:
    """sys.stdout/stderr that prefixes each line with the design a worker thread is running.

    With several designs in flight their per-turn lines interleave. Lines are buffered per thread
    and written whole, so two workers never splice into one line. The main thread writes through.
    """

    def __init__(self, raw):
        self.raw = raw
        self.local = threading.local()
        self.lock = threading.Lock()

    def set_tag(self, tag):
        self.local.tag = tag
        self.local.buf = ""

    def write(self, text):
        tag = getattr(self.local, "tag", None)
        if not tag:
            return self.raw.write(text)
        buf = self.local.buf + text
        *lines, self.local.buf = buf.split("\n")
        if lines:
            with self.lock:
                self.raw.write("".join(f"[{tag}] {line}\n" for line in lines))
        return len(text)

    def flush(self):
        tag = getattr(self.local, "tag", None)
        if tag and self.local.buf:
            with self.lock:
                self.raw.write(f"[{tag}] {self.local.buf}")
            self.local.buf = ""
        self.raw.flush()

    def __getattr__(self, name):
        return getattr(self.raw, name)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(claims_dir: str, name: str) -> bool:
    """Take `name` for this process, atomically, unless a live process already has it.

    The claim is a file holding "<host> <pid>", created with O_EXCL so two processes cannot both
    win. A claim whose process is gone (a crash, or this run restarted) is taken over, which is
    what makes re-running the same command resume. A claim from another host is never broken.
    """
    os.makedirs(claims_dir, exist_ok=True)
    path = os.path.join(claims_dir, name)
    me = f"{socket.gethostname()} {os.getpid()}"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                host, pid = open(path).read().split()
            except (OSError, ValueError):
                return False
            if f"{host} {pid}" == me:
                return True
            if host == socket.gethostname() and not _alive(int(pid)):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
                continue
            return False
        os.write(fd, me.encode())
        os.close(fd)
        return True
    return False


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _dump(path: str, obj) -> None:
    _write(path, json.dumps(obj, ensure_ascii=False, indent=2))


def _sha256(path: str | None) -> str | None:
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if path else None


class LiveRetryRunner:
    """Lets the judge loop re-draw a group with this design's already-loaded predictor session."""

    def __init__(self, session, record, attrs, pred_accum, args):
        self.session = session
        self.record = record
        self.attrs = attrs
        self.pred_accum = pred_accum
        self.args = args

    def run(self, case, layout_instruction, *, n, temperature, out_dir):
        retry_plan = dict(case.plan)
        retry_plan["layout_instruction"] = layout_instruction
        raws, _prompt, _images, stats = self.session.sample(
            retry_plan, case.target_ids, n=n, temperature=temperature, top_p=PREDICTOR_TOP_P,
            accept=lambda text: parsing.is_usable_prediction(text, case.target_ids),
            max_rounds=self.args.predictor_rounds, batch=self.args.predictor_batch,
            temp_step=self.args.predictor_retry_temperature_step,
            temp_max=PREDICTOR_RETRY_TEMPERATURE_MAX,
            max_new_tokens=predictor_token_cap(self.record, case.target_ids,
                                               self.args.predictor_max_new_tokens),
            stop_on_truncation=self.args.predictor_stop_on_truncation,
            stop_when_placed=self.args.predictor_stop_when_placed)
        os.makedirs(out_dir, exist_ok=True)
        texts, renders, candidate_meta = [], [], []
        for k, raw in enumerate(raws):
            cand = parsing.sanitize_prediction(raw, case.target_ids, self.record, self.attrs)
            wrap_fit.widen(cand, case.target_ids, self.record,
                           canvas_width=self.record.canvas_width)
            path = os.path.join(out_dir, f"retry_cand_{k}.png")
            render_prediction(self.pred_accum + chunk(cand.line), self.record).save(path)
            texts.append(cand.line)
            renders.append(path)
            candidate_meta.append({"predictor_plan": retry_plan, "raw": raw})
        result = {
            "case": case.label,
            "layout_instruction_before": case.plan.get("layout_instruction", ""),
            "layout_instruction_after": layout_instruction,
            "elements": case.target_ids,
            "raw": raws, "texts": texts, "renders": renders,
            "candidate_meta": candidate_meta,
            "temperature": temperature, "stats": stats,
        }
        _dump(os.path.join(out_dir, "retry.json"), result)
        return result


# Output tokens one placement takes, measured on 16,572 predictor draws: a text element is
# 82 on average and never above 90 (it carries the typography), an image element 32 (p95 34).
TEXT_PLACEMENT_TOKENS = 90
IMAGE_PLACEMENT_TOKENS = 35
AUTO_CAP_MIN, AUTO_CAP_MAX = 2048, 8192


def predictor_token_cap(record, target_ids, setting) -> int:
    """`max_new_tokens` for one predictor turn: a number, or "auto" to size it to the group.

    A fixed 2048 cannot hold a big group -- 37 elements, mostly text, need ~3,000 tokens -- so every
    draw is cut mid-JSON and rejected. "auto" gives the group what its placements need with a
    margin, and never less than 2048, so turns that fitted before are decoded exactly as before.
    """
    if setting != "auto":
        return int(setting)
    n_text = sum(not record.is_image(i) for i in target_ids)
    need = TEXT_PLACEMENT_TOKENS * n_text + IMAGE_PLACEMENT_TOKENS * (len(target_ids) - n_text)
    return min(AUTO_CAP_MAX, max(AUTO_CAP_MIN, math.ceil(need * 1.25) + 256))


_TEXT_ATTRS: dict | None = None


def gt_text_attrs(record) -> dict[int, dict]:
    """Ground-truth typography per text element, used to repair a partial text prediction.

    A text element missing any of font / font_size / color / ... is dropped silently by the
    renderer's schema, so filling the attributes a draw left out keeps a nearly-good prediction
    from losing the element entirely. Read from `test_text_attrs.json` (built from the crello test
    split by `data_construction/build_test_text_attrs.py`); a design not listed there gets the
    generic defaults (`parsing.TEXT_DEFAULTS`).
    """
    global _TEXT_ATTRS
    if _TEXT_ATTRS is None:
        if os.path.exists(paths.TEXT_ATTRS_JSON):
            with open(paths.TEXT_ATTRS_JSON, encoding="utf-8") as fh:
                _TEXT_ATTRS = json.load(fh)
        else:
            print(f"[text-attrs] {paths.TEXT_ATTRS_JSON} not found; using generic defaults")
            _TEXT_ATTRS = {}
    return {int(i): a for i, a in (_TEXT_ATTRS.get(record.design_id) or {}).items()}


def _plans_md(record, log, out_dir) -> str:
    """One readable file with every turn's plan."""
    out = [f"# {record.design_id}  ({record.canvas_width}x{record.canvas_height}, "
           f"{len(record.element_ids)} elements)\n"]
    for entry in log:
        t = entry["turn"]
        try:
            plan = json.load(open(os.path.join(out_dir, f"turn_{t:02d}", "planner_plan.json")))
        except Exception:
            continue
        tp, forced = plan["turn_plan"], plan.get("forced")
        out.append(f"\n## turn {t:02d} — group {tp['group_id']} · {tp['role']}"
                   f"{'  **[PLANNER FALLBACK]**' if forced else ''}\n")
        out.append(f"- elements: {tp['elements']}  → placed {entry['placed']}, "
                   f"remaining {entry['remaining']}")
        out.append(f"- chosen candidate {entry['chosen']} ({entry['judge_mode']}), "
                   f"coverage {entry['coverage']}")
        if plan.get("repairs"):
            out.append(f"- repairs: {plan['repairs']}")
        out.append(f"\n**layout_instruction**\n\n> {tp['layout_instruction']}\n")
        r = tp.get("rationale") or {}
        for k in ("why_this_group", "why_now", "why_this_layout"):
            if r.get(k):
                out.append(f"- *{k}*: {r[k]}")
    return "\n".join(out) + "\n"


def _accepted_instruction(sdir: str, plan: dict) -> str:
    """The layout instruction the committed draw of a finished turn was made under.

    A judge retry re-draws the group under a rewritten instruction, and the turn the predictor
    keeps is that retry's user turn, not the planner's. judge.json names the accepted file: a
    top-level cand_k.png is the planner's pool, iteration_NN/retry/retry_cand_k.png a retry's.
    """
    import re

    acc = (json.load(open(os.path.join(sdir, "judge.json"), encoding="utf-8"))
           .get("accepted_png") or "")
    m = re.search(r"/(iteration_\d+)/retry/retry_cand_\d+\.png$", acc)
    if not m:
        return plan["layout_instruction"]
    retry = json.load(open(os.path.join(sdir, m.group(1), "retry", "retry.json"), encoding="utf-8"))
    return retry["layout_instruction_after"]


def _replay_branch(record, session, branch: dict, args, out_dir: str, attrs: dict) -> dict:
    """Turns 0..branch["turn"] of a finished run, committed from its files instead of generated.

    For the error-recovery experiment (`--branch-spec`): a finished design is continued from one of
    its turns with a given canvas committed there. Each replayed turn rebuilds the planner and
    predictor conversations as the live loop would have, and the rebuilt prompts must equal the
    run's own planner_prompt.txt and predictor_prompt.txt, so drift fails loudly. At the branch
    turn the commit is `branch["start"]` -- the run's own choice, or another candidate of the same
    pool -- with the canvas the run rendered for it.
    """
    src, k, start = branch["source_dir"], int(branch["turn"]), branch["start"]
    remaining = list(record.element_ids)
    used_group_ids: set[int] = set()
    planner_turns: list[dict] = []
    pred_accum, canvas_path = "", None
    log: list[dict] = []
    stalled = fallbacks = 0
    for turn in range(k + 1):
        sdir = os.path.join(src, f"turn_{turn:02d}")
        tdir = os.path.join(out_dir, f"turn_{turn:02d}")
        os.makedirs(tdir, exist_ok=True)
        if turn == 0:
            user_text, images = pr.planner_first_turn(record, prompt_name=pr.PLANNER_FIRST,
                                                      title=not args.no_title)
        else:
            user_text, images = pr.planner_continue_turn(record, remaining, canvas_path,
                                                         prompt_name=pr.PLANNER_CONTINUE)
        if user_text != open(os.path.join(sdir, "planner_prompt.txt"), encoding="utf-8").read():
            raise RuntimeError(f"branch replay: turn {turn} planner prompt differs from {sdir}")
        src_plan = json.load(open(os.path.join(sdir, "planner_plan.json"), encoding="utf-8"))
        plan = src_plan["turn_plan"]
        target = plan["elements"]
        planner_turns.append({"user_text": user_text, "images": images,
                              "assistant_text": json.dumps({"turn_plan": plan}, ensure_ascii=False)})
        _write(os.path.join(tdir, "planner_prompt.txt"), user_text)
        _dump(os.path.join(tdir, "planner_images.json"), images)
        shutil.copyfile(os.path.join(sdir, "planner_raw.txt"), os.path.join(tdir, "planner_raw.txt"))
        _dump(os.path.join(tdir, "planner_plan.json"), {**src_plan, "replayed_from": sdir})

        pred_text, _ = session._build_turn(plan, target)
        if pred_text != open(os.path.join(sdir, "predictor_prompt.txt"), encoding="utf-8").read():
            raise RuntimeError(f"branch replay: turn {turn} predictor prompt differs from {sdir}")
        _write(os.path.join(tdir, "predictor_prompt.txt"), pred_text)
        if turn < k:
            text = open(os.path.join(sdir, "accepted.txt"), encoding="utf-8").read()
            png, instruction, what = (os.path.join(sdir, "canvas.png"),
                                      _accepted_instruction(sdir, plan), "run")
        else:
            text, png, instruction, what = (start["text"], start["png"],
                                            start["layout_instruction"], start["kind"])
        pred_accum += chunk(text)
        _write(os.path.join(tdir, "accepted.txt"), text)
        canvas_path = os.path.join(tdir, "canvas.png")
        shutil.copyfile(png, canvas_path)
        session.replay(dict(plan, layout_instruction=instruction), target, text, canvas_path)

        placed = [e["index"] for e in parsing.sanitize_prediction(text, target, record, attrs).elements]
        before = len(remaining)
        remaining = [i for i in remaining if i not in set(placed)]
        used_group_ids.add(plan["group_id"])
        stalled = stalled + 1 if len(remaining) == before else 0
        _dump(os.path.join(tdir, "branch.json"),
              {"replayed": what, "source_turn": sdir, "committed_png": png,
               "layout_instruction": instruction,
               **({"start": start} if turn == k else {})})
        log.append({
            "turn": turn, "group_id": plan["group_id"], "role": plan["role"],
            "elements": target, "placed": placed, "forced": src_plan.get("forced"),
            "retries": src_plan.get("retries"), "repairs": src_plan.get("repairs", []),
            "chosen": None, "judge_mode": f"replayed:{what}", "coverage": [],
            "remaining": len(remaining), "seconds": 0.0,
        })
        print(f"  turn {turn:02d}  group {plan['group_id']} {plan['role']:<20} "
              f"elems={target} replayed:{what} remaining={len(remaining)}")
        if stalled >= 2 and remaining:
            forced_e = min(remaining)
            remaining.remove(forced_e)
            fallbacks += 1
            print(f"  turn {turn:02d}  no progress twice; dropping element {forced_e}")
    return {"next_turn": k + 1, "remaining": remaining, "used_group_ids": used_group_ids,
            "planner_turns": planner_turns, "pred_accum": pred_accum, "canvas_path": canvas_path,
            "log": log, "stalled": stalled, "fallbacks": fallbacks}


def run_design(record, session_factory, planner: PlannerClient | None, judge_backend,
               args, out_dir: str) -> dict:
    session = session_factory(record)
    try:
        return _run_design(record, session, planner, judge_backend, args, out_dir)
    finally:
        session.close()        # frees this design's KV now rather than at garbage collection


def _plan_turn(record, turn, tdir, planner, args, *, remaining, used_group_ids, planner_turns,
               canvas_path, group, static):
    """(plan, repairs, retries, forced) for this turn, from the planner or a supplied plan."""
    if static is not None:
        # --static-plans: every turn's plan was written up front, before any canvas existed
        plan = copy.deepcopy(static[turn])
        _dump(os.path.join(tdir, "planner_plan.json"),
              {"turn_plan": plan, "repairs": [], "retries": 0, "forced": False, "static": True})
        return plan, [], 0, False

    if group is not None:
        # --group-plans: the group is supplied; the planner writes only rationale and instruction
        user_text, images = (
            pr.groupgiven_first_turn(record, group, title=not args.no_title) if turn == 0
            else pr.groupgiven_continue_turn(record, group, canvas_path))
    elif turn == 0:
        user_text, images = pr.planner_first_turn(
            record, prompt_name=pr.PLANNER_FIRST_NOREF if args.no_references else pr.PLANNER_FIRST,
            title=not args.no_title)
    else:
        user_text, images = pr.planner_continue_turn(record, remaining, canvas_path,
                                                     prompt_name=pr.PLANNER_CONTINUE)
    missing = [p for p in images if not os.path.exists(p)]
    if missing:
        raise RuntimeError(
            f"turn {turn}: {len(missing)} planner image(s) missing, first={missing[0]!r}. "
            "Paths are resolved by the planner server process, so they must be absolute.")
    planner_turns.append({"user_text": user_text, "images": images})
    _write(os.path.join(tdir, "planner_prompt.txt"), user_text)
    _dump(os.path.join(tdir, "planner_images.json"), images)

    plan, repairs, raw, retries = None, [], "", 0
    # A plan missing its layout_instruction parses fine but hands the predictor a placeholder, so it
    # is re-drawn like a parse failure. `partial` keeps the best incomplete plan: if the retries run
    # out it beats forced_plan, which would discard the model's grouping as well.
    partial = None
    for attempt in range(args.planner_retries + 1):
        # Attempt 0 is greedy. Retries must leave 0.0 -- a greedy re-draw is the same string -- and
        # each one widens further, because a failure tends to be a property of the turn.
        temp = 0.0 if attempt == 0 else min(
            args.planner_retry_temperature + args.planner_retry_temperature_step * (attempt - 1),
            PLANNER_RETRY_TEMPERATURE_MAX)
        try:
            raw = planner.plan(record.design_id, planner_turns, temperature=temp)
        except Exception as exc:
            raw = ""
            repairs.append(f"http:{exc}")
        plan, rep = (parsing.parse_groupgiven_plan(raw, group) if group is not None
                     else parsing.parse_turn_plan(raw, remaining=remaining,
                                                  used_group_ids=used_group_ids, turn=turn))
        repairs += rep
        retries = attempt
        if plan and plan.get("_complete", True):
            break
        if plan and partial is None:
            partial = plan
        plan = None
    if plan is None and partial is not None:
        plan = partial
        repairs.append("kept incomplete plan after retries")
    forced = False
    if plan is None:
        if group is not None:
            # the group is still the supplied one; only its instruction is a placeholder
            plan = {"group_id": group["group_id"], "role": group["role"],
                    "elements": list(group["elements"]),
                    "rationale": {k: "" for k in parsing.RATIONALE_KEYS},
                    "layout_instruction": f"Place the elements of this {group['role']} "
                                          "sensibly on the canvas."}
        else:
            plan = parsing.forced_plan(remaining, used_group_ids, record, turn)
        forced = True
    _write(os.path.join(tdir, "planner_raw.txt"), raw)
    _dump(os.path.join(tdir, "planner_plan.json"),
          {"turn_plan": plan, "repairs": repairs, "retries": retries, "forced": forced})
    planner_turns[-1]["assistant_text"] = (
        parsing.groupgiven_reply(plan) if group is not None
        else json.dumps({"turn_plan": plan}, ensure_ascii=False))
    return plan, repairs, retries, forced


def _run_design(record, session, planner, judge_backend, args, out_dir: str) -> dict:
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    _dump(os.path.join(out_dir, "meta.json"), record.meta())

    # fills only the text attributes a draw left out (see parsing.sanitize_prediction)
    attrs = gt_text_attrs(record) if args.text_attrs == "gt" else {}

    remaining = list(record.element_ids)
    used_group_ids: set[int] = set()
    planner_turns: list[dict] = []
    pred_accum = ""
    canvas_path: str | None = None
    log: list[dict] = []
    fallbacks = 0
    # --group-plans / --static-plans: one turn per supplied group, and an element a turn fails to
    # place is left unplaced rather than handed back to a later turn
    groups = args.group_plans_map[record.design_id] if args.group_plans_map else None
    static = args.static_plans_map[record.design_id] if args.static_plans_map else None
    max_turns = (len(groups) if groups is not None
                 else len(static) if static is not None
                 else len(record.element_ids) + 4)
    stalled = 0
    resampled = 0        # predictor draws thrown away for not parsing into a full placement
    short_turns = 0      # turns that ran out of resampling budget and kept a bad draw
    start_turn = 0
    branch = args.branch_map.get(record.design_id) if args.branch_map else None
    if branch is not None:
        st = _replay_branch(record, session, branch, args, out_dir, attrs)
        start_turn, remaining, used_group_ids = st["next_turn"], st["remaining"], st["used_group_ids"]
        planner_turns, pred_accum, canvas_path = st["planner_turns"], st["pred_accum"], st["canvas_path"]
        log, stalled, fallbacks = st["log"], st["stalled"], st["fallbacks"]

    for turn in range(start_turn, max_turns):
        if not remaining:
            break
        tdir = os.path.join(out_dir, f"turn_{turn:02d}")
        os.makedirs(tdir, exist_ok=True)
        t0 = time.time()

        # ---------------------------------------------------------------- planner
        plan, repairs, retries, forced = _plan_turn(
            record, turn, tdir, planner, args, remaining=remaining, used_group_ids=used_group_ids,
            planner_turns=planner_turns, canvas_path=canvas_path,
            group=groups[turn] if groups is not None else None, static=static)
        fallbacks += forced
        target = plan["elements"]

        # ---------------------------------------------------------------- predictor
        # Draws that do not place every element of the group are re-drawn. An element missing from
        # every draw stays unplaced this turn: it returns to `remaining` and the planner gets
        # another turn at it, and after two turns with no progress the loop drops it.
        cands, pred_text, pred_images, sample_stats = session.sample(
            plan, target, n=args.n,
            temperature=args.predictor_temperature, top_p=PREDICTOR_TOP_P,
            accept=lambda t: parsing.is_usable_prediction(t, target),
            max_rounds=args.predictor_rounds, batch=args.predictor_batch,
            temp_step=args.predictor_retry_temperature_step,
            temp_max=PREDICTOR_RETRY_TEMPERATURE_MAX,
            max_new_tokens=predictor_token_cap(record, target, args.predictor_max_new_tokens),
            stop_on_truncation=args.predictor_stop_on_truncation,
            stop_when_placed=args.predictor_stop_when_placed,
        )
        _write(os.path.join(tdir, "predictor_prompt.txt"), pred_text)
        _dump(os.path.join(tdir, "predictor_images.json"), pred_images)
        resampled += sample_stats["rejected"]
        short_turns += 1 if sample_stats["short"] else 0

        parsed, renders, widened = [], [], []
        for k, c in enumerate(cands):
            # the model's own draw, kept for audit -- everything downstream uses the corrected one
            _write(os.path.join(tdir, f"cand_{k}.raw.txt"), c)
            cand = parsing.sanitize_prediction(c, target, record, attrs)
            # a box too narrow for its text gets shredded into extra lines by wrap-to-fit;
            # widening is done BEFORE the render so the judge compares corrected candidates
            widened.append(wrap_fit.widen(cand, target, record, canvas_width=record.canvas_width))
            # after widening: the judge reads this file next to the picture
            _write(os.path.join(tdir, f"cand_{k}.txt"), cand.line)
            parsed.append(cand)
            p = os.path.join(tdir, f"cand_{k}.png")
            render_prediction(pred_accum + chunk(cand.line), record).save(p)
            renders.append(p)

        if any(widened):
            _dump(os.path.join(tdir, "wrap_fix.json"),
                  {"threshold": wrap_fit.DEFAULT_THRESHOLD,
                   "candidates": {str(k): v for k, v in enumerate(widened) if v}})
            unresolved = [c for v in widened for c in v if not c["resolved"]]
            if unresolved:
                print(f"    [wrap] {len(unresolved)} element(s) still wrapping after widening: "
                      f"{[(c['index'], c['ratio_after']) for c in unresolved]}")
        _dump(os.path.join(tdir, "cand_meta.json"),
              {"distinct": len(set(c.line for c in parsed)),
               "candidates": [c.meta() for c in parsed]})

        # ---------------------------------------------------------------- judge
        run_root = os.path.dirname(out_dir)
        if args.judge_mode in ("none", "random"):
            # `none` commits the single draw, which isolates the predictor; `random` draws N and
            # takes one blindly, which isolates what the judge's SELECTION is worth. Seeded per
            # (design, turn) so --resume reproduces a full run's choices.
            if args.judge_mode == "random":
                pick = random.Random(f"{RANDOM_SEED}|{record.design_id}|{turn}").randrange(len(parsed))
            else:
                pick = 0
            review = {"history": [], "iterations": [], "forced_final": None}
            accepted_text, accepted_png = parsed[pick].line, renders[pick]
            accepted_meta = {"predictor_plan": plan, "original_candidate": pick}
            jmode = "no_judge" if args.judge_mode == "none" else "random"
        else:
            case = judge_cases.load_case(run_root, os.path.basename(out_dir), f"turn_{turn:02d}")
            if case is None:
                raise RuntimeError(f"could not build judge case for {record.design_id} turn {turn}")
            for candidate in case.candidates:
                candidate.meta["predictor_plan"] = plan
                candidate.meta["original_candidate"] = candidate.k
            retry_runner = LiveRetryRunner(session, record, attrs, pred_accum, args)
            # `validate` shows prompt 08 one candidate and asks accept-or-retry; `select` shows
            # prompt 06 the whole pool and asks it to rank. Both end at prompt 07 when the rounds
            # run out, choosing among the per-round candidates.
            validate = args.judge_mode == "validate"
            review = judge_loop.run_iterative_case(
                case,
                judge_loop.load_prompt(judge_loop.VALIDATE_PROMPT if validate
                                       else judge_loop.SELECT_PROMPT),
                judge_loop.load_prompt(judge_loop.FINAL_PROMPT),
                judge_backend, run_root,
                retry_runner=retry_runner, retry_n=1 if validate else 5,
                retry_temperature=args.predictor_temperature,
                max_iterations=JUDGE_MAX_ITERATIONS)
            jmode = "validate_08_07" if validate else "iterative_06_07"
            accepted_text = review["accepted_text"]
            accepted_png = review["accepted_png"]
            accepted_meta = review.get("accepted_meta") or {}
        best = parsing.sanitize_prediction(accepted_text, target, record, attrs)
        # The judge hands back TEXT, so `best` is a fresh object; re-applying the widening keeps the
        # committed box the corrected one. Idempotent: an already-wide box is not flagged.
        wrap_fit.widen(best, target, record, canvas_width=record.canvas_width)
        chosen = accepted_meta.get("original_candidate")
        _dump(os.path.join(tdir, "judge.json"),
              {"chosen": chosen, "pool": list(range(len(parsed))), "mode": jmode,
               "history": review["history"],
               "forced_final": bool(review.get("forced_final")),
               "accepted_png": accepted_png,
               "coverage": [c.coverage for c in parsed]})
        if review["iterations"]:
            first_prompt_path = os.path.join(tdir, "iteration_01", "prompt.txt")
            if os.path.exists(first_prompt_path):
                _write(os.path.join(tdir, "judge_prompt.txt"),
                       open(first_prompt_path, encoding="utf-8").read())
            _write(os.path.join(tdir, "judge_raw.txt"), review["iterations"][0].get("raw", ""))

        # ---------------------------------------------------------------- commit
        pred_accum += chunk(best.line)
        _write(os.path.join(tdir, "accepted.txt"), best.line)
        canvas_path = os.path.join(tdir, "canvas.png")
        shutil.copyfile(accepted_png, canvas_path)
        session.replay(accepted_meta.get("predictor_plan") or plan, target, best.line, canvas_path)

        placed = [e["index"] for e in best.elements]
        before = len(remaining)
        remaining = [i for i in remaining if i not in set(placed)]
        used_group_ids.add(plan["group_id"])
        stalled = stalled + 1 if len(remaining) == before else 0

        log.append({
            "turn": turn, "group_id": plan["group_id"], "role": plan["role"],
            "elements": target, "placed": placed, "forced": forced, "retries": retries,
            "repairs": repairs, "chosen": chosen, "judge_mode": jmode,
            "coverage": [round(c.coverage, 3) for c in parsed],
            "predictor_max_new_tokens": sample_stats.get("max_new_tokens"),
            "truncated": sample_stats.get("truncated", 0),
            "stopped_when_placed": sample_stats.get("stopped_when_placed", 0),
            "oom_split": sample_stats.get("oom_split", 0),
            # prompt tokens the first predictor call of this turn took from the KV cache / prefilled
            "prefix_cached": sample_stats.get("prefix_cached"),
            "prefilled": sample_stats.get("prefilled"),
            "remaining": len(remaining),
            "seconds": round(time.time() - t0, 1),
        })
        if groups is not None or static is not None:
            log[-1]["left_unplaced"] = [e for e in target if e not in set(placed)]
        flag = "  [PLANNER FALLBACK]" if forced else (f"  [retry x{retries}]" if retries else "")
        print(f"  turn {turn:02d}  group {plan['group_id']} {plan['role']:<20} "
              f"elems={target} chosen={chosen}({jmode}) remaining={len(remaining)}{flag}")

        if stalled >= 2 and remaining and groups is None and static is None:
            forced_e = min(remaining)
            remaining.remove(forced_e)
            fallbacks += 1
            print(f"  turn {turn:02d}  no progress twice; dropping element {forced_e}")

    _write(os.path.join(out_dir, "plans.md"), _plans_md(record, log, out_dir))
    _write(os.path.join(out_dir, "prediction.txt"), pred_accum)
    render_prediction(pred_accum, record).save(os.path.join(out_dir, "final.png"))
    summary = {
        "design_id": record.design_id,
        "turns": len(log), "n_elements": len(record.element_ids),
        "assigned": len(record.element_ids) - len(remaining),
        "unassigned": remaining, "fallbacks": fallbacks,
        "resampled": resampled, "short_turns": short_turns,
        "seconds": round(time.time() - t_start, 1),
    }
    _dump(os.path.join(out_dir, "log.json"), {"summary": summary, "turns": log})
    return summary


def _check_served(args):
    """Abort if a planner server answers with a different model than --planner-model names."""
    import urllib.request

    for url in (args.planner_urls if args.planner_model else []):
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=20) as r:
                health = json.load(r)
        except Exception as exc:
            raise SystemExit(f"planner unreachable at {url}: {exc}")
        served = health.get("model", "")
        if os.path.abspath(served) != os.path.abspath(args.planner_model):
            raise SystemExit(f"planner at {url} serves {served!r} but --planner-model is "
                             f"{args.planner_model!r}; restart the server or drop the flag")
        print(f"[planner] {url} serving {served}; prefix cache {health.get('prefix_cache')}")


def _load_plans(path: str, ids: list[str], records: dict, flag: str) -> dict:
    """{design_id: [plan, ...]} for --group-plans / --static-plans, checked against the records."""
    plans = json.load(open(path, encoding="utf-8"))
    for did in ids:
        if did not in plans:
            raise SystemExit(f"{flag}: no plans for {did}")
        n_el = len(records[did].element_ids)
        members = [e for g in plans[did] for e in g["elements"]]
        if len(members) != len(set(members)) or not set(members) <= set(range(n_el)):
            raise SystemExit(f"{flag}: {did} has a duplicated or unknown element id")
        if len(members) != n_el:
            print(f"[{flag}] {did}: {n_el - len(members)} element(s) in no group, left unplaced")
    return plans


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- which designs
    ap.add_argument("--ids", nargs="*", default=None, help="design ids (default: the test split)")
    ap.add_argument("--cohort", default=None,
                    help="json naming the designs to run (`samples[].sample_id` or a bare id "
                         "list). Iteration stays in test-split order; --start/--first-n then slice "
                         "within the cohort")
    ap.add_argument("--start", type=int, default=0, help="skip this many designs first")
    ap.add_argument("--first-n", type=int, default=0, help="run at most this many designs")
    # designs given as <layout-root>/<design>/layout.json with artwork under <asset-root>/<design>/
    ap.add_argument("--layout-root", default=None,
                    help="directory of <design>/layout.json to build designs from instead of the "
                         "test json; requires --asset-root")
    ap.add_argument("--asset-root", default=None,
                    help="directory of <design>/<asset>.png for --layout-root")
    ap.add_argument("--reference-json", default=paths.REFERENCE_JSON,
                    help="Top-5 retrieved references per design (default: the retriever's output "
                         "for the test split)")
    ap.add_argument("--no-references", action="store_true",
                    help="ablation: no reference designs at all -- drops the five pictures and the "
                         "prompt sections that describe them")
    ap.add_argument("--no-title", action="store_true",
                    help="give the planner no title: its first-turn prompt loses the "
                         "[DOCUMENT TITLE] section")
    ap.add_argument("--text-attrs", choices=("gt", "default"), default="gt",
                    help="what fills a text attribute a draw left out: the crello ground truth "
                         "(test_text_attrs.json) or generic defaults")
    # --- output
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", action="store_true", help="skip designs that have a final.png")
    ap.add_argument("--run-tag", default=None,
                    help="writes run_config.<tag>.json and planner_server.<tag>.log, so several "
                         "processes sharing one --out-dir keep their own")
    # --- execution
    ap.add_argument("--optimized", action="store_true",
                    help="prefix KV cache in the predictor and the planner, stock planner forward "
                         "(see the module docstring)")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="--optimized: designs in flight in this process, sharing the predictor")
    ap.add_argument("--claim", action="store_true",
                    help="--optimized: share the design list with other processes on the same "
                         "--out-dir; skip designs another live process has claimed")
    # --- planner
    ap.add_argument("--planner-model", default=None,
                    help=f"planner checkpoint (default: {paths.PLANNER_MODEL})")
    ap.add_argument("--planner-url", default=None,
                    help="use running planner server(s) instead of launching one; several, "
                         "comma-separated, spread the designs over them")
    ap.add_argument("--planner-gpu", type=int, default=1,
                    help="GPU for the planner server this script launches")
    ap.add_argument("--planner-port", type=int, default=18010)
    ap.add_argument("--planner-retries", type=int, default=10,
                    help="re-draws of a plan that does not parse (attempt 0 is greedy)")
    ap.add_argument("--planner-retry-temperature", type=float, default=0.7,
                    help="temperature of the first planner retry")
    ap.add_argument("--planner-retry-temperature-step", type=float, default=0.05,
                    help=f"added per later retry, up to {PLANNER_RETRY_TEMPERATURE_MAX}")
    ap.add_argument("--group-plans", default=None,
                    help="ablation: json {design_id: [{group_id, role, elements}, ...]} in "
                         "execution order. The planner (a group-given checkpoint) writes only the "
                         "rationale and layout instruction of each supplied group")
    ap.add_argument("--static-plans", default=None,
                    help="ablation: json {design_id: [turn_plan, ...]} in execution order, written "
                         "before any canvas existed. No planner is loaded or called")
    ap.add_argument("--branch-spec", default=None,
                    help="error-recovery experiment: json {design_id: {source_dir, turn, start: "
                         "{kind, text, png, layout_instruction}}}. Replays a finished run's turns "
                         "0..turn, commits `start` at `turn`, then continues live")
    # --- predictor
    ap.add_argument("--predictor-model", default=paths.PREDICTOR_MODEL)
    ap.add_argument("--predictor-gpu", type=int, default=0,
                    help="GPU for the predictor, loaded in this process")
    ap.add_argument("--n", type=int, default=5, help="predictor candidates per turn")
    ap.add_argument("--predictor-temperature", type=float, default=1.0)
    ap.add_argument("--predictor-batch", type=int, default=None,
                    help="draws per generate call (default: all --n at once). Lower it to cut peak "
                         "GPU memory; the draws are i.i.d. either way")
    ap.add_argument("--predictor-rounds", type=int, default=10,
                    help="rounds of re-drawing candidates that do not place the whole group")
    ap.add_argument("--predictor-retry-temperature-step", type=float, default=0.15,
                    help=f"added to the predictor temperature per resample round, up to "
                         f"{PREDICTOR_RETRY_TEMPERATURE_MAX}")
    ap.add_argument("--predictor-max-new-tokens", default="2048",
                    type=lambda v: v if v == "auto" else str(int(v)),
                    help="decode budget per draw: a number, or 'auto' to size it to the group "
                         "(90 per text + 35 per image element, x1.25 + 256, within 2048..8192)")
    ap.add_argument("--predictor-stop-on-truncation", action="store_true",
                    help="stop resampling a turn once every draw of a round hit the budget")
    ap.add_argument("--predictor-stop-when-placed", action="store_true",
                    help="end a draw once it has placed every element of the group")
    ap.add_argument("--predictor-oom-fallback", action="store_true",
                    help="when a batched generate runs out of GPU memory, draw those candidates "
                         "again one at a time instead of failing the design")
    # --- judge
    ap.add_argument("--judge-mode", choices=("select", "validate", "none", "random"),
                    default="select",
                    help="select: N candidates per round, ranked by prompt 06 (default). "
                         "validate: one candidate per round, prompt 08 accept-or-retry. "
                         "none: one candidate, no judge. random: N candidates, one picked "
                         "uniformly, no judge. validate and none force --n 1")
    args = ap.parse_args()

    args.planner_urls = [u.strip() for u in (args.planner_url or "").split(",") if u.strip()]
    if args.concurrency < 1:
        ap.error("--concurrency must be at least 1")
    if (args.concurrency > 1 or args.claim) and not args.optimized:
        ap.error("--concurrency and --claim are part of --optimized")
    if bool(args.layout_root) != bool(args.asset_root):
        ap.error("--layout-root and --asset-root must be given together")
    if args.static_plans and args.group_plans:
        ap.error("--static-plans and --group-plans are two different ablations")
    if args.branch_spec and (args.static_plans or args.group_plans or args.no_references
                             or args.no_title):
        ap.error("--branch-spec replays a full run; it takes no other ablation")
    if args.judge_mode in ("validate", "none") and args.n != 1:
        print(f"[judge] --judge-mode {args.judge_mode} draws one candidate; "
              f"using --n 1 instead of {args.n}")
        args.n = 1

    def _tagged(name):
        stem, ext = os.path.splitext(name)
        return f"{stem}.{args.run_tag}{ext}" if args.run_tag else name

    # Absolute, always: canvas paths are handed to the planner server, which runs with another cwd.
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.layout_root:
        from common import vision_config
        # registered so the predictor reads this artwork at the element ceiling, not the canvas one
        vision_config.register_element_root(args.asset_root)
        records = design_data.records_from_layout_json(
            args.layout_root, args.asset_root, args.ids, reference_json=args.reference_json)
        print(f"[layout] {args.layout_root}: {len(records)} designs, assets {args.asset_root}")
    else:
        records = design_data.load_records(args.ids, reference_json=args.reference_json)
    if args.no_references:
        for r in records.values():
            r.reference_paths = []
            r.reference_ids = []
        print(f"[refs] --no-references: references removed from {len(records)} designs")
    if args.no_title:
        for r in records.values():
            r.title = ""
        print(f"[title] --no-title: title removed from {len(records)} designs")

    ids = args.ids or list(records)
    # the index is the design's position in the split, not in this run, so a directory keeps the
    # same name whatever --start/--first-n slice produced it
    dataset_index = {d: i for i, d in enumerate(records)}
    if args.cohort:
        want = design_data.cohort_ids(args.cohort)
        absent = [d for d in want if d not in records]
        if absent:
            raise SystemExit(f"--cohort: {len(absent)} ids not among the designs, e.g. {absent[:3]}")
        ids = [d for d in ids if d in set(want)]
        print(f"[cohort] {os.path.basename(args.cohort)}: {len(want)} designs -> {len(ids)}")
    if args.start:
        ids = ids[args.start:]
    if args.first_n:
        ids = ids[: args.first_n]

    args.group_plans_map = (_load_plans(args.group_plans, ids, records, "--group-plans")
                            if args.group_plans else None)
    args.static_plans_map = (_load_plans(args.static_plans, ids, records, "--static-plans")
                             if args.static_plans else None)
    args.branch_map = None
    if args.branch_spec:
        args.branch_map = json.load(open(args.branch_spec, encoding="utf-8"))
        ids = [d for d in ids if d in args.branch_map]
        print(f"[branch] {args.branch_spec}: {len(ids)} designs continue from a replayed turn")
    planner_prompt_profile = ("static" if args.static_plans
                              else "group-given" if args.group_plans else "trained")

    if args.static_plans:
        planners = [None]                            # nothing to call
    elif args.planner_urls:
        planners = [PlannerClient(u) for u in args.planner_urls]
    else:
        from planner_session import ManagedPlanner
        managed = ManagedPlanner(gpu=args.planner_gpu, port=args.planner_port,
                                 model=args.planner_model or paths.PLANNER_MODEL,
                                 optimized=args.optimized,
                                 log_path=os.path.join(args.out_dir, _tagged("planner_server.log")))
        managed.wait_ready()
        planners = [PlannerClient(managed.url)]
    if not all(p.ready() for p in planners if p is not None):
        raise SystemExit("planner server not ready")
    _check_served(args)

    judge_backend = None
    if args.judge_mode in ("select", "validate"):
        judge_backend = judge_backends.OpenAIBackend()
    else:
        print(f"[judge] --judge-mode {args.judge_mode}: no judge calls")

    from predictor_session import QwenPredictorSession, load_predictor

    proc, model = load_predictor(args.predictor_model, device="cuda")
    # one generate at a time on this GPU: the sessions' KV caches are their own, but the model,
    # its activations and the peak memory are shared
    gpu_lock = threading.Lock()

    def make_session(r):
        return QwenPredictorSession(
            model, proc, r,
            first_prompt=pr.PREDICTOR_FIRST_NOREF if args.no_references else pr.PREDICTOR_FIRST,
            prefix_cache=args.optimized, gpu_lock=gpu_lock,
            oom_fallback=args.predictor_oom_fallback)

    first_prompt = pr.PLANNER_FIRST_NOREF if args.no_references else pr.PLANNER_FIRST
    planner_prompts = ((pr.PLANNER_GROUPGIVEN_FIRST, pr.PLANNER_GROUPGIVEN_CONTINUE)
                       if args.group_plans else (first_prompt, pr.PLANNER_CONTINUE))
    predictor_prompts = (pr.PREDICTOR_FIRST_NOREF if args.no_references else pr.PREDICTOR_FIRST,
                         pr.PREDICTOR_CONTINUE)
    _dump(os.path.join(args.out_dir, _tagged("run_config.json")), {
        "argv": sys.argv,
        "optimized": args.optimized, "concurrency": args.concurrency, "claim": args.claim,
        "n": args.n, "n_designs": len(ids),
        "predictor_model": os.path.abspath(args.predictor_model),
        "planner_model": args.planner_model or (None if args.planner_urls else paths.PLANNER_MODEL),
        "planner_urls": args.planner_urls,
        "planner_prompt_profile": planner_prompt_profile,
        "planner_gpu": args.planner_gpu, "predictor_gpu": args.predictor_gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "planner_retries": args.planner_retries,
        "planner_retry_temperatures": [
            round(min(args.planner_retry_temperature + args.planner_retry_temperature_step * i,
                      PLANNER_RETRY_TEMPERATURE_MAX), 3)
            for i in range(args.planner_retries)],
        "predictor_temperature": args.predictor_temperature,
        "predictor_top_p": PREDICTOR_TOP_P,
        "predictor_rounds": args.predictor_rounds,
        "predictor_retry_temperatures": [
            round(min(args.predictor_temperature + args.predictor_retry_temperature_step * i,
                      PREDICTOR_RETRY_TEMPERATURE_MAX), 3)
            for i in range(args.predictor_rounds)],
        "predictor_batch": args.predictor_batch,
        "predictor_max_new_tokens": args.predictor_max_new_tokens,
        "predictor_stop_on_truncation": args.predictor_stop_on_truncation,
        "predictor_stop_when_placed": args.predictor_stop_when_placed,
        "predictor_oom_fallback": args.predictor_oom_fallback,
        "judge_mode": args.judge_mode,
        "judge_model": judge_backends.MODEL if judge_backend else None,
        "judge_reasoning_effort": judge_backends.REASONING_EFFORT if judge_backend else None,
        "judge_max_iterations": JUDGE_MAX_ITERATIONS,
        "judge_prompts": JUDGE_PROMPTS[args.judge_mode],
        "random_seed": RANDOM_SEED if args.judge_mode == "random" else None,
        "reference_json": None if args.no_references else os.path.abspath(args.reference_json),
        "no_references": args.no_references,
        "no_title": args.no_title,
        "text_attrs": args.text_attrs,
        "cohort": args.cohort,
        "layout_root": args.layout_root, "asset_root": args.asset_root,
        "group_plans": args.group_plans, "group_plans_sha256": _sha256(args.group_plans),
        "static_plans": args.static_plans, "static_plans_sha256": _sha256(args.static_plans),
        "branch_spec": args.branch_spec, "branch_spec_sha256": _sha256(args.branch_spec),
        "prompt_sha256": {p: pr.prompt_sha256(p) for p in planner_prompts + predictor_prompts},
        "judge_prompt_sha256": {
            p: hashlib.sha256(judge_loop.load_prompt(p).encode()).hexdigest()
            for p in JUDGE_PROMPTS[args.judge_mode]},
    })

    summary_path = os.path.join(args.out_dir, "summary.jsonl")
    summary_lock = threading.Lock()
    if args.concurrency > 1:
        sys.stdout, sys.stderr = _TaggedStream(sys.stdout), _TaggedStream(sys.stderr)

    def append_summary(s):
        with summary_lock, open(summary_path, "a") as fh:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    def one(n, did):
        rec = records.get(did)
        out_dir = os.path.join(args.out_dir, f"{dataset_index.get(did, n - 1)}_{did}")
        if rec is None:
            print(f"[{n}/{len(ids)}] {did}: not found, skipping")
            return
        # Missing references are a data failure worth skipping for -- unless the run is the
        # ablation, where having none is the point.
        if not rec.reference_paths and not args.no_references:
            print(f"[{n}/{len(ids)}] {did}: no Top-5 references, skipping")
            append_summary({"design_id": did, "error": "no_references"})
            return
        if args.resume and os.path.exists(os.path.join(out_dir, "final.png")):
            print(f"[{n}/{len(ids)}] {did}: done already")
            return
        if args.claim and not claim(os.path.join(args.out_dir, "claims"), os.path.basename(out_dir)):
            return                                   # another process is on it, or finished it
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, _TaggedStream):
                stream.set_tag(f"{n}/{len(ids)} {did[:8]}")
        print(f"[{n}/{len(ids)}] {did}  {len(rec.element_ids)} elements")
        # a design keeps one planner server for all its turns, which is where its KV lives
        planner_k = planners[(n - 1) % len(planners)]
        try:
            s = run_design(rec, make_session, planner_k, judge_backend, args, out_dir)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            s = {"design_id": did, "error": f"{type(exc).__name__}: {exc}"}
        append_summary(s)
        print(f"      -> {s}")
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, _TaggedStream):
                stream.flush()
                stream.set_tag(None)

    if args.concurrency == 1:
        for n, did in enumerate(ids, 1):
            one(n, did)
    else:
        # designs start in split order; a worker takes the next one as soon as its last finishes
        with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
            for f in [pool.submit(one, n, did) for n, did in enumerate(ids, 1)]:
                f.result()


if __name__ == "__main__":
    main()
