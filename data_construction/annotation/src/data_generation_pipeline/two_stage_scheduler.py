"""Bounded Stage 1 -> render -> Stage 2 scheduler for generation runs.

This module contains no model-specific code. Callers provide callbacks for Stage 1
inference, Stage 2 inference, checkpointing, and rendering. The scheduler enforces
the required lifecycle: launch/collect all Stage 1 first, checkpoint valid Stage 1
before any render wait, overlap CPU rendering with remaining Stage 1 completions,
wait for every eligible render at a global barrier, then run Stage 2 only for
samples whose Stage 1 and render artifacts are terminal-success.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, Sequence


class SampleStatus(str, Enum):
    PENDING = "pending"
    STAGE1_RUNNING = "stage1_running"
    STAGE1_FAILED = "stage1_failed"
    RENDER_DEFERRED = "render_deferred"
    RENDER_RUNNING = "render_running"
    RENDER_FAILED = "render_failed"
    READY_FOR_STAGE2 = "ready_for_stage2"
    STAGE2_RUNNING = "stage2_running"
    STAGE2_FAILED = "stage2_failed"
    SUCCEEDED = "succeeded"


@dataclass(frozen=True)
class TwoStageSample:
    row_index: int
    sample_id: str
    row: Mapping[str, Any]


@dataclass
class SampleRunState:
    sample: TwoStageSample
    status: SampleStatus = SampleStatus.PENDING
    stage1: Any | None = None
    render: Any | None = None
    stage2: Any | None = None
    error: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SchedulerConfig:
    model_workers: int = 4
    render_workers: int = 2
    render_queue_size: int = 4

    def __post_init__(self) -> None:
        if self.model_workers <= 0:
            raise ValueError("model_workers must be positive")
        if self.render_workers <= 0:
            raise ValueError("render_workers must be positive")
        if self.render_queue_size <= 0:
            raise ValueError("render_queue_size must be positive")


@dataclass(frozen=True)
class SchedulerManifest:
    model_workers: int
    render_workers: int
    render_queue_size: int
    stage1_started: int
    stage1_succeeded: int
    stage1_failed: int
    render_succeeded: int
    render_failed: int
    stage2_started: int
    stage2_succeeded: int
    stage2_failed: int
    deferred_render_count: int
    elapsed_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


Stage1Fn = Callable[[TwoStageSample], Any]
Stage2Fn = Callable[[TwoStageSample, Any, Any], Any]
RenderFn = Callable[[TwoStageSample, Any], Any]
CheckpointFn = Callable[[TwoStageSample, str, Any], None]
Stage2CompletedFn = Callable[[TwoStageSample], bool]
Stage2PrerequisiteFn = Callable[[TwoStageSample], tuple[Any, Any]]


_SENTINEL = object()


class _RenderDispatcher:
    def __init__(
        self,
        *,
        config: SchedulerConfig,
        states: dict[int, SampleRunState],
        render_fn: RenderFn,
        checkpoint_fn: CheckpointFn | None,
    ) -> None:
        self.config = config
        self.states = states
        self.render_fn = render_fn
        self.checkpoint_fn = checkpoint_fn
        self.ready_queue: queue.Queue[TwoStageSample | object] = queue.Queue(
            maxsize=config.render_queue_size
        )
        self.deferred: list[TwoStageSample] = []
        self.futures: dict[Future[Any], TwoStageSample] = {}
        self.completed_futures: list[tuple[Future[Any], TwoStageSample]] = []
        self.max_submitted_render_work = 0
        self.deferred_count = 0
        self._lock = threading.Lock()
        self._render_pool = ThreadPoolExecutor(max_workers=config.render_workers)
        self._dispatcher = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._dispatcher.start()

    def enqueue(self, sample: TwoStageSample) -> None:
        try:
            self.ready_queue.put_nowait(sample)
        except queue.Full:
            with self._lock:
                self.states[sample.row_index].status = SampleStatus.RENDER_DEFERRED
                self.deferred.append(sample)
                self.deferred_count += 1

    def close_and_wait(self) -> None:
        self.ready_queue.put(_SENTINEL)
        self._dispatcher.join()
        for future, sample in sorted(self.completed_futures, key=lambda item: item[1].row_index):
            state = self.states[sample.row_index]
            if state.status == SampleStatus.RENDER_FAILED:
                continue
            try:
                state.render = future.result()
            except BaseException as exc:  # noqa: BLE001 - isolate sample failures
                state.status = SampleStatus.RENDER_FAILED
                state.error = f"render failed: {exc}"
            else:
                state.status = SampleStatus.READY_FOR_STAGE2
                if self.checkpoint_fn is not None:
                    self.checkpoint_fn(sample, "render", state.render)
        self._render_pool.shutdown(wait=True)

    def _submit(self, sample: TwoStageSample) -> None:
        state = self.states[sample.row_index]
        state.status = SampleStatus.RENDER_RUNNING
        start = time.perf_counter()

        def task() -> Any:
            try:
                return self.render_fn(sample, state.stage1)
            finally:
                state.timings["render_seconds"] = time.perf_counter() - start

        self.futures[self._render_pool.submit(task)] = sample
        self.max_submitted_render_work = max(
            self.max_submitted_render_work,
            len(self.futures) + self.ready_queue.qsize() + len(self.deferred),
        )

    def _pop_next_deferred(self) -> TwoStageSample | None:
        with self._lock:
            if not self.deferred:
                return None
            self.deferred.sort(key=lambda sample: sample.row_index)
            return self.deferred.pop(0)

    def _collect_completed(self, *, block: bool) -> None:
        if not self.futures:
            return
        timeout = None if block else 0
        done, _ = wait(set(self.futures), timeout=timeout, return_when=FIRST_COMPLETED)
        for future in done:
            sample = self.futures.pop(future)
            self.completed_futures.append((future, sample))

    def _submit_while_capacity(self, pending: list[TwoStageSample]) -> None:
        while pending and len(self.futures) < self.config.render_workers:
            self._submit(pending.pop(0))

    def _dispatch_loop(self) -> None:
        pending: list[TwoStageSample] = []
        closing = False
        while not closing or pending or self.futures:
            self._collect_completed(block=bool(pending and len(self.futures) >= self.config.render_workers))
            self._submit_while_capacity(pending)
            while len(pending) < self.config.render_queue_size:
                deferred = self._pop_next_deferred()
                if deferred is None:
                    break
                pending.append(deferred)
            self._submit_while_capacity(pending)
            if closing:
                if not self.futures and not pending:
                    return
                continue
            try:
                item = self.ready_queue.get(timeout=0.01)
            except queue.Empty:
                continue
            if item is _SENTINEL:
                closing = True
                continue
            assert isinstance(item, TwoStageSample)
            if len(pending) < self.config.render_queue_size:
                pending.append(item)
            else:
                with self._lock:
                    self.states[item.row_index].status = SampleStatus.RENDER_DEFERRED
                    self.deferred.append(item)
                    self.deferred_count += 1


def run_two_stage_schedule(
    samples: Sequence[TwoStageSample] | Iterable[TwoStageSample],
    *,
    stage1_fn: Stage1Fn,
    render_fn: RenderFn,
    stage2_fn: Stage2Fn,
    config: SchedulerConfig | None = None,
    checkpoint_fn: CheckpointFn | None = None,
    stop_after_stage1: bool = False,
) -> tuple[list[SampleRunState], SchedulerManifest]:
    """Execute two-stage generation with Stage1/render overlap and Stage2 barrier.

    Stage 1 requests are submitted through the model worker pool for every sample.
    A valid Stage 1 result is checkpointed immediately and enqueued for rendering
    without waiting for older renders. Stage 2 starts only after all Stage 1 futures
    have completed and all eligible render futures have reached a terminal state.
    """

    config = config or SchedulerConfig()
    ordered_samples = sorted(list(samples), key=lambda sample: sample.row_index)
    states = {
        sample.row_index: SampleRunState(sample=sample, status=SampleStatus.PENDING)
        for sample in ordered_samples
    }
    started_at = time.perf_counter()
    dispatcher = _RenderDispatcher(
        config=config,
        states=states,
        render_fn=render_fn,
        checkpoint_fn=checkpoint_fn,
    )

    def run_stage1(sample: TwoStageSample) -> Any:
        state = states[sample.row_index]
        state.status = SampleStatus.STAGE1_RUNNING
        start = time.perf_counter()
        try:
            return stage1_fn(sample)
        finally:
            state.timings["stage1_seconds"] = time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=config.model_workers) as model_pool:
        stage1_futures = {
            model_pool.submit(run_stage1, sample): sample for sample in ordered_samples
        }
        for future in as_completed(stage1_futures):
            sample = stage1_futures[future]
            state = states[sample.row_index]
            try:
                state.stage1 = future.result()
            except BaseException as exc:  # noqa: BLE001 - isolate sample failures
                state.status = SampleStatus.STAGE1_FAILED
                state.error = f"stage1 failed: {exc}"
                continue
            if checkpoint_fn is not None:
                checkpoint_fn(sample, "stage1", state.stage1)
            dispatcher.enqueue(sample)

    dispatcher.close_and_wait()

    ready_samples = [
        state.sample
        for state in sorted(states.values(), key=lambda item: item.sample.row_index)
        if state.status == SampleStatus.READY_FOR_STAGE2
    ]

    def run_stage2(sample: TwoStageSample) -> Any:
        state = states[sample.row_index]
        state.status = SampleStatus.STAGE2_RUNNING
        start = time.perf_counter()
        try:
            return stage2_fn(sample, state.stage1, state.render)
        finally:
            state.timings["stage2_seconds"] = time.perf_counter() - start

    stage2_started = 0
    if not stop_after_stage1:
        stage2_started = len(ready_samples)
        with ThreadPoolExecutor(max_workers=config.model_workers) as model_pool:
            stage2_futures = {model_pool.submit(run_stage2, sample): sample for sample in ready_samples}
            for future in as_completed(stage2_futures):
                sample = stage2_futures[future]
                state = states[sample.row_index]
                try:
                    state.stage2 = future.result()
                except BaseException as exc:  # noqa: BLE001 - isolate sample failures
                    state.status = SampleStatus.STAGE2_FAILED
                    state.error = f"stage2 failed: {exc}"
                    continue
                state.status = SampleStatus.SUCCEEDED
                if checkpoint_fn is not None:
                    checkpoint_fn(sample, "stage2", state.stage2)

    state_list = [states[sample.row_index] for sample in ordered_samples]
    manifest = SchedulerManifest(
        model_workers=config.model_workers,
        render_workers=config.render_workers,
        render_queue_size=config.render_queue_size,
        stage1_started=len(ordered_samples),
        stage1_succeeded=sum(state.stage1 is not None for state in state_list),
        stage1_failed=sum(state.status == SampleStatus.STAGE1_FAILED for state in state_list),
        render_succeeded=sum(state.render is not None for state in state_list),
        render_failed=sum(state.status == SampleStatus.RENDER_FAILED for state in state_list),
        stage2_started=stage2_started,
        stage2_succeeded=sum(state.status == SampleStatus.SUCCEEDED for state in state_list),
        stage2_failed=sum(state.status == SampleStatus.STAGE2_FAILED for state in state_list),
        deferred_render_count=dispatcher.deferred_count,
        elapsed_seconds=time.perf_counter() - started_at,
    )
    return state_list, manifest


def run_stage2_resume_schedule(
    samples: Sequence[TwoStageSample] | Iterable[TwoStageSample],
    *,
    stage2_completed_fn: Stage2CompletedFn,
    prerequisite_fn: Stage2PrerequisiteFn,
    stage2_fn: Stage2Fn,
    config: SchedulerConfig | None = None,
    checkpoint_fn: CheckpointFn | None = None,
) -> tuple[list[SampleRunState], SchedulerManifest]:
    """Resume a Stage2-only run without revisiting completed sample artifacts.

    A durable final Stage2 checkpoint is the completion marker. Completed samples
    are marked successful after that single existence check; their Stage1 and
    render artifacts are not loaded or validated again. Prerequisites are loaded
    lazily inside workers only for samples that still need Stage2 work.
    """

    config = config or SchedulerConfig()
    ordered_samples = sorted(list(samples), key=lambda sample: sample.row_index)
    states = {
        sample.row_index: SampleRunState(sample=sample, status=SampleStatus.PENDING)
        for sample in ordered_samples
    }
    started_at = time.perf_counter()
    pending_samples: list[TwoStageSample] = []
    for sample in ordered_samples:
        state = states[sample.row_index]
        if stage2_completed_fn(sample):
            state.status = SampleStatus.SUCCEEDED
        else:
            pending_samples.append(sample)

    def run_stage2(sample: TwoStageSample) -> Any:
        state = states[sample.row_index]
        state.status = SampleStatus.STAGE2_RUNNING
        start = time.perf_counter()
        try:
            state.stage1, state.render = prerequisite_fn(sample)
            return stage2_fn(sample, state.stage1, state.render)
        finally:
            state.timings["stage2_seconds"] = time.perf_counter() - start

    with ThreadPoolExecutor(max_workers=config.model_workers) as model_pool:
        stage2_futures = {
            model_pool.submit(run_stage2, sample): sample for sample in pending_samples
        }
        for future in as_completed(stage2_futures):
            sample = stage2_futures[future]
            state = states[sample.row_index]
            try:
                state.stage2 = future.result()
            except BaseException as exc:  # noqa: BLE001 - isolate sample failures
                state.status = SampleStatus.STAGE2_FAILED
                state.error = f"stage2 failed: {exc}"
                continue
            state.status = SampleStatus.SUCCEEDED
            if checkpoint_fn is not None:
                checkpoint_fn(sample, "stage2", state.stage2)

    state_list = [states[sample.row_index] for sample in ordered_samples]
    prerequisite_successes = sum(
        state.stage1 is not None and state.render is not None for state in state_list
    )
    manifest = SchedulerManifest(
        model_workers=config.model_workers,
        render_workers=config.render_workers,
        render_queue_size=config.render_queue_size,
        stage1_started=0,
        stage1_succeeded=prerequisite_successes,
        stage1_failed=0,
        render_succeeded=prerequisite_successes,
        render_failed=0,
        stage2_started=len(pending_samples),
        stage2_succeeded=sum(
            state.status == SampleStatus.SUCCEEDED for state in state_list
        ),
        stage2_failed=sum(
            state.status == SampleStatus.STAGE2_FAILED for state in state_list
        ),
        deferred_render_count=0,
        elapsed_seconds=time.perf_counter() - started_at,
    )
    return state_list, manifest
