"""Event-driven dynamic replanning with versioned immutable state snapshots."""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from trace_plan.repair import ConflictDiagnosis, diagnose_unsat
from trace_plan.schema import (
    AvailabilityWindow,
    Dependency,
    DurationSpec,
    PlanRequest,
    ScheduleResult,
    SolverStatus,
    Task,
    TraceableValue,
    ValidationReport,
)
from trace_plan.solver import solve_plan
from trace_plan.validator import validate_schedule

_DEFAULT_MAX_HORIZON = 100_000


class ReplanEventType(str, Enum):
    """Supported dynamic disruption event types."""

    WORKER_UNAVAILABLE = "worker_unavailable"
    MACHINE_BREAKDOWN = "machine_breakdown"
    URGENT_TASK = "urgent_task"
    DEADLINE_CHANGE = "deadline_change"
    TASK_OVERRUN = "task_overrun"
    TASK_CANCELLATION = "task_cancellation"


class ReplanEvent(BaseModel):
    """Describes an operational disruption occurring at event_time."""

    event_type: ReplanEventType
    event_time: int = Field(ge=0)
    description: str = ""
    resource_id: str | None = None
    unavailable_until: int | None = Field(default=None, gt=0)
    capacity_reduction: int | None = Field(default=None, ge=1)
    task_id: str | None = None
    new_deadline: int | None = Field(default=None, gt=0)
    new_duration: DurationSpec | None = None
    extra_duration: int | None = Field(default=None, gt=0)
    urgent_task: Task | None = None
    urgent_dependencies: list[Dependency] = Field(default_factory=list)


class ScheduleSnapshot(BaseModel):
    """Immutable versioned snapshot of a validated schedule state."""

    model_config = ConfigDict(frozen=True)

    version: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    current_time: int = Field(ge=0, default=0)
    request: PlanRequest
    result: ScheduleResult
    validation: ValidationReport
    completed_task_ids: tuple[str, ...] = ()
    in_progress_task_ids: tuple[str, ...] = ()
    affected_task_ids: tuple[str, ...] = ()
    disrupted_task_count: int = 0
    total_shift: int = 0
    event: ReplanEvent | None = None


class ReplanOutcome(BaseModel):
    """Outcome of applying a dynamic event to a ScheduleSnapshot."""

    success: bool
    snapshot: ScheduleSnapshot | None = None
    failed_result: ScheduleResult | None = None
    failed_validation: ValidationReport | None = None
    diagnosis: ConflictDiagnosis | None = None
    used_minimal_disruption: bool = True
    affected_task_ids: list[str] = Field(default_factory=list)


def create_initial_snapshot(
    request: PlanRequest,
    result: ScheduleResult,
    validation: ValidationReport,
) -> ScheduleSnapshot:
    """Create immutable v1 snapshot from a validated static schedule."""
    if not validation.is_valid or result.status != SolverStatus.SAT:
        raise ValueError("Cannot create ScheduleSnapshot from an invalid or non-SAT schedule")
    return ScheduleSnapshot(
        version=1,
        current_time=0,
        request=request,
        result=result,
        validation=validation,
    )


def _subtract_interval(
    windows: list[AvailabilityWindow],
    block_start: int,
    block_end: int,
    horizon_cap: int,
) -> list[AvailabilityWindow]:
    """Remove [block_start, block_end) from resource availability windows."""
    base = windows or [AvailabilityWindow(start=0, end=horizon_cap)]
    out: list[AvailabilityWindow] = []
    for w in base:
        if block_end <= w.start or block_start >= w.end:
            out.append(w)
            continue
        if w.start < block_start:
            out.append(AvailabilityWindow(start=w.start, end=block_start))
        if block_end < w.end:
            out.append(AvailabilityWindow(start=block_end, end=w.end))
    return out


def _downstream_dependents(
    seed_ids: set[str],
    dependencies: list[Dependency],
) -> set[str]:
    adj: dict[str, list[str]] = defaultdict(list)
    for dep in dependencies:
        adj[dep.predecessor_id].append(dep.successor_id)

    visited = set(seed_ids)
    queue: deque[str] = deque(seed_ids)
    while queue:
        curr = queue.popleft()
        for nxt in adj.get(curr, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _compute_disruption(
    prev_result: ScheduleResult,
    new_result: ScheduleResult,
    cancelled_id: str | None = None,
) -> tuple[int, int]:
    prev_starts = {e.task_id: e.start for e in prev_result.entries}
    shifted = 0
    total_delta = 0
    for entry in new_result.entries:
        if entry.task_id in prev_starts:
            delta = abs(entry.start - prev_starts[entry.task_id])
            if delta > 0:
                shifted += 1
                total_delta += delta
    if cancelled_id and cancelled_id in prev_starts:
        shifted += 1
    return shifted, total_delta


def apply_replan_event(
    snapshot: ScheduleSnapshot,
    event: ReplanEvent,
    *,
    solver_timeout_ms: int = 5000,
) -> ReplanOutcome:
    """Apply an operational disruption to snapshot, re-solve, and globally re-validate."""
    req = snapshot.request.model_copy(deep=True)
    req.request_id = f"{snapshot.request.request_id}-v{snapshot.version + 1}"
    horizon_cap = req.horizon or _DEFAULT_MAX_HORIZON
    t_now = event.event_time

    prev_entries = {e.task_id: e for e in snapshot.result.entries}
    completed_ids: list[str] = []
    in_progress_ids: list[str] = []
    pending_ids: list[str] = []

    for task in req.tasks:
        ent = prev_entries.get(task.id)
        if ent is None:
            pending_ids.append(task.id)
        elif ent.end <= t_now:
            completed_ids.append(task.id)
        elif ent.start < t_now < ent.end:
            in_progress_ids.append(task.id)
        else:
            pending_ids.append(task.id)

    direct_affected: set[str] = set()
    cancelled_id: str | None = None

    # Apply event mutation to the cloned PlanRequest.
    if event.event_type in (ReplanEventType.WORKER_UNAVAILABLE, ReplanEventType.MACHINE_BREAKDOWN):
        if not event.resource_id:
            raise ValueError(f"{event.event_type.value} requires resource_id")
        res = next((r for r in req.resources if r.id == event.resource_id), None)
        if res is None:
            raise ValueError(f"Unknown resource_id '{event.resource_id}'")

        block_end = event.unavailable_until or horizon_cap
        if event.capacity_reduction is not None and event.capacity_reduction < res.capacity:
            res.capacity -= event.capacity_reduction
        else:
            res.availability = _subtract_interval(
                res.availability,
                t_now,
                block_end,
                horizon_cap,
            )

        for task in req.tasks:
            if any(r.resource_id == res.id for r in task.resource_requirements):
                if task.id in pending_ids:
                    direct_affected.add(task.id)

    elif event.event_type == ReplanEventType.URGENT_TASK:
        if event.urgent_task is None:
            raise ValueError("urgent_task event requires urgent_task")
        urgent = event.urgent_task.model_copy(deep=True)
        if urgent.release_time.value < t_now:
            urgent.release_time = TraceableValue(
                value=t_now,
                source_span=urgent.release_time.source_span,
            )
        req.tasks.append(urgent)
        req.dependencies.extend(event.urgent_dependencies)
        direct_affected.add(urgent.id)
        for dep in event.urgent_dependencies:
            direct_affected.add(dep.successor_id)

    elif event.event_type == ReplanEventType.DEADLINE_CHANGE:
        if not event.task_id or event.new_deadline is None:
            raise ValueError("deadline_change requires task_id and new_deadline")
        task = next((t for t in req.tasks if t.id == event.task_id), None)
        if task is None:
            raise ValueError(f"Unknown task_id '{event.task_id}'")
        task.deadline = TraceableValue(value=event.new_deadline)
        direct_affected.add(task.id)

    elif event.event_type == ReplanEventType.TASK_OVERRUN:
        if not event.task_id:
            raise ValueError("task_overrun requires task_id")
        task = next((t for t in req.tasks if t.id == event.task_id), None)
        if task is None:
            raise ValueError(f"Unknown task_id '{event.task_id}'")
        if event.new_duration is not None:
            task.duration = TraceableValue(
                value=event.new_duration,
                source_span=task.duration.source_span,
            )
        elif event.extra_duration is not None:
            cur = task.duration.value
            task.duration = TraceableValue(
                value=DurationSpec(
                    min_duration=cur.min_duration + event.extra_duration,
                    max_duration=cur.max_duration + event.extra_duration,
                ),
                source_span=task.duration.source_span,
            )
        else:
            raise ValueError("task_overrun requires new_duration or extra_duration")
        direct_affected.add(task.id)

    elif event.event_type == ReplanEventType.TASK_CANCELLATION:
        if not event.task_id:
            raise ValueError("task_cancellation requires task_id")
        cancelled_id = event.task_id
        if cancelled_id in completed_ids:
            raise ValueError(f"Cannot cancel already-completed task '{cancelled_id}'")
        direct_affected = _downstream_dependents({cancelled_id}, req.dependencies) - {cancelled_id}
        req.tasks = [t for t in req.tasks if t.id != cancelled_id]
        req.dependencies = [
            d
            for d in req.dependencies
            if d.predecessor_id != cancelled_id and d.successor_id != cancelled_id
        ]
        if cancelled_id in in_progress_ids:
            in_progress_ids.remove(cancelled_id)
        if cancelled_id in pending_ids:
            pending_ids.remove(cancelled_id)

    # Re-validate schema invariants after mutation
    req = PlanRequest.model_validate(req.model_dump())

    affected_all = _downstream_dependents(direct_affected, req.dependencies)
    completed_set = set(completed_ids)
    in_progress_set = set(in_progress_ids)

    def _solve_attempt(lock_unaffected_pending: bool) -> tuple[ScheduleResult, PlanRequest]:
        attempt_req = req.model_copy(deep=True)
        for task in attempt_req.tasks:
            ent = prev_entries.get(task.id)
            if task.id in completed_set or task.id in in_progress_set:
                if ent is not None:
                    task.fixed_start = ent.start
            else:
                # Pending or newly added task cannot start in the past
                if task.release_time.value < t_now:
                    task.release_time = TraceableValue(
                        value=t_now,
                        source_span=task.release_time.source_span,
                    )
                if lock_unaffected_pending and task.id not in affected_all and ent is not None:
                    task.fixed_start = ent.start
                else:
                    task.fixed_start = None
        return solve_plan(attempt_req, timeout_ms=solver_timeout_ms), attempt_req

    used_minimal = True
    res, solved_req = _solve_attempt(lock_unaffected_pending=True)
    if res.status == SolverStatus.UNSAT:
        # Retry allowing unaffected pending tasks to shift while keeping history locked.
        used_minimal = False
        res, solved_req = _solve_attempt(lock_unaffected_pending=False)

    if res.status != SolverStatus.SAT:
        diag = diagnose_unsat(solved_req, res) if res.status == SolverStatus.UNSAT else None
        return ReplanOutcome(
            success=False,
            failed_result=res,
            diagnosis=diag,
            used_minimal_disruption=used_minimal,
            affected_task_ids=sorted(affected_all),
        )

    validation = validate_schedule(solved_req, res)
    if not validation.is_valid:
        return ReplanOutcome(
            success=False,
            failed_result=res,
            failed_validation=validation,
            used_minimal_disruption=used_minimal,
            affected_task_ids=sorted(affected_all),
        )

    disrupted_count, total_shift = _compute_disruption(
        snapshot.result,
        res,
        cancelled_id=cancelled_id,
    )
    new_snap = ScheduleSnapshot(
        version=snapshot.version + 1,
        current_time=t_now,
        request=solved_req,
        result=res,
        validation=validation,
        completed_task_ids=tuple(completed_ids),
        in_progress_task_ids=tuple(in_progress_ids),
        affected_task_ids=tuple(sorted(affected_all)),
        disrupted_task_count=disrupted_count,
        total_shift=total_shift,
        event=event,
    )
    return ReplanOutcome(
        success=True,
        snapshot=new_snap,
        used_minimal_disruption=used_minimal,
        affected_task_ids=sorted(affected_all),
    )
