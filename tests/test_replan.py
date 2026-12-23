"""Tests for dynamic event-driven replanning and immutable snapshots."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trace_plan import (
    DurationSpec,
    PipelineStatus,
    ReplanEvent,
    ReplanEventType,
    Task,
    TraceableValue,
    apply_replan_event,
    create_initial_snapshot,
    run_trace_plan,
)
from trace_plan.schema import ResourceRequirement


def _initial_snapshot():
    text = (
        "Resource Tech (capacity 2, available 0-40)\n"
        "Task t1 'Prep': 3 hours, uses Tech, deadline 6\n"
        "Task t2 'Build': 4 hours, after t1, uses Tech, deadline 15\n"
        "Task t3 'Verify': 2 hours, after t2, deadline 20"
    )
    out = run_trace_plan(text, request_id="dyn-base")
    assert out.status == PipelineStatus.VALID_SCHEDULE
    assert out.request and out.schedule and out.validation
    return create_initial_snapshot(out.request, out.schedule, out.validation)


def test_snapshot_is_immutable() -> None:
    snap = _initial_snapshot()
    with pytest.raises(ValidationError):
        snap.version = 99  # type: ignore[misc]


def test_machine_breakdown_and_urgent_task_chain() -> None:
    snap1 = _initial_snapshot()

    # Event 1 at t=3: t1 [0, 3) is completed; Tech breaks down from 3 to 7.
    ev1 = ReplanEvent(
        event_type=ReplanEventType.MACHINE_BREAKDOWN,
        event_time=3,
        resource_id="tech",
        unavailable_until=7,
    )
    res1 = apply_replan_event(snap1, ev1)
    assert res1.success and res1.snapshot is not None
    snap2 = res1.snapshot
    assert snap2.version == 2
    assert "t1" in snap2.completed_task_ids

    entries_v2 = {e.task_id: e for e in snap2.result.entries}
    assert entries_v2["t1"].start == 0
    assert entries_v2["t2"].start >= 7

    # Event 2 at t=7: Urgent task arrives requiring Tech, deadline 12.
    ev2 = ReplanEvent(
        event_type=ReplanEventType.URGENT_TASK,
        event_time=7,
        urgent_task=Task(
            id="t_urgent",
            name="Hotfix",
            duration=TraceableValue(value=DurationSpec(min_duration=2, max_duration=2)),
            release_time=TraceableValue(value=7),
            deadline=TraceableValue(value=12),
            resource_requirements=[ResourceRequirement(resource_id="tech", units=1)],
            priority=10,
        ),
    )
    res2 = apply_replan_event(snap2, ev2)
    assert res2.success and res2.snapshot is not None
    snap3 = res2.snapshot
    assert snap3.version == 3
    assert snap3.validation.is_valid
    assert any(e.task_id == "t_urgent" for e in snap3.result.entries)


def test_worker_unavailable_capacity_reduction() -> None:
    snap1 = _initial_snapshot()
    ev = ReplanEvent(
        event_type=ReplanEventType.WORKER_UNAVAILABLE,
        event_time=3,
        resource_id="tech",
        capacity_reduction=1,
    )
    out = apply_replan_event(snap1, ev)
    assert out.success and out.snapshot is not None
    assert out.snapshot.request.resources[0].capacity == 1
    assert out.snapshot.validation.is_valid


def test_task_overrun_locks_started_task_and_shifts_downstream() -> None:
    snap1 = _initial_snapshot()
    # At t=1, t1 [0, 3) is in progress and overruns to duration 5 (ends at 5).
    ev = ReplanEvent(
        event_type=ReplanEventType.TASK_OVERRUN,
        event_time=1,
        task_id="t1",
        extra_duration=2,
    )
    out = apply_replan_event(snap1, ev)
    assert out.success and out.snapshot is not None
    entries = {e.task_id: e for e in out.snapshot.result.entries}
    assert entries["t1"].start == 0
    assert entries["t1"].end == 5
    assert entries["t2"].start >= 5


def test_deadline_change_infeasible_reports_unsat() -> None:
    snap1 = _initial_snapshot()
    ev = ReplanEvent(
        event_type=ReplanEventType.DEADLINE_CHANGE,
        event_time=0,
        task_id="t3",
        new_deadline=4,  # t1(3) + t2(4) + t3(2) = 9 > 4 -> impossible
    )
    out = apply_replan_event(snap1, ev)
    assert not out.success
    assert out.diagnosis is not None


def test_task_cancellation_removes_task_and_dependencies() -> None:
    snap1 = _initial_snapshot()
    ev = ReplanEvent(
        event_type=ReplanEventType.TASK_CANCELLATION,
        event_time=3,
        task_id="t2",
    )
    out = apply_replan_event(snap1, ev)
    assert out.success and out.snapshot is not None
    ids = {e.task_id for e in out.snapshot.result.entries}
    assert ids == {"t1", "t3"}
    assert out.snapshot.validation.is_valid
