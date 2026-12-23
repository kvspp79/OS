"""Unit tests for TRACE-Plan deterministic core: schema, Z3 solver, and validator."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trace_plan import (
    AvailabilityWindow,
    Dependency,
    DurationSpec,
    IntervalPolicy,
    PlanRequest,
    Resource,
    ScheduleEntry,
    ScheduleResult,
    SolverStatus,
    Task,
    TraceableValue,
    solve_plan,
    validate_schedule,
)
from trace_plan.schema import ResourceRequirement, SourceSpan


def _tv(val):
    return TraceableValue(value=val, source_span=SourceSpan(text=str(val)))


def _dur(lo: int, hi: int | None = None) -> TraceableValue[DurationSpec]:
    return TraceableValue(
        value=DurationSpec(min_duration=lo, max_duration=hi if hi is not None else lo),
        source_span=SourceSpan(text=f"{lo}-{hi or lo}"),
    )


def test_sat_schedule_with_dependencies_resources_and_windows() -> None:
    req = PlanRequest(
        request_id="req-sat-1",
        interval_policy=IntervalPolicy.WORST_CASE,
        resources=[
            Resource(
                id="r1",
                name="3D Printer",
                capacity=1,
                availability=[AvailabilityWindow(start=0, end=20)],
            )
        ],
        tasks=[
            Task(
                id="t1",
                name="Slice Model",
                duration=_dur(2, 3),  # resolves to 3 under WORST_CASE
                deadline=_tv(5),
            ),
            Task(
                id="t2",
                name="Print Part A",
                duration=_dur(4),
                resource_requirements=[ResourceRequirement(resource_id="r1", units=1)],
                deadline=_tv(12),
            ),
            Task(
                id="t3",
                name="Print Part B",
                duration=_dur(5),
                resource_requirements=[ResourceRequirement(resource_id="r1", units=1)],
                deadline=_tv(15),
            ),
        ],
        dependencies=[
            Dependency(predecessor_id="t1", successor_id="t2"),
            Dependency(predecessor_id="t1", successor_id="t3"),
        ],
    )

    result = solve_plan(req)
    assert result.status == SolverStatus.SAT
    assert len(result.entries) == 3

    report = validate_schedule(req, result)
    assert report.is_valid, f"Unexpected validation errors: {report.errors}"
    assert report.checked_constraints > 0


def test_interval_policies() -> None:
    spec = DurationSpec(min_duration=2, max_duration=5)
    assert spec.resolve(IntervalPolicy.BEST_CASE) == 2
    assert spec.resolve(IntervalPolicy.WORST_CASE) == 5
    assert spec.resolve(IntervalPolicy.MIDPOINT) == 4


def test_unsat_circular_dependency_produces_unsat_core() -> None:
    req = PlanRequest(
        request_id="req-cycle",
        tasks=[
            Task(id="t1", name="Task A", duration=_dur(2)),
            Task(id="t2", name="Task B", duration=_dur(2)),
        ],
        dependencies=[
            Dependency(predecessor_id="t1", successor_id="t2"),
            Dependency(predecessor_id="t2", successor_id="t1"),
        ],
    )

    result = solve_plan(req)
    assert result.status == SolverStatus.UNSAT
    assert "dep:t1->t2" in result.unsat_core_ids
    assert "dep:t2->t1" in result.unsat_core_ids
    assert len(result.unsat_explanations) >= 2

    report = validate_schedule(req, result)
    assert not report.is_valid


def test_unsat_resource_overload_produces_traceable_core() -> None:
    req = PlanRequest(
        request_id="req-overload",
        resources=[Resource(id="oven", name="Oven", capacity=1)],
        tasks=[
            Task(
                id="t1",
                name="Bake Bread",
                duration=_dur(4),
                deadline=_tv(5),
                resource_requirements=[ResourceRequirement(resource_id="oven", units=1)],
            ),
            Task(
                id="t2",
                name="Roast Vegetables",
                duration=_dur(4),
                deadline=_tv(5),
                resource_requirements=[ResourceRequirement(resource_id="oven", units=1)],
            ),
        ],
    )

    result = solve_plan(req)
    assert result.status == SolverStatus.UNSAT
    assert len(result.unsat_core_ids) > 0
    assert any("Oven" in exp or "deadline" in exp for exp in result.unsat_explanations)


def test_unsat_outside_availability_window() -> None:
    req = PlanRequest(
        request_id="req-avail",
        resources=[
            Resource(
                id="lab",
                name="Lab",
                capacity=1,
                availability=[AvailabilityWindow(start=10, end=15)],
            )
        ],
        tasks=[
            Task(
                id="t1",
                name="Experiment",
                duration=_dur(6),
                resource_requirements=[ResourceRequirement(resource_id="lab", units=1)],
            )
        ],
    )

    result = solve_plan(req)
    assert result.status == SolverStatus.UNSAT
    assert "avail:t1:lab" in result.unsat_core_ids


def test_unknown_status_never_accepted_by_validator() -> None:
    req = PlanRequest(
        request_id="req-unknown",
        tasks=[Task(id="t1", name="Task 1", duration=_dur(2))],
    )
    fake_unknown = ScheduleResult(
        request_id="req-unknown",
        status=SolverStatus.UNKNOWN,
        solve_time_ms=1.0,
        unknown_reason="timeout",
    )
    report = validate_schedule(req, fake_unknown)
    assert not report.is_valid
    assert any("UNKNOWN" in err for err in report.errors)


def test_validator_catches_tampered_schedule() -> None:
    req = PlanRequest(
        request_id="req-tamper",
        resources=[Resource(id="r1", name="Worker", capacity=1)],
        tasks=[
            Task(
                id="t1",
                name="Step 1",
                duration=_dur(3),
                resource_requirements=[ResourceRequirement(resource_id="r1", units=1)],
            ),
            Task(
                id="t2",
                name="Step 2",
                duration=_dur(3),
                resource_requirements=[ResourceRequirement(resource_id="r1", units=1)],
            ),
        ],
        dependencies=[Dependency(predecessor_id="t1", successor_id="t2")],
    )

    # Overlap both tasks on capacity-1 resource and violate dependency.
    bad_result = ScheduleResult(
        request_id="req-tamper",
        status=SolverStatus.SAT,
        solve_time_ms=0.5,
        entries=[
            ScheduleEntry(task_id="t1", start=0, end=3, duration=3),
            ScheduleEntry(task_id="t2", start=1, end=4, duration=3),
        ],
    )
    report = validate_schedule(req, bad_result)
    assert not report.is_valid
    assert any("Dependency violated" in e for e in report.errors)
    assert any("overloaded" in e for e in report.errors)


def test_schema_rejects_invalid_references() -> None:
    with pytest.raises(ValidationError):
        PlanRequest(
            request_id="bad-ref",
            tasks=[
                Task(
                    id="t1",
                    name="Task",
                    duration=_dur(2),
                    resource_requirements=[ResourceRequirement(resource_id="missing", units=1)],
                )
            ],
        )

    with pytest.raises(ValidationError):
        Dependency(predecessor_id="t1", successor_id="t1")
