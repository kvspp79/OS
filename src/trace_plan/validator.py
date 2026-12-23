"""Independent pure-Python schedule validator (zero Z3 dependencies)."""

from __future__ import annotations

from collections import defaultdict

from trace_plan.schema import (
    PlanRequest,
    ScheduleEntry,
    ScheduleResult,
    SolverStatus,
    ValidationReport,
)


def validate_schedule(request: PlanRequest, result: ScheduleResult) -> ValidationReport:
    """Independently verify every hard constraint on a candidate ScheduleResult."""
    errors: list[str] = []
    checked = 0

    if result.status != SolverStatus.SAT:
        errors.append(f"Schedule status is '{result.status.value}', not SAT")
        return ValidationReport(is_valid=False, errors=errors, checked_constraints=1)

    expected_tasks = {t.id: t for t in request.tasks}
    entry_by_id: dict[str, ScheduleEntry] = {}

    for entry in result.entries:
        if entry.task_id in entry_by_id:
            errors.append(f"Duplicate schedule entry for task '{entry.task_id}'")
        elif entry.task_id not in expected_tasks:
            errors.append(f"Unexpected task '{entry.task_id}' in schedule")
        else:
            entry_by_id[entry.task_id] = entry

    for task_id in expected_tasks:
        checked += 1
        if task_id not in entry_by_id:
            errors.append(f"Missing schedule entry for task '{task_id}'")

    if errors:
        return ValidationReport(is_valid=False, errors=errors, checked_constraints=checked)

    resources_by_id = {r.id: r for r in request.resources}
    resource_events: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for task_id, task in expected_tasks.items():
        entry = entry_by_id[task_id]
        expected_dur = task.duration.value.resolve(request.interval_policy)

        checked += 1
        if entry.duration != expected_dur:
            errors.append(
                f"Task '{task_id}' duration {entry.duration} != expected {expected_dur}"
            )

        checked += 1
        if entry.end != entry.start + entry.duration:
            errors.append(
                f"Task '{task_id}' end {entry.end} != start ({entry.start}) + duration ({entry.duration})"
            )

        checked += 1
        if entry.start < 0:
            errors.append(f"Task '{task_id}' has negative start time {entry.start}")

        checked += 1
        if entry.start < task.release_time.value:
            errors.append(
                f"Task '{task_id}' starts at {entry.start} before release time {task.release_time.value}"
            )

        if task.fixed_start is not None:
            checked += 1
            if entry.start != task.fixed_start:
                errors.append(
                    f"Task '{task_id}' starts at {entry.start} != fixed_start {task.fixed_start}"
                )

        if task.deadline is not None:
            checked += 1
            if entry.end > task.deadline.value:
                errors.append(
                    f"Task '{task_id}' ends at {entry.end} after deadline {task.deadline.value}"
                )

        if request.horizon is not None:
            checked += 1
            if entry.end > request.horizon:
                errors.append(
                    f"Task '{task_id}' ends at {entry.end} after horizon {request.horizon}"
                )

        for req in task.resource_requirements:
            res = resources_by_id[req.resource_id]
            resource_events[res.id].append((entry.start, req.units))
            resource_events[res.id].append((entry.end, -req.units))

            if res.availability:
                checked += 1
                in_window = any(
                    w.start <= entry.start and entry.end <= w.end for w in res.availability
                )
                if not in_window:
                    errors.append(
                        f"Task '{task_id}' [{entry.start}, {entry.end}) falls outside "
                        f"availability windows of resource '{res.id}'"
                    )

    for dep in request.dependencies:
        checked += 1
        pred = entry_by_id[dep.predecessor_id]
        succ = entry_by_id[dep.successor_id]
        if pred.end + dep.min_lag > succ.start:
            errors.append(
                f"Dependency violated: '{dep.predecessor_id}' ends at {pred.end} "
                f"(+lag {dep.min_lag}) > '{dep.successor_id}' start {succ.start}"
            )

    # Sweep-line resource capacity check (process -units before +units at same timestamp).
    for res_id, events in resource_events.items():
        res = resources_by_id[res_id]
        checked += 1
        events.sort(key=lambda item: (item[0], item[1]))
        active = 0
        for time_pt, delta in events:
            active += delta
            if active > res.capacity:
                errors.append(
                    f"Resource '{res_id}' overloaded at time {time_pt}: "
                    f"usage {active} > capacity {res.capacity}"
                )
                break

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        checked_constraints=checked,
    )
