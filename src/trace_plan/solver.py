"""Trusted deterministic Z3 constraint encoder and solver for TRACE-Plan."""

from __future__ import annotations

import time
from collections import defaultdict

import z3

from trace_plan.schema import (
    ConstraintTrace,
    PlanRequest,
    ScheduleEntry,
    ScheduleResult,
    SolverStatus,
)


def _track(
    solver: z3.Solver,
    traces: dict[str, ConstraintTrace],
    constraint_id: str,
    expr: z3.BoolRef,
    *,
    category: str,
    description: str,
    task_ids: list[str] | None = None,
    resource_id: str | None = None,
) -> None:
    """Assert a constraint with a tracked label for unsat-core traceability."""
    traces[constraint_id] = ConstraintTrace(
        constraint_id=constraint_id,
        category=category,
        description=description,
        task_ids=task_ids or [],
        resource_id=resource_id,
    )
    solver.assert_and_track(expr, constraint_id)


def solve_plan(request: PlanRequest, timeout_ms: int = 5000) -> ScheduleResult:
    """Encode a validated PlanRequest into Z3 constraints and solve within timeout_ms."""
    t0 = time.perf_counter()

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.set("unsat_core", True)

    traces: dict[str, ConstraintTrace] = {}
    start_vars: dict[str, z3.ArithRef] = {}
    end_vars: dict[str, z3.ArithRef] = {}
    durations: dict[str, int] = {}

    resources_by_id = {r.id: r for r in request.resources}
    resource_users: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for task in request.tasks:
        dur = task.duration.value.resolve(request.interval_policy)
        durations[task.id] = dur
        s = z3.Int(f"start_{task.id}")
        e = s + dur
        start_vars[task.id] = s
        end_vars[task.id] = e

        _track(
            solver,
            traces,
            f"nonneg:{task.id}",
            s >= 0,
            category="non_negative",
            description=f"Task '{task.name}' ({task.id}) must start at or after time 0",
            task_ids=[task.id],
        )

        rel = task.release_time.value
        if rel > 0:
            _track(
                solver,
                traces,
                f"rel:{task.id}",
                s >= rel,
                category="release_time",
                description=f"Task '{task.name}' ({task.id}) cannot start before release time {rel}",
                task_ids=[task.id],
            )

        if task.fixed_start is not None:
            _track(
                solver,
                traces,
                f"fixed:{task.id}",
                s == task.fixed_start,
                category="fixed_start",
                description=f"Task '{task.name}' ({task.id}) is locked to start at {task.fixed_start}",
                task_ids=[task.id],
            )

        if task.deadline is not None:
            dl = task.deadline.value
            _track(
                solver,
                traces,
                f"dl:{task.id}",
                e <= dl,
                category="deadline",
                description=f"Task '{task.name}' ({task.id}) must finish by deadline {dl}",
                task_ids=[task.id],
            )

        if request.horizon is not None:
            _track(
                solver,
                traces,
                f"horizon:{task.id}",
                e <= request.horizon,
                category="horizon",
                description=f"Task '{task.name}' ({task.id}) must finish within horizon {request.horizon}",
                task_ids=[task.id],
            )

        for req in task.resource_requirements:
            res = resources_by_id[req.resource_id]
            resource_users[req.resource_id].append((task.id, req.units))

            if req.units > res.capacity:
                _track(
                    solver,
                    traces,
                    f"cap_single:{task.id}:{res.id}",
                    z3.BoolVal(False),
                    category="resource_capacity",
                    description=(
                        f"Task '{task.name}' ({task.id}) requires {req.units} units of "
                        f"resource '{res.name}' ({res.id}), exceeding capacity {res.capacity}"
                    ),
                    task_ids=[task.id],
                    resource_id=res.id,
                )

            if res.availability:
                window_clauses = [
                    z3.And(s >= w.start, e <= w.end) for w in res.availability
                ]
                _track(
                    solver,
                    traces,
                    f"avail:{task.id}:{res.id}",
                    z3.Or(window_clauses),
                    category="resource_availability",
                    description=(
                        f"Task '{task.name}' ({task.id}) must run within availability windows "
                        f"of resource '{res.name}' ({res.id})"
                    ),
                    task_ids=[task.id],
                    resource_id=res.id,
                )

    for dep in request.dependencies:
        pred_end = end_vars[dep.predecessor_id]
        succ_start = start_vars[dep.successor_id]
        _track(
            solver,
            traces,
            f"dep:{dep.predecessor_id}->{dep.successor_id}",
            pred_end + dep.min_lag <= succ_start,
            category="dependency",
            description=(
                f"Task '{dep.successor_id}' must start at least {dep.min_lag} after "
                f"'{dep.predecessor_id}' finishes"
            ),
            task_ids=[dep.predecessor_id, dep.successor_id],
        )

    # Cumulative resource capacity: peak usage always occurs at some task's start time.
    for res_id, users in resource_users.items():
        res = resources_by_id[res_id]
        if len(users) <= 1:
            continue
        user_ids = [uid for uid, _ in users]
        for t_id, _ in users:
            s_t = start_vars[t_id]
            active_usage = z3.Sum(
                [
                    z3.If(
                        z3.And(start_vars[u_id] <= s_t, s_t < end_vars[u_id]),
                        units,
                        0,
                    )
                    for u_id, units in users
                ]
            )
            _track(
                solver,
                traces,
                f"cap:{t_id}:{res_id}",
                active_usage <= res.capacity,
                category="resource_capacity",
                description=(
                    f"Total usage of resource '{res.name}' ({res_id}) at start of "
                    f"'{t_id}' must not exceed capacity {res.capacity}"
                ),
                task_ids=user_ids,
                resource_id=res_id,
            )

    check_result = solver.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if check_result == z3.sat:
        model = solver.model()
        entries: list[ScheduleEntry] = []
        for task in request.tasks:
            s_val = model.eval(start_vars[task.id], model_completion=True).as_long()
            dur = durations[task.id]
            entries.append(
                ScheduleEntry(
                    task_id=task.id,
                    start=s_val,
                    end=s_val + dur,
                    duration=dur,
                    resources_used={
                        req.resource_id: req.units for req in task.resource_requirements
                    },
                )
            )
        entries.sort(key=lambda e: (e.start, e.task_id))
        makespan = max((e.end for e in entries), default=0)
        return ScheduleResult(
            request_id=request.request_id,
            status=SolverStatus.SAT,
            entries=entries,
            makespan=makespan,
            solve_time_ms=elapsed_ms,
            constraint_traces=traces,
        )

    if check_result == z3.unsat:
        core_ids = [str(c) for c in solver.unsat_core()]
        explanations = [
            traces[cid].description if cid in traces else cid for cid in core_ids
        ]
        return ScheduleResult(
            request_id=request.request_id,
            status=SolverStatus.UNSAT,
            solve_time_ms=elapsed_ms,
            unsat_core_ids=core_ids,
            unsat_explanations=explanations,
            constraint_traces=traces,
        )

    return ScheduleResult(
        request_id=request.request_id,
        status=SolverStatus.UNKNOWN,
        solve_time_ms=elapsed_ms,
        constraint_traces=traces,
        unknown_reason=solver.reason_unknown() or "solver returned unknown",
    )
