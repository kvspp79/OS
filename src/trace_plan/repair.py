"""Conflict diagnosis, silent-relaxation guardrail, and bounded repair for TRACE-Plan."""

from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel, Field

from trace_plan.extractor import strip_json_fences
from trace_plan.llm import LLMClient
from trace_plan.schema import PlanRequest, ScheduleResult, SolverStatus
from trace_plan.solver import solve_plan


class ConflictDiagnosis(BaseModel):
    """Plain-language explanation of an UNSAT core mapped back to user requirements."""

    unsat_core_ids: list[str] = Field(default_factory=list)
    conflicting_descriptions: list[str] = Field(default_factory=list)
    involved_task_ids: list[str] = Field(default_factory=list)
    involved_resource_ids: list[str] = Field(default_factory=list)
    source_spans: list[str] = Field(default_factory=list)
    summary: str


class RepairOutcome(BaseModel):
    """Result of the bounded repair loop."""

    repaired: bool
    request: PlanRequest
    result: ScheduleResult
    diagnosis: ConflictDiagnosis
    attempts_used: int = 0
    blocked_reason: str | None = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def diagnose_unsat(request: PlanRequest, result: ScheduleResult) -> ConflictDiagnosis:
    """Translate Z3 unsat_core IDs into human-readable descriptions and source spans."""
    core_ids = list(result.unsat_core_ids)
    descriptions: list[str] = []
    task_ids: list[str] = []
    resource_ids: list[str] = []

    for cid in core_ids:
        trace = result.constraint_traces.get(cid)
        if trace is not None:
            descriptions.append(trace.description)
            for tid in trace.task_ids:
                if tid not in task_ids:
                    task_ids.append(tid)
            if trace.resource_id and trace.resource_id not in resource_ids:
                resource_ids.append(trace.resource_id)
        else:
            descriptions.append(cid)

    task_map = {t.id: t for t in request.tasks}
    res_map = {r.id: r for r in request.resources}
    spans: list[str] = []
    for tid in task_ids:
        t = task_map.get(tid)
        if t and t.source_span and t.source_span.text not in spans:
            spans.append(t.source_span.text)
    for rid in resource_ids:
        r = res_map.get(rid)
        if r and r.source_span and r.source_span.text not in spans:
            spans.append(r.source_span.text)

    if descriptions:
        summary = "Conflicting constraints detected:\n- " + "\n- ".join(descriptions)
    else:
        summary = "Solver reported UNSAT with no tracked core constraints."

    return ConflictDiagnosis(
        unsat_core_ids=core_ids,
        conflicting_descriptions=descriptions,
        involved_task_ids=task_ids,
        involved_resource_ids=resource_ids,
        source_spans=spans,
        summary=summary,
    )


def _is_number_grounded(value: int, span_text: str | None, raw_text: str | None) -> bool:
    """Check whether a modified numeric constraint is explicitly grounded in raw_text."""
    if not raw_text:
        return False
    token_re = re.compile(rf"\b{value}\b")
    if span_text:
        if not token_re.search(span_text):
            return False
        prefix = r"\b" if span_text[:1].isalnum() else ""
        suffix = r"\b" if span_text[-1:].isalnum() else ""
        return bool(re.search(f"{prefix}{re.escape(span_text)}{suffix}", raw_text))
    return bool(token_re.search(raw_text))


def detect_silent_relaxation(prev: PlanRequest, candidate: PlanRequest) -> list[str]:
    """Return violations if candidate silently drops or weakens constraints without grounding."""
    violations: list[str] = []
    raw_text = prev.raw_text or candidate.raw_text

    prev_tasks = {t.id: t for t in prev.tasks}
    cand_tasks = {t.id: t for t in candidate.tasks}

    for tid, p_task in prev_tasks.items():
        if tid not in cand_tasks:
            violations.append(f"Dropped task '{tid}' during repair.")
            continue
        c_task = cand_tasks[tid]

        # Release time lowered without grounded span in raw_text
        if c_task.release_time.value < p_task.release_time.value:
            span_txt = c_task.release_time.source_span.text if c_task.release_time.source_span else None
            if not _is_number_grounded(c_task.release_time.value, span_txt, raw_text):
                violations.append(
                    f"Silently lowered release_time on task '{tid}' from "
                    f"{p_task.release_time.value} to {c_task.release_time.value}."
                )

        # Deadline dropped or pushed later without grounded span in raw_text
        if p_task.deadline is not None:
            if c_task.deadline is None:
                violations.append(f"Silently removed deadline on task '{tid}'.")
            elif c_task.deadline.value > p_task.deadline.value:
                span_txt = c_task.deadline.source_span.text if c_task.deadline.source_span else None
                if not _is_number_grounded(c_task.deadline.value, span_txt, raw_text):
                    violations.append(
                        f"Silently relaxed deadline on task '{tid}' from "
                        f"{p_task.deadline.value} to {c_task.deadline.value}."
                    )

        # Duration shrunk without grounded span in raw_text
        p_dur = p_task.duration.value
        c_dur = c_task.duration.value
        if c_dur.max_duration < p_dur.max_duration:
            span_txt = c_task.duration.source_span.text if c_task.duration.source_span else None
            if not _is_number_grounded(c_dur.max_duration, span_txt, raw_text):
                violations.append(
                    f"Silently reduced max duration of task '{tid}' from "
                    f"{p_dur.max_duration} to {c_dur.max_duration}."
                )

        # Resource requirements dropped or reduced
        p_reqs = {req.resource_id: req.units for req in p_task.resource_requirements}
        c_reqs = {req.resource_id: req.units for req in c_task.resource_requirements}
        for rid, p_units in p_reqs.items():
            if rid not in c_reqs:
                # Only allow if the resource name isn't even mentioned in raw_text
                if not raw_text or re.search(rf"\b{re.escape(rid)}\b", raw_text, re.IGNORECASE):
                    violations.append(
                        f"Silently dropped resource requirement '{rid}' on task '{tid}'."
                    )
            elif c_reqs[rid] < p_units:
                span_txt = c_task.source_span.text if c_task.source_span else None
                if not _is_number_grounded(c_reqs[rid], span_txt, raw_text):
                    violations.append(
                        f"Silently reduced '{rid}' units on task '{tid}' from {p_units} to {c_reqs[rid]}."
                    )

    # Horizon removed or loosened without grounding
    if prev.horizon is not None:
        if candidate.horizon is None:
            violations.append(f"Silently removed global horizon ({prev.horizon}).")
        elif candidate.horizon > prev.horizon and not _is_number_grounded(
            candidate.horizon, None, raw_text
        ):
            violations.append(
                f"Silently loosened horizon from {prev.horizon} to {candidate.horizon}."
            )

    # Dependencies removed or min_lag reduced without grounded replacement
    prev_dep_map = {(d.predecessor_id, d.successor_id): d for d in prev.dependencies}
    cand_dep_map = {(d.predecessor_id, d.successor_id): d for d in candidate.dependencies}
    for key, p_dep in prev_dep_map.items():
        pred, succ = key
        if key not in cand_dep_map:
            # Allow reversal if reversed dep has a grounded source span in raw_text
            reversed_dep = cand_dep_map.get((succ, pred))
            if (
                reversed_dep is not None
                and reversed_dep.source_span is not None
                and raw_text
                and reversed_dep.source_span.text in raw_text
            ):
                continue
            violations.append(f"Silently dropped dependency '{pred} -> {succ}'.")
        else:
            c_dep = cand_dep_map[key]
            if c_dep.min_lag < p_dep.min_lag:
                span_txt = c_dep.source_span.text if c_dep.source_span else None
                if not _is_number_grounded(c_dep.min_lag, span_txt, raw_text):
                    violations.append(
                        f"Silently reduced min_lag on '{pred} -> {succ}' from "
                        f"{p_dep.min_lag} to {c_dep.min_lag}."
                    )

    # Resource capacity inflated or availability windows widened/deleted without grounding
    prev_res = {r.id: r for r in prev.resources}
    cand_res = {r.id: r for r in candidate.resources}
    for rid, p_r in prev_res.items():
        c_r = cand_res.get(rid)
        if c_r is None:
            continue
        if c_r.capacity > p_r.capacity:
            span_txt = c_r.source_span.text if c_r.source_span else None
            if not _is_number_grounded(c_r.capacity, span_txt, raw_text):
                violations.append(
                    f"Silently increased capacity of resource '{rid}' from "
                    f"{p_r.capacity} to {c_r.capacity}."
                )
        if p_r.availability:
            if not c_r.availability:
                violations.append(f"Silently deleted availability windows on resource '{rid}'.")
            else:
                span_txt = c_r.source_span.text if c_r.source_span else None
                for w in c_r.availability:
                    contained = any(
                        pw.start <= w.start and w.end <= pw.end for pw in p_r.availability
                    )
                    if not contained and not (
                        _is_number_grounded(w.start, span_txt, raw_text)
                        and _is_number_grounded(w.end, span_txt, raw_text)
                    ):
                        violations.append(
                            f"Silently widened availability window [{w.start}, {w.end}) on resource '{rid}'."
                        )

    return violations


def _build_repair_prompts(
    request: PlanRequest,
    diagnosis: ConflictDiagnosis,
    *,
    allow_unrestricted_relaxation: bool,
) -> tuple[str, str]:
    policy_line = (
        "You may adjust or relax constraints if needed to make the schedule feasible."
        if allow_unrestricted_relaxation
        else (
            "STRICT GUARDRAIL: Do NOT silently drop tasks, remove deadlines, remove "
            "dependencies, shrink durations, or increase capacities unless you are fixing "
            "a genuine extraction mistake backed by an exact quote in raw_text. If the "
            "user's actual requirements conflict, keep the requirements faithful."
        )
    )
    system_prompt = (
        "You are TRACE-Plan's bounded repair module.\n"
        "Given the original user request, the extracted PlanRequest JSON, and Z3's UNSAT "
        "conflict diagnosis, return a corrected PlanRequest JSON object.\n"
        f"{policy_line}\n"
        "Output ONLY valid JSON."
    )
    user_prompt = (
        f"Original raw_text:\n{request.raw_text or '(none)'}\n\n"
        f"UNSAT Diagnosis:\n{diagnosis.summary}\n\n"
        f"Current PlanRequest JSON:\n{request.model_dump_json(indent=2)}"
    )
    return system_prompt, user_prompt


def run_bounded_repair(
    request: PlanRequest,
    initial_result: ScheduleResult,
    *,
    llm_client: LLMClient | None = None,
    max_repairs: int = 3,
    solver_timeout_ms: int = 5000,
    total_budget_ms: float = 15000.0,
    allow_unrestricted_relaxation: bool = False,
) -> RepairOutcome:
    """Attempt bounded LLM-guided extraction repair on UNSAT while blocking silent relaxation."""
    t0 = time.perf_counter()
    current_req = request
    current_res = initial_result
    diagnosis = diagnose_unsat(current_req, current_res)

    if llm_client is None or max_repairs <= 0:
        return RepairOutcome(
            repaired=False,
            request=current_req,
            result=current_res,
            diagnosis=diagnosis,
            attempts_used=0,
        )

    attempts = 0
    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0

    for _ in range(max_repairs):
        if (time.perf_counter() - t0) * 1000.0 >= total_budget_ms:
            break

        attempts += 1
        sys_p, usr_p = _build_repair_prompts(
            current_req,
            diagnosis,
            allow_unrestricted_relaxation=allow_unrestricted_relaxation,
        )
        resp = llm_client.generate(sys_p, usr_p, json_mode=True)
        llm_calls += 1
        prompt_tokens += resp.usage.prompt_tokens
        completion_tokens += resp.usage.completion_tokens

        try:
            payload = json.loads(strip_json_fences(resp.content))
            payload.setdefault("request_id", current_req.request_id)
            payload["raw_text"] = current_req.raw_text
            candidate = PlanRequest.model_validate(payload)
        except Exception as exc:
            diagnosis = ConflictDiagnosis(
                unsat_core_ids=diagnosis.unsat_core_ids,
                conflicting_descriptions=diagnosis.conflicting_descriptions,
                involved_task_ids=diagnosis.involved_task_ids,
                involved_resource_ids=diagnosis.involved_resource_ids,
                source_spans=diagnosis.source_spans,
                summary=f"{diagnosis.summary}\nRepair attempt {attempts} produced invalid schema: {exc}",
            )
            continue

        if not allow_unrestricted_relaxation:
            violations = detect_silent_relaxation(current_req, candidate)
            if violations:
                return RepairOutcome(
                    repaired=False,
                    request=current_req,
                    result=current_res,
                    diagnosis=diagnosis,
                    attempts_used=attempts,
                    blocked_reason="; ".join(violations),
                    llm_calls=llm_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

        new_res = solve_plan(candidate, timeout_ms=solver_timeout_ms)
        if new_res.status == SolverStatus.SAT:
            return RepairOutcome(
                repaired=True,
                request=candidate,
                result=new_res,
                diagnosis=diagnosis,
                attempts_used=attempts,
                llm_calls=llm_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        current_req = candidate
        current_res = new_res
        if new_res.status == SolverStatus.UNKNOWN:
            break
        diagnosis = diagnose_unsat(current_req, current_res)

    return RepairOutcome(
        repaired=False,
        request=current_req,
        result=current_res,
        diagnosis=diagnosis,
        attempts_used=attempts,
        llm_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
