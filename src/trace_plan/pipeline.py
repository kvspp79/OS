"""End-to-end static TRACE-Plan pipeline orchestrator."""

from __future__ import annotations

import time
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel

from trace_plan.clarifier import (
    ClarificationAnswer,
    ClarificationReport,
    apply_clarifications,
    check_clarifications,
)
from trace_plan.extractor import extract_plan_request
from trace_plan.llm import LLMClient
from trace_plan.normalizer import NormalizedInput, capture_and_normalize
from trace_plan.repair import ConflictDiagnosis, diagnose_unsat, run_bounded_repair
from trace_plan.schema import PlanRequest, ScheduleResult, SolverStatus, ValidationReport
from trace_plan.solver import solve_plan
from trace_plan.validator import validate_schedule

if TYPE_CHECKING:
    from trace_plan.audit import AuditLogger


class PipelineStatus(str, Enum):
    """High-level outcome of an end-to-end TRACE-Plan run."""

    VALID_SCHEDULE = "VALID_SCHEDULE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    INFEASIBLE = "INFEASIBLE"
    REPAIR_BLOCKED = "REPAIR_BLOCKED"
    SOLVER_UNKNOWN = "SOLVER_UNKNOWN"


class PipelineOutcome(BaseModel):
    """Full traceable result of running the TRACE-Plan static pipeline."""

    request_id: str
    status: PipelineStatus
    normalized: NormalizedInput
    request: PlanRequest | None = None
    clarification: ClarificationReport | None = None
    schedule: ScheduleResult | None = None
    validation: ValidationReport | None = None
    diagnosis: ConflictDiagnosis | None = None
    repair_attempts: int = 0
    repair_blocked_reason: str | None = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0


def _solve_and_validate(
    req: PlanRequest,
    *,
    normalized: NormalizedInput,
    clarification: ClarificationReport,
    llm_client: LLMClient | None,
    max_repairs: int,
    solver_timeout_ms: int,
    allow_unrestricted_relaxation: bool,
    llm_calls: int,
    prompt_tokens: int,
    completion_tokens: int,
    t0: float,
    audit_logger: AuditLogger | None,
) -> PipelineOutcome:
    result = solve_plan(req, timeout_ms=solver_timeout_ms)
    repair_attempts = 0
    diagnosis: ConflictDiagnosis | None = None
    blocked_reason: str | None = None

    if result.status == SolverStatus.UNSAT:
        repair_out = run_bounded_repair(
            req,
            result,
            llm_client=llm_client,
            max_repairs=max_repairs,
            solver_timeout_ms=solver_timeout_ms,
            allow_unrestricted_relaxation=allow_unrestricted_relaxation,
        )
        req = repair_out.request
        result = repair_out.result
        diagnosis = repair_out.diagnosis
        repair_attempts = repair_out.attempts_used
        blocked_reason = repair_out.blocked_reason
        llm_calls += repair_out.llm_calls
        prompt_tokens += repair_out.prompt_tokens
        completion_tokens += repair_out.completion_tokens

    if result.status == SolverStatus.SAT:
        validation = validate_schedule(req, result)
        status = (
            PipelineStatus.VALID_SCHEDULE
            if validation.is_valid
            else PipelineStatus.INFEASIBLE
        )
        outcome = PipelineOutcome(
            request_id=normalized.capture.request_id,
            status=status,
            normalized=normalized,
            request=req,
            clarification=clarification,
            schedule=result,
            validation=validation,
            diagnosis=diagnosis,
            repair_attempts=repair_attempts,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    elif result.status == SolverStatus.UNKNOWN:
        outcome = PipelineOutcome(
            request_id=normalized.capture.request_id,
            status=PipelineStatus.SOLVER_UNKNOWN,
            normalized=normalized,
            request=req,
            clarification=clarification,
            schedule=result,
            diagnosis=diagnosis,
            repair_attempts=repair_attempts,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    else:
        if diagnosis is None:
            diagnosis = diagnose_unsat(req, result)
        status = (
            PipelineStatus.REPAIR_BLOCKED
            if blocked_reason is not None
            else PipelineStatus.INFEASIBLE
        )
        outcome = PipelineOutcome(
            request_id=normalized.capture.request_id,
            status=status,
            normalized=normalized,
            request=req,
            clarification=clarification,
            schedule=result,
            diagnosis=diagnosis,
            repair_attempts=repair_attempts,
            repair_blocked_reason=blocked_reason,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if audit_logger is not None:
        audit_logger.record_outcome(outcome)
    return outcome


def run_trace_plan(
    raw_text: str,
    *,
    llm_client: LLMClient | None = None,
    request_id: str | None = None,
    max_repairs: int = 3,
    solver_timeout_ms: int = 5000,
    allow_unrestricted_relaxation: bool = False,
    skip_clarification_gate: bool = False,
    audit_logger: AuditLogger | None = None,
) -> PipelineOutcome:
    """Run Capture -> Normalize -> Extract -> Clarify -> Solve -> Repair -> Validate."""
    t0 = time.perf_counter()

    normalized = capture_and_normalize(raw_text, request_id=request_id)
    extraction = extract_plan_request(normalized, llm_client=llm_client)

    req = extraction.request
    llm_calls = extraction.llm_calls
    prompt_tokens = extraction.prompt_tokens
    completion_tokens = extraction.completion_tokens

    clarification = check_clarifications(req, normalized)
    if clarification.needs_clarification and not skip_clarification_gate:
        outcome = PipelineOutcome(
            request_id=normalized.capture.request_id,
            status=PipelineStatus.NEEDS_CLARIFICATION,
            normalized=normalized,
            request=req,
            clarification=clarification,
            llm_calls=llm_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if audit_logger is not None:
            audit_logger.record_outcome(outcome)
        return outcome

    return _solve_and_validate(
        req,
        normalized=normalized,
        clarification=clarification,
        llm_client=llm_client,
        max_repairs=max_repairs,
        solver_timeout_ms=solver_timeout_ms,
        allow_unrestricted_relaxation=allow_unrestricted_relaxation,
        llm_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        t0=t0,
        audit_logger=audit_logger,
    )


def resume_with_clarifications(
    outcome: PipelineOutcome,
    answers: list[ClarificationAnswer] | str,
    *,
    llm_client: LLMClient | None = None,
    max_repairs: int = 3,
    solver_timeout_ms: int = 5000,
    allow_unrestricted_relaxation: bool = False,
    audit_logger: AuditLogger | None = None,
) -> PipelineOutcome:
    """Resume a NEEDS_CLARIFICATION PipelineOutcome after receiving user answers."""
    if outcome.status != PipelineStatus.NEEDS_CLARIFICATION:
        raise ValueError(f"Cannot resume outcome with status '{outcome.status.value}'")

    t0 = time.perf_counter()
    if isinstance(answers, str):
        combined_text = f"{outcome.normalized.capture.raw_text}\nClarification: {answers}"
        resumed = run_trace_plan(
            combined_text,
            llm_client=llm_client,
            request_id=outcome.request_id,
            max_repairs=max_repairs,
            solver_timeout_ms=solver_timeout_ms,
            allow_unrestricted_relaxation=allow_unrestricted_relaxation,
            audit_logger=audit_logger,
        )
        resumed.llm_calls += outcome.llm_calls
        resumed.prompt_tokens += outcome.prompt_tokens
        resumed.completion_tokens += outcome.completion_tokens
        return resumed

    if outcome.request is None:
        raise ValueError("Cannot apply structured ClarificationAnswers when request is None")

    patched = apply_clarifications(outcome.request, answers)
    # Re-check field-level clarity on patched request (resolved ambiguities no longer block)
    clarification = check_clarifications(patched, normalized=None)
    if clarification.needs_clarification:
        paused = PipelineOutcome(
            request_id=outcome.request_id,
            status=PipelineStatus.NEEDS_CLARIFICATION,
            normalized=outcome.normalized,
            request=patched,
            clarification=clarification,
            llm_calls=outcome.llm_calls,
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if audit_logger is not None:
            audit_logger.record_outcome(paused)
        return paused

    return _solve_and_validate(
        patched,
        normalized=outcome.normalized,
        clarification=clarification,
        llm_client=llm_client,
        max_repairs=max_repairs,
        solver_timeout_ms=solver_timeout_ms,
        allow_unrestricted_relaxation=allow_unrestricted_relaxation,
        llm_calls=outcome.llm_calls,
        prompt_tokens=outcome.prompt_tokens,
        completion_tokens=outcome.completion_tokens,
        t0=t0,
        audit_logger=audit_logger,
    )
