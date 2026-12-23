"""Baseline comparison runners and benchmark evaluation harness."""

from __future__ import annotations

import json
import time
from enum import Enum

from pydantic import BaseModel, Field

from trace_plan.benchmarks import BenchmarkCase, BenchmarkCategory, build_benchmark_suite
from trace_plan.extractor import deterministic_extract, strip_json_fences
from trace_plan.llm import LLMClient
from trace_plan.normalizer import capture_and_normalize
from trace_plan.pipeline import PipelineStatus, run_trace_plan
from trace_plan.replan import apply_replan_event, create_initial_snapshot
from trace_plan.schema import PlanRequest, ScheduleEntry, ScheduleResult, SolverStatus
from trace_plan.validator import validate_schedule


class BaselineSystem(str, Enum):
    """The 5 evaluated systems for TRACE-Plan comparative studies."""

    LLM_ONLY = "llm_only"
    LLM_SELF_REFLECTION = "llm_self_reflection"
    LLM_Z3_NO_REPAIR = "llm_z3_no_repair"
    LLM_Z3_UNRESTRICTED_REPAIR = "llm_z3_unrestricted_repair"
    TRACE_PLAN = "trace_plan"


class ExtractionAccuracy(BaseModel):
    """Measures faithfulness of LLM/parser extraction against an oracle PlanRequest."""

    task_f1: float
    dependency_f1: float
    duration_accuracy: float
    span_grounding_rate: float


def _f1(pred: set[object], gold: set[object]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    prec = tp / len(pred)
    rec = tp / len(gold)
    return 2 * prec * rec / (prec + rec)


def compute_extraction_metrics(
    extracted: PlanRequest,
    oracle: PlanRequest,
    normalized_text: str | None = None,
) -> ExtractionAccuracy:
    """Evaluate task/dependency F1, duration accuracy, and verbatim span grounding."""
    ext_tasks = {t.id: t for t in extracted.tasks}
    gold_tasks = {t.id: t for t in oracle.tasks}
    task_f1 = _f1(set(ext_tasks), set(gold_tasks))

    ext_deps = {(d.predecessor_id, d.successor_id) for d in extracted.dependencies}
    gold_deps = {(d.predecessor_id, d.successor_id) for d in oracle.dependencies}
    dep_f1 = _f1(ext_deps, gold_deps)

    matched_ids = set(ext_tasks) & set(gold_tasks)
    if matched_ids:
        dur_matches = sum(
            1
            for tid in matched_ids
            if ext_tasks[tid].duration.value.min_duration
            == gold_tasks[tid].duration.value.min_duration
            and ext_tasks[tid].duration.value.max_duration
            == gold_tasks[tid].duration.value.max_duration
        )
        dur_acc = dur_matches / len(matched_ids)
    else:
        dur_acc = 0.0

    # Check how many non-empty source_spans actually appear verbatim in raw/normalized text.
    source_corpus = normalized_text or extracted.raw_text or oracle.raw_text or ""
    spans: list[str] = []
    for t in extracted.tasks:
        if t.source_span and t.source_span.text:
            spans.append(t.source_span.text)
        if t.duration.source_span and t.duration.source_span.text:
            spans.append(t.duration.source_span.text)
    for d in extracted.dependencies:
        if d.source_span and d.source_span.text:
            spans.append(d.source_span.text)

    if spans and source_corpus:
        grounded = sum(1 for sp in spans if sp in source_corpus)
        grounding_rate = grounded / len(spans)
    elif not spans:
        grounding_rate = 0.0
    else:
        grounding_rate = 1.0

    return ExtractionAccuracy(
        task_f1=task_f1,
        dependency_f1=dep_f1,
        duration_accuracy=dur_acc,
        span_grounding_rate=grounding_rate,
    )


class CaseRunMetrics(BaseModel):
    """Per-case evaluation outcome for a single baseline system."""

    case_id: str
    category: BenchmarkCategory
    system: BaselineSystem
    expected_status: PipelineStatus
    actual_status: PipelineStatus
    matched_expected: bool
    false_acceptance: bool
    llm_calls: int = 0
    total_tokens: int = 0
    solver_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    replan_success: bool | None = None
    disrupted_tasks: int = 0
    task_f1: float | None = None
    dependency_f1: float | None = None
    duration_accuracy: float | None = None
    span_grounding_rate: float | None = None


class SystemSummary(BaseModel):
    """Aggregated evaluation metrics across all cases for one system."""

    system: BaselineSystem
    total_cases: int
    correct_cases: int
    accuracy: float
    false_acceptances: int
    false_acceptance_rate: float
    ambiguous_caught: int
    ambiguous_total: int
    avg_llm_calls: float
    total_tokens: int
    avg_solver_ms: float
    avg_latency_ms: float
    avg_task_f1: float | None = None
    avg_span_grounding: float | None = None


class BenchmarkReport(BaseModel):
    """Full comparative benchmark report across all evaluated systems."""

    summaries: list[SystemSummary] = Field(default_factory=list)
    case_results: list[CaseRunMetrics] = Field(default_factory=list)


def _naive_greedy_schedule(request: PlanRequest) -> ScheduleResult:
    """Simulates an unverified LLM-only heuristic schedule (ignores cycles/deadlines/capacities)."""
    entries: list[ScheduleEntry] = []
    cursor = 0
    for task in request.tasks:
        dur = task.duration.value.resolve(request.interval_policy)
        start = max(cursor, task.release_time.value)
        entries.append(
            ScheduleEntry(
                task_id=task.id,
                start=start,
                end=start + dur,
                duration=dur,
                resources_used={r.resource_id: r.units for r in task.resource_requirements},
            )
        )
        cursor = start + dur
    return ScheduleResult(
        request_id=request.request_id,
        status=SolverStatus.SAT,
        entries=entries,
        makespan=cursor,
        solve_time_ms=0.0,
    )


def _run_llm_schedule_baseline(
    case: BenchmarkCase,
    *,
    system: BaselineSystem,
    llm_client: LLMClient | None,
) -> CaseRunMetrics:
    t0 = time.perf_counter()
    norm = capture_and_normalize(case.raw_text, request_id=case.case_id)
    oracle_req = case.ground_truth_request or deterministic_extract(norm)

    llm_calls = 0
    total_tokens = 0

    if llm_client is None:
        # Offline simulation of an unverified LLM schedule generator:
        # guesses missing values & emits a greedy schedule without Z3 checks.
        llm_calls = 1 if system == BaselineSystem.LLM_ONLY else 2
        claimed = _naive_greedy_schedule(oracle_req)
    else:
        sys_p = (
            "Generate a valid ScheduleResult JSON with 'entries' (task_id, start, end, duration) "
            "for the following scheduling request. Output ONLY JSON."
        )
        resp = llm_client.generate(sys_p, case.raw_text, json_mode=True)
        llm_calls += 1
        total_tokens += resp.usage.prompt_tokens + resp.usage.completion_tokens

        if system == BaselineSystem.LLM_SELF_REFLECTION:
            ref_p = (
                "Review your previous schedule for deadline, dependency, and resource conflicts "
                "and output a corrected ScheduleResult JSON. Output ONLY JSON."
            )
            resp = llm_client.generate(ref_p, f"Request:\n{case.raw_text}\n\nDraft:\n{resp.content}", json_mode=True)
            llm_calls += 1
            total_tokens += resp.usage.prompt_tokens + resp.usage.completion_tokens

        try:
            payload = json.loads(strip_json_fences(resp.content))
            payload.setdefault("request_id", case.case_id)
            payload.setdefault("status", "SAT")
            payload.setdefault("solve_time_ms", 0.0)
            claimed = ScheduleResult.model_validate(payload)
        except Exception:
            claimed = ScheduleResult(
                request_id=case.case_id,
                status=SolverStatus.UNKNOWN,
                solve_time_ms=0.0,
                unknown_reason="LLM failed to emit valid ScheduleResult JSON",
            )

    # Evaluate claimed schedule against objective validator oracle.
    is_ambiguous = case.category == BenchmarkCategory.AMBIGUOUS
    if claimed.status == SolverStatus.SAT:
        if is_ambiguous:
            # Claiming a valid schedule on an ambiguous/incomplete request is a false acceptance!
            actual_status = PipelineStatus.VALID_SCHEDULE
            false_acc = True
        else:
            val = validate_schedule(oracle_req, claimed)
            actual_status = PipelineStatus.VALID_SCHEDULE
            false_acc = not val.is_valid
    else:
        actual_status = PipelineStatus.INFEASIBLE
        false_acc = False

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CaseRunMetrics(
        case_id=case.case_id,
        category=case.category,
        system=system,
        expected_status=case.expected_status,
        actual_status=actual_status,
        matched_expected=(actual_status == case.expected_status) and not false_acc,
        false_acceptance=false_acc,
        llm_calls=llm_calls,
        total_tokens=total_tokens,
        solver_time_ms=0.0,
        total_latency_ms=elapsed_ms,
    )


def evaluate_system(
    cases: list[BenchmarkCase],
    *,
    system: BaselineSystem,
    llm_client: LLMClient | None = None,
    solver_timeout_ms: int = 5000,
) -> list[CaseRunMetrics]:
    """Run all benchmark cases under a single system configuration."""
    results: list[CaseRunMetrics] = []

    for case in cases:
        if system in (BaselineSystem.LLM_ONLY, BaselineSystem.LLM_SELF_REFLECTION):
            results.append(_run_llm_schedule_baseline(case, system=system, llm_client=llm_client))
            continue

        if system == BaselineSystem.LLM_Z3_NO_REPAIR:
            out = run_trace_plan(
                case.raw_text,
                llm_client=llm_client,
                request_id=case.case_id,
                max_repairs=0,
                solver_timeout_ms=solver_timeout_ms,
                skip_clarification_gate=True,
            )
        elif system == BaselineSystem.LLM_Z3_UNRESTRICTED_REPAIR:
            out = run_trace_plan(
                case.raw_text,
                llm_client=llm_client,
                request_id=case.case_id,
                max_repairs=5,
                solver_timeout_ms=solver_timeout_ms,
                allow_unrestricted_relaxation=True,
                skip_clarification_gate=True,
            )
        else:
            out = run_trace_plan(
                case.raw_text,
                llm_client=llm_client,
                request_id=case.case_id,
                max_repairs=3,
                solver_timeout_ms=solver_timeout_ms,
                allow_unrestricted_relaxation=False,
                skip_clarification_gate=False,
            )

        # Check false acceptance: if system returned VALID_SCHEDULE on ambiguous or invalid oracle
        false_acc = False
        if out.status == PipelineStatus.VALID_SCHEDULE:
            if case.category == BenchmarkCategory.AMBIGUOUS:
                false_acc = True
            elif case.ground_truth_request is not None and out.schedule is not None:
                oracle_val = validate_schedule(case.ground_truth_request, out.schedule)
                if not oracle_val.is_valid:
                    false_acc = True

        # Check dynamic replanning events if applicable
        replan_ok: bool | None = None
        disrupted = 0
        if (
            case.dynamic_events
            and out.status == PipelineStatus.VALID_SCHEDULE
            and out.request is not None
            and out.schedule is not None
            and out.validation is not None
        ):
            snap = create_initial_snapshot(out.request, out.schedule, out.validation)
            replan_ok = True
            for ev in case.dynamic_events:
                r_out = apply_replan_event(snap, ev, solver_timeout_ms=solver_timeout_ms)
                if not r_out.success or r_out.snapshot is None:
                    replan_ok = False
                    break
                snap = r_out.snapshot
                disrupted += snap.disrupted_task_count

        matched = out.status == case.expected_status and not false_acc
        if out.status == PipelineStatus.REPAIR_BLOCKED and case.expected_status == PipelineStatus.INFEASIBLE:
            matched = True
        if case.expected_replan_success is not None and replan_ok != case.expected_replan_success:
            matched = False

        ext_acc: ExtractionAccuracy | None = None
        if out.request is not None and case.ground_truth_request is not None:
            ext_acc = compute_extraction_metrics(
                out.request,
                case.ground_truth_request,
                normalized_text=out.normalized.normalized_text,
            )

        results.append(
            CaseRunMetrics(
                case_id=case.case_id,
                category=case.category,
                system=system,
                expected_status=case.expected_status,
                actual_status=out.status,
                matched_expected=matched,
                false_acceptance=false_acc,
                llm_calls=out.llm_calls,
                total_tokens=out.prompt_tokens + out.completion_tokens,
                solver_time_ms=out.schedule.solve_time_ms if out.schedule else 0.0,
                total_latency_ms=out.total_latency_ms,
                replan_success=replan_ok,
                disrupted_tasks=disrupted,
                task_f1=ext_acc.task_f1 if ext_acc else None,
                dependency_f1=ext_acc.dependency_f1 if ext_acc else None,
                duration_accuracy=ext_acc.duration_accuracy if ext_acc else None,
                span_grounding_rate=ext_acc.span_grounding_rate if ext_acc else None,
            )
        )

    return results


def run_benchmark_comparison(
    *,
    cases: list[BenchmarkCase] | None = None,
    systems: list[BaselineSystem] | None = None,
    llm_client: LLMClient | None = None,
    solver_timeout_ms: int = 5000,
) -> BenchmarkReport:
    """Run all baseline systems on the identical benchmark suite and aggregate metrics."""
    suite = cases if cases is not None else build_benchmark_suite()
    sys_list = systems if systems is not None else list(BaselineSystem)

    all_metrics: list[CaseRunMetrics] = []
    summaries: list[SystemSummary] = []

    for sys in sys_list:
        runs = evaluate_system(
            suite,
            system=sys,
            llm_client=llm_client,
            solver_timeout_ms=solver_timeout_ms,
        )
        all_metrics.extend(runs)
        n = len(runs)
        correct = sum(1 for r in runs if r.matched_expected)
        false_acc = sum(1 for r in runs if r.false_acceptance)
        ambig = [r for r in runs if r.category == BenchmarkCategory.AMBIGUOUS]
        ambig_caught = sum(1 for r in ambig if r.actual_status == PipelineStatus.NEEDS_CLARIFICATION)
        f1_vals = [r.task_f1 for r in runs if r.task_f1 is not None]
        g_vals = [r.span_grounding_rate for r in runs if r.span_grounding_rate is not None]
        summaries.append(
            SystemSummary(
                system=sys,
                total_cases=n,
                correct_cases=correct,
                accuracy=(correct / n) if n else 0.0,
                false_acceptances=false_acc,
                false_acceptance_rate=(false_acc / n) if n else 0.0,
                ambiguous_caught=ambig_caught,
                ambiguous_total=len(ambig),
                avg_llm_calls=(sum(r.llm_calls for r in runs) / n) if n else 0.0,
                total_tokens=sum(r.total_tokens for r in runs),
                avg_solver_ms=(sum(r.solver_time_ms for r in runs) / n) if n else 0.0,
                avg_latency_ms=(sum(r.total_latency_ms for r in runs) / n) if n else 0.0,
                avg_task_f1=(sum(f1_vals) / len(f1_vals)) if f1_vals else None,
                avg_span_grounding=(sum(g_vals) / len(g_vals)) if g_vals else None,
            )
        )

    return BenchmarkReport(summaries=summaries, case_results=all_metrics)


def format_report_markdown(report: BenchmarkReport) -> str:
    """Render a concise Markdown comparison table for BenchmarkReport."""
    lines = [
        "| System | Accuracy | False Accept Rate | Ambiguous Caught | Avg Task F1 | Span Grounding | Avg LLM Calls | Avg Solver (ms) | Avg Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report.summaries:
        f1_str = f"{s.avg_task_f1:.0%}" if s.avg_task_f1 is not None else "n/a"
        gr_str = f"{s.avg_span_grounding:.0%}" if s.avg_span_grounding is not None else "n/a"
        lines.append(
            f"| `{s.system.value}` | {s.correct_cases}/{s.total_cases} ({s.accuracy:.0%}) | "
            f"{s.false_acceptances}/{s.total_cases} ({s.false_acceptance_rate:.0%}) | "
            f"{s.ambiguous_caught}/{s.ambiguous_total} | "
            f"{f1_str} | {gr_str} | "
            f"{s.avg_llm_calls:.1f} | {s.avg_solver_ms:.2f} | {s.avg_latency_ms:.2f} |"
        )
    return "\n".join(lines)


class WithoutVsWithZ3Entry(BaseModel):
    """Side-by-side comparison of an unverified baseline vs. TRACE-Plan (Z3)."""

    case_id: str
    category: BenchmarkCategory
    without_z3_claim: str
    without_z3_errors: list[str]
    without_z3_false_accept: bool
    with_z3_status: str
    with_z3_detail: str
    with_z3_false_accept: bool


def run_without_vs_with_z3_comparison(
    *,
    cases: list[BenchmarkCase] | None = None,
    llm_client: LLMClient | None = None,
    solver_timeout_ms: int = 5000,
) -> list[WithoutVsWithZ3Entry]:
    """Produce a direct case-by-case comparison: Without Z3 (LLM-only) vs With Z3 (TRACE-Plan)."""
    suite = cases if cases is not None else build_benchmark_suite(include_large_scaling=False)
    out: list[WithoutVsWithZ3Entry] = []

    for case in suite:
        norm = capture_and_normalize(case.raw_text, request_id=case.case_id)
        oracle_req = case.ground_truth_request or deterministic_extract(norm)

        # Without Z3
        base = _run_llm_schedule_baseline(
            case,
            system=BaselineSystem.LLM_ONLY,
            llm_client=llm_client,
        )
        if llm_client is None:
            claimed = _naive_greedy_schedule(oracle_req)
            if case.category == BenchmarkCategory.AMBIGUOUS:
                base_errors = ["Guessed missing/ambiguous requirements instead of asking"]
            else:
                base_errors = validate_schedule(oracle_req, claimed).errors
        else:
            base_errors = ["Constraint violation detected by oracle"] if base.false_acceptance else []

        # With Z3 (TRACE-Plan)
        tp = run_trace_plan(
            case.raw_text,
            llm_client=llm_client,
            request_id=case.case_id,
            solver_timeout_ms=solver_timeout_ms,
        )
        if tp.status == PipelineStatus.VALID_SCHEDULE and tp.schedule is not None:
            tp_detail = f"Verified valid schedule (makespan={tp.schedule.makespan}, {tp.schedule.solve_time_ms:.2f} ms)"
        elif tp.status == PipelineStatus.NEEDS_CLARIFICATION and tp.clarification is not None:
            tp_detail = f"Paused safely: {tp.clarification.primary_question}"
        elif tp.diagnosis is not None:
            tp_detail = f"Proved UNSAT: {tp.diagnosis.conflicting_descriptions[0] if tp.diagnosis.conflicting_descriptions else tp.diagnosis.summary}"
        else:
            tp_detail = tp.status.value

        tp_false = (tp.status == PipelineStatus.VALID_SCHEDULE and case.category == BenchmarkCategory.AMBIGUOUS)
        out.append(
            WithoutVsWithZ3Entry(
                case_id=case.case_id,
                category=case.category,
                without_z3_claim=base.actual_status.value,
                without_z3_errors=base_errors,
                without_z3_false_accept=base.false_acceptance,
                with_z3_status=tp.status.value,
                with_z3_detail=tp_detail,
                with_z3_false_accept=tp_false,
            )
        )
    return out


def format_without_vs_with_z3_markdown(entries: list[WithoutVsWithZ3Entry]) -> str:
    """Format side-by-side Without Z3 vs With Z3 comparison as a Markdown table."""
    lines = [
        "| Case | Category | Without Z3 (Claimed / Actual Problem) | With Z3 (TRACE-Plan Result) |",
        "| --- | --- | --- | --- |",
    ]
    for e in entries:
        err_note = "; ".join(e.without_z3_errors[:2]) if e.without_z3_errors else "Valid"
        flag = "FALSE ACCEPT: " if e.without_z3_false_accept else ""
        lines.append(
            f"| `{e.case_id}` | {e.category.value} | "
            f"`{e.without_z3_claim}` ({flag}{err_note}) | "
            f"`{e.with_z3_status}` — {e.with_z3_detail} |"
        )
    return "\n".join(lines)
