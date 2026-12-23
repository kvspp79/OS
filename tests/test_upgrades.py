"""Tests for upgrades 1-4: unit normalization, strict guardrails, clarification resume, and prose/Z3 comparison."""

from __future__ import annotations

import json

from trace_plan import (
    AvailabilityWindow,
    BaselineSystem,
    ClarificationAnswer,
    Dependency,
    DurationSpec,
    MockLLMClient,
    PipelineStatus,
    PlanRequest,
    Resource,
    Task,
    TimeUnit,
    TraceableValue,
    build_prose_benchmark_suite,
    compute_extraction_metrics,
    detect_silent_relaxation,
    format_without_vs_with_z3_markdown,
    resume_with_clarifications,
    run_benchmark_comparison,
    run_trace_plan,
    run_without_vs_with_z3_comparison,
)
from trace_plan.__main__ import main as cli_main
from trace_plan.schema import ResourceRequirement, SourceSpan


def _tv(val, span_text: str | None = None):
    return TraceableValue(
        value=val,
        source_span=SourceSpan(text=span_text or str(val)),
    )


def _dur(lo: int, hi: int | None = None) -> TraceableValue[DurationSpec]:
    return TraceableValue(
        value=DurationSpec(min_duration=lo, max_duration=hi if hi is not None else lo),
        source_span=SourceSpan(text=f"{lo}"),
    )


def test_mixed_time_units_converted_consistently_to_minutes() -> None:
    raw = (
        "Resource Oven (capacity 1, available 0-6 hours)\n"
        "Task t1 'Prep': 90 minutes, deadline 2 hours\n"
        "Task t2 'Bake': 2 hours, after t1, uses Oven, deadline 4 hours"
    )
    out = run_trace_plan(raw, request_id="mix-1")
    assert out.status == PipelineStatus.VALID_SCHEDULE
    assert out.request is not None
    assert out.request.time_unit == TimeUnit.MINUTES
    assert out.schedule is not None
    entries = {e.task_id: e for e in out.schedule.entries}
    assert entries["t1"].duration == 90
    assert entries["t2"].duration == 120
    assert entries["t1"].end <= 120
    assert entries["t2"].start >= entries["t1"].end
    assert entries["t2"].end <= 240
    assert out.validation is not None and out.validation.is_valid


def test_silent_relaxation_guardrail_catches_all_constraint_types() -> None:
    raw = (
        "Resource Oven (capacity 1, available 2-10)\n"
        "Task t1 'Prep': 4 hours, release 2, uses Oven, deadline 8\n"
        "Task t2 'Bake': 3 hours, after t1, uses Oven, deadline 12\n"
        "horizon 15"
    )
    base = PlanRequest(
        request_id="g-1",
        raw_text=raw,
        horizon=15,
        resources=[
            Resource(
                id="oven",
                name="Oven",
                capacity=1,
                availability=[AvailabilityWindow(start=2, end=10)],
                source_span=SourceSpan(text="Resource Oven (capacity 1, available 2-10)"),
            )
        ],
        tasks=[
            Task(
                id="t1",
                name="Prep",
                duration=_dur(4),
                release_time=_tv(2, "release 2"),
                deadline=_tv(8, "deadline 8"),
                resource_requirements=[ResourceRequirement(resource_id="oven", units=1)],
            ),
            Task(
                id="t2",
                name="Bake",
                duration=_dur(3),
                deadline=_tv(12, "deadline 12"),
                resource_requirements=[ResourceRequirement(resource_id="oven", units=1)],
            ),
        ],
        dependencies=[Dependency(predecessor_id="t1", successor_id="t2", min_lag=1)],
    )

    # 1. Dropping resource requirement on t1
    cand_drop_res = base.model_copy(deep=True)
    cand_drop_res.tasks[0].resource_requirements = []
    v1 = detect_silent_relaxation(base, cand_drop_res)
    assert any("dropped resource requirement" in v for v in v1)

    # 2. Lowering release_time silently
    cand_rel = base.model_copy(deep=True)
    cand_rel.tasks[0].release_time = _tv(0, "0")
    v2 = detect_silent_relaxation(base, cand_rel)
    assert any("release_time" in v for v in v2)

    # 3. Widening availability window silently
    cand_win = base.model_copy(deep=True)
    cand_win.resources[0].availability = [AvailabilityWindow(start=0, end=20)]
    v3 = detect_silent_relaxation(base, cand_win)
    assert any("availability window" in v for v in v3)

    # 4. Loosening horizon silently
    cand_hor = base.model_copy(deep=True)
    cand_hor.horizon = 30
    v4 = detect_silent_relaxation(base, cand_hor)
    assert any("horizon" in v for v in v4)

    # 5. Reducing min_lag silently
    cand_lag = base.model_copy(deep=True)
    cand_lag.dependencies[0].min_lag = 0
    v5 = detect_silent_relaxation(base, cand_lag)
    assert any("min_lag" in v for v in v5)


def test_clarification_pause_and_resume_flow() -> None:
    paused = run_trace_plan(
        "Task t1 'Write Spec': TBD\nTask t2 'Review': 2 hours, after t1, deadline 8",
        request_id="clar-resume",
    )
    assert paused.status == PipelineStatus.NEEDS_CLARIFICATION
    assert paused.clarification is not None

    ans = [
        ClarificationAnswer(
            field_path="tasks[t1].duration",
            task_id="t1",
            answer_text="3 hours",
            duration=DurationSpec(min_duration=3, max_duration=3),
        )
    ]
    resumed = resume_with_clarifications(paused, ans)
    assert resumed.status == PipelineStatus.VALID_SCHEDULE
    assert resumed.validation is not None and resumed.validation.is_valid
    assert resumed.schedule is not None
    entries = {e.task_id: e for e in resumed.schedule.entries}
    assert entries["t1"].duration == 3
    assert entries["t2"].start >= entries["t1"].end


def test_prose_extraction_metrics_and_repair_recovery() -> None:
    suite = build_prose_benchmark_suite()
    case1 = suite[0]  # prose-clean-1

    # Simulate an LLM that mis-extracts t2 duration as 10 on the first pass (UNSAT with deadline 14)
    # then repairs t2 duration to 5 (grounded in "5 hours") on the second pass.
    bad_first = case1.ground_truth_request.model_copy(deep=True)
    bad_first.tasks[1].duration = TraceableValue(
        value=DurationSpec(min_duration=10, max_duration=10),
        source_span=SourceSpan(text="10"),
    )
    good_second = case1.ground_truth_request.model_copy(deep=True)
    good_second.tasks[0].source_span = SourceSpan(text="slice the model")
    good_second.tasks[1].source_span = SourceSpan(text="print the casing")
    good_second.tasks[1].duration = TraceableValue(
        value=DurationSpec(min_duration=5, max_duration=5),
        source_span=SourceSpan(text="5 hours"),
    )
    good_second.tasks[2].source_span = SourceSpan(text="print the bracket")

    # Test llm_z3_no_repair fails (UNSAT) while trace_plan recovers via bounded repair!
    no_rep_client = MockLLMClient(responses=[bad_first.model_dump_json()])
    no_rep_metrics = run_benchmark_comparison(
        cases=[case1],
        systems=[BaselineSystem.LLM_Z3_NO_REPAIR],
        llm_client=no_rep_client,
    )
    assert no_rep_metrics.summaries[0].accuracy == 0.0

    tp_client = MockLLMClient(
        responses=[bad_first.model_dump_json(), good_second.model_dump_json()]
    )
    tp_metrics = run_benchmark_comparison(
        cases=[case1],
        systems=[BaselineSystem.TRACE_PLAN],
        llm_client=tp_client,
    )
    assert tp_metrics.summaries[0].accuracy == 1.0
    assert tp_metrics.summaries[0].avg_task_f1 == 1.0

    ext = compute_extraction_metrics(good_second, case1.ground_truth_request)
    assert ext.task_f1 == 1.0
    assert ext.dependency_f1 == 1.0
    assert ext.duration_accuracy == 1.0
    assert ext.span_grounding_rate > 0.5


def test_without_vs_with_z3_comparison_and_cli(capsys) -> None:
    entries = run_without_vs_with_z3_comparison()
    assert any(e.without_z3_false_accept for e in entries)
    assert all(not e.with_z3_false_accept for e in entries)
    md = format_without_vs_with_z3_markdown(entries)
    assert "FALSE ACCEPT" in md

    rc = cli_main(["compare"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Without Z3" in out and "With Z3" in out
