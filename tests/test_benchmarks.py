"""Tests for benchmark suite, scaling (10..100 tasks), and baseline comparison."""

from __future__ import annotations

from trace_plan import (
    BaselineSystem,
    build_benchmark_suite,
    format_report_markdown,
    run_benchmark_comparison,
)
from trace_plan.__main__ import main as cli_main


def test_full_benchmark_comparison_and_scaling() -> None:
    suite = build_benchmark_suite(include_large_scaling=True)
    # Ensure 100-task scaling case is included
    assert any(c.num_tasks == 100 for c in suite)

    report = run_benchmark_comparison(cases=suite)
    by_sys = {s.system: s for s in report.summaries}

    tp = by_sys[BaselineSystem.TRACE_PLAN]
    llm_only = by_sys[BaselineSystem.LLM_ONLY]

    assert tp.accuracy == 1.0, f"TRACE-Plan missed cases: {report.case_results}"
    assert tp.false_acceptance_rate == 0.0
    assert tp.ambiguous_caught == tp.ambiguous_total
    assert llm_only.false_acceptance_rate > 0.0

    md = format_report_markdown(report)
    assert "trace_plan" in md


def test_cli_solve_and_benchmark(capsys) -> None:
    rc_solve = cli_main(
        ["solve", "--text", "Task t1 'Alpha': 2 hours, deadline 4\nTask t2 'Beta': 1 hour, after t1, deadline 6"]
    )
    assert rc_solve == 0
    captured = capsys.readouterr()
    assert "VALID_SCHEDULE" in captured.out

    rc_bench = cli_main(["benchmark", "--quick"])
    assert rc_bench == 0
    bench_out = capsys.readouterr()
    assert "trace_plan" in bench_out.out
