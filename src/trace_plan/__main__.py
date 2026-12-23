"""Command-line interface for running TRACE-Plan and benchmark comparisons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from trace_plan.audit import AuditLogger
from trace_plan.benchmarks import build_benchmark_suite
from trace_plan.eval import (
    format_report_markdown,
    format_without_vs_with_z3_markdown,
    run_benchmark_comparison,
    run_without_vs_with_z3_comparison,
)
from trace_plan.llm import GeminiClient, LLMClient, OpenAICompatibleClient
from trace_plan.pipeline import PipelineStatus, run_trace_plan


def _build_client(args: argparse.Namespace) -> LLMClient | None:
    if args.provider == "deterministic":
        return None
    if args.provider == "ollama":
        return OpenAICompatibleClient(
            model=args.model or "llama3.1:8b",
            base_url=args.base_url or "http://localhost:11434/v1",
        )
    if args.provider == "openai":
        return OpenAICompatibleClient(
            model=args.model or "gpt-4o-mini",
            base_url=args.base_url or "https://api.openai.com/v1",
        )
    if args.provider == "gemini":
        return GeminiClient(model=args.model or "gemini-2.5-flash")
    raise ValueError(f"Unsupported provider: {args.provider}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trace-plan", description="TRACE-Plan CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--provider",
        choices=["deterministic", "ollama", "openai", "gemini"],
        default="deterministic",
    )
    common.add_argument("--model", default=None)
    common.add_argument("--base-url", default=None)
    common.add_argument("--timeout-ms", type=int, default=5000)

    solve_p = sub.add_parser("solve", parents=[common], help="Solve a scheduling request")
    solve_p.add_argument("--text", default=None, help="Raw scheduling request text")
    solve_p.add_argument("--file", default=None, help="Path to text file containing request")
    solve_p.add_argument("--max-repairs", type=int, default=3)
    solve_p.add_argument("--audit-log", default=None)

    bench_p = sub.add_parser("benchmark", parents=[common], help="Run baseline comparison suite")
    bench_p.add_argument("--quick", action="store_true", help="Skip 50/100-task scaling cases")
    bench_p.add_argument("--output-json", default=None, help="Optional path to save full JSON report")

    sub.add_parser(
        "compare",
        parents=[common],
        help="Show side-by-side comparison: Without Z3 vs With Z3 (TRACE-Plan)",
    )

    args = parser.parse_args(argv)
    client = _build_client(args)

    if args.command == "solve":
        if args.text:
            raw_text = args.text
        elif args.file:
            raw_text = Path(args.file).read_text(encoding="utf-8")
        else:
            raw_text = sys.stdin.read()

        logger = AuditLogger(args.audit_log) if args.audit_log else None
        out = run_trace_plan(
            raw_text,
            llm_client=client,
            max_repairs=args.max_repairs,
            solver_timeout_ms=args.timeout_ms,
            audit_logger=logger,
        )
        print(f"Status: {out.status.value} (request_id={out.request_id})")
        if out.status == PipelineStatus.NEEDS_CLARIFICATION and out.clarification:
            print(f"Clarification needed: {out.clarification.primary_question}")
        elif out.status == PipelineStatus.VALID_SCHEDULE and out.schedule:
            print(f"Makespan: {out.schedule.makespan} | Solve: {out.schedule.solve_time_ms:.2f} ms")
            for entry in out.schedule.entries:
                print(f"  - {entry.task_id}: [{entry.start}, {entry.end}) (dur={entry.duration})")
        elif out.diagnosis:
            print(out.diagnosis.summary)
            if out.repair_blocked_reason:
                print(f"Repair blocked: {out.repair_blocked_reason}")
        return 0

    if args.command == "benchmark":
        suite = build_benchmark_suite(include_large_scaling=not args.quick)
        report = run_benchmark_comparison(
            cases=suite,
            llm_client=client,
            solver_timeout_ms=args.timeout_ms,
        )
        print(format_report_markdown(report))
        if args.output_json:
            Path(args.output_json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return 0

    if args.command == "compare":
        entries = run_without_vs_with_z3_comparison(
            llm_client=client,
            solver_timeout_ms=args.timeout_ms,
        )
        print(format_without_vs_with_z3_markdown(entries))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
