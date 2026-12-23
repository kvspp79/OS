"""Tests for noise normalization, clarification gate, bounded repair, and audit logging."""

from __future__ import annotations

import json
from pathlib import Path

from trace_plan import (
    AuditLogger,
    MockLLMClient,
    PipelineStatus,
    capture_and_normalize,
    run_trace_plan,
)


def test_normalizer_preserves_raw_and_fixes_safe_typos() -> None:
    raw = "Taks t1 'Build':  2–3 houres,  deadlin 6"
    norm = capture_and_normalize(raw, request_id="norm-1")
    assert norm.capture.raw_text == raw
    assert "Task t1" in norm.normalized_text
    assert "2-3 hours" in norm.normalized_text
    assert "deadline 6" in norm.normalized_text
    assert len(norm.edits) >= 3


def test_clarification_gate_pauses_on_ambiguous_inputs() -> None:
    out_missing = run_trace_plan("Task t1 'Draft Report': TBD\nTask t2 'Review': 2 hours, after t1")
    assert out_missing.status == PipelineStatus.NEEDS_CLARIFICATION
    assert out_missing.clarification is not None
    assert out_missing.clarification.primary_question is not None

    out_vague = run_trace_plan(
        "Do the important task first.\n"
        "Task t1 'Audit': 3 hours, deadline 10\n"
        "Task t2 'Cleanup': 2 hours, deadline 10"
    )
    assert out_vague.status == PipelineStatus.NEEDS_CLARIFICATION
    assert any("important task" in item.question for item in out_vague.clarification.items)


def test_bounded_repair_fixes_extraction_mistake_with_grounded_span() -> None:
    raw = "Task t1 'Prep': 2 hours, deadline 5\nTask t2 'Run': 2 hours, after t1, deadline 5"

    # First LLM call mis-extracts t1 duration as 6 (causing UNSAT with deadline 5).
    bad_extract = {
        "request_id": "rep-1",
        "tasks": [
            {
                "id": "t1",
                "name": "Prep",
                "duration": {"value": {"min_duration": 6, "max_duration": 6}, "source_span": {"text": "6"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
            {
                "id": "t2",
                "name": "Run",
                "duration": {"value": {"min_duration": 2, "max_duration": 2}, "source_span": {"text": "2 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
        ],
        "dependencies": [{"predecessor_id": "t1", "successor_id": "t2"}],
    }
    # Second LLM call (repair #1) corrects t1 duration to 2, grounded in "2 hours" from raw_text.
    fixed_extract = {
        "request_id": "rep-1",
        "tasks": [
            {
                "id": "t1",
                "name": "Prep",
                "duration": {"value": {"min_duration": 2, "max_duration": 2}, "source_span": {"text": "2 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
            {
                "id": "t2",
                "name": "Run",
                "duration": {"value": {"min_duration": 2, "max_duration": 2}, "source_span": {"text": "2 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
        ],
        "dependencies": [{"predecessor_id": "t1", "successor_id": "t2"}],
    }

    client = MockLLMClient(responses=[json.dumps(bad_extract), json.dumps(fixed_extract)])
    out = run_trace_plan(raw, llm_client=client, request_id="rep-1", max_repairs=3)

    assert out.status == PipelineStatus.VALID_SCHEDULE
    assert out.repair_attempts == 1
    assert out.llm_calls == 2
    assert out.validation is not None and out.validation.is_valid


def test_silent_relaxation_guardrail_blocks_ungrounded_relaxation() -> None:
    raw = "Task t1 'Prep': 4 hours, deadline 5\nTask t2 'Run': 4 hours, after t1, deadline 5"

    faithful_extract = {
        "request_id": "guard-1",
        "tasks": [
            {
                "id": "t1",
                "name": "Prep",
                "duration": {"value": {"min_duration": 4, "max_duration": 4}, "source_span": {"text": "4 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
            {
                "id": "t2",
                "name": "Run",
                "duration": {"value": {"min_duration": 4, "max_duration": 4}, "source_span": {"text": "4 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
        ],
        "dependencies": [{"predecessor_id": "t1", "successor_id": "t2"}],
    }
    # LLM tries to silently push deadline to 10 (not in raw_text!) to force SAT.
    silent_relax = {
        "request_id": "guard-1",
        "tasks": [
            {
                "id": "t1",
                "name": "Prep",
                "duration": {"value": {"min_duration": 4, "max_duration": 4}, "source_span": {"text": "4 hours"}},
                "deadline": {"value": 5, "source_span": {"text": "deadline 5"}},
            },
            {
                "id": "t2",
                "name": "Run",
                "duration": {"value": {"min_duration": 4, "max_duration": 4}, "source_span": {"text": "4 hours"}},
                "deadline": {"value": 10},
            },
        ],
        "dependencies": [{"predecessor_id": "t1", "successor_id": "t2"}],
    }

    client = MockLLMClient(responses=[json.dumps(faithful_extract), json.dumps(silent_relax)])
    out = run_trace_plan(raw, llm_client=client, request_id="guard-1", max_repairs=3)

    assert out.status == PipelineStatus.REPAIR_BLOCKED
    assert out.repair_blocked_reason is not None
    assert "Silently relaxed deadline" in out.repair_blocked_reason


def test_audit_logger_persists_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    logger = AuditLogger(log_file)

    out = run_trace_plan(
        "Task t1 'Step 1': 2 hours, deadline 4\nTask t2 'Step 2': 3 hours, after t1, deadline 8",
        request_id="audit-1",
        audit_logger=logger,
    )
    assert out.status == PipelineStatus.VALID_SCHEDULE
    assert len(logger.records) == 1
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["request_id"] == "audit-1"
    assert parsed["validation_passed"] is True
