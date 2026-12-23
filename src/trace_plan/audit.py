"""Structured JSONL audit logger for TRACE-Plan runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from trace_plan.pipeline import PipelineOutcome
from trace_plan.replan import ScheduleSnapshot


class AuditRecord(BaseModel):
    """Complete audit trace for a single static run or dynamic replan snapshot."""

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_input: str
    normalized_input: str
    extracted_json: dict[str, Any] | None = None
    clarifications: list[str] = Field(default_factory=list)
    pipeline_status: str
    z3_status: str | None = None
    repair_count: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    solver_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    validation_passed: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    snapshot_version: int | None = None


class AuditLogger:
    """In-memory and optional JSONL file logger for TRACE-Plan evaluation."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.records: list[AuditRecord] = []

    def _emit(self, record: AuditRecord) -> AuditRecord:
        self.records.append(record)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(record.model_dump_json() + "\n")
        return record

    def record_outcome(self, outcome: PipelineOutcome) -> AuditRecord:
        """Record a static pipeline outcome."""
        clar_questions = (
            [item.question for item in outcome.clarification.items]
            if outcome.clarification is not None
            else []
        )
        record = AuditRecord(
            request_id=outcome.request_id,
            raw_input=outcome.normalized.capture.raw_text,
            normalized_input=outcome.normalized.normalized_text,
            extracted_json=(
                json.loads(outcome.request.model_dump_json())
                if outcome.request is not None
                else None
            ),
            clarifications=clar_questions,
            pipeline_status=outcome.status.value,
            z3_status=outcome.schedule.status.value if outcome.schedule else None,
            repair_count=outcome.repair_attempts,
            llm_calls=outcome.llm_calls,
            prompt_tokens=outcome.prompt_tokens,
            completion_tokens=outcome.completion_tokens,
            solver_time_ms=outcome.schedule.solve_time_ms if outcome.schedule else 0.0,
            total_latency_ms=outcome.total_latency_ms,
            validation_passed=(
                outcome.validation.is_valid if outcome.validation is not None else False
            ),
            validation_errors=(
                list(outcome.validation.errors) if outcome.validation is not None else []
            ),
        )
        return self._emit(record)

    def record_replan(self, snapshot: ScheduleSnapshot, raw_input: str = "") -> AuditRecord:
        """Record a dynamic replanning snapshot."""
        record = AuditRecord(
            request_id=snapshot.request.request_id,
            raw_input=raw_input or (snapshot.event.description if snapshot.event else ""),
            normalized_input=snapshot.event.event_type.value if snapshot.event else "",
            extracted_json=json.loads(snapshot.request.model_dump_json()),
            pipeline_status="REPLAN_VALID",
            z3_status=snapshot.result.status.value,
            solver_time_ms=snapshot.result.solve_time_ms,
            total_latency_ms=snapshot.result.solve_time_ms,
            validation_passed=snapshot.validation.is_valid,
            validation_errors=list(snapshot.validation.errors),
            snapshot_version=snapshot.version,
        )
        return self._emit(record)
