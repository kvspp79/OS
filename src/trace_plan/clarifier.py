"""Deterministic Clarification Gate for TRACE-Plan."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from trace_plan.normalizer import NormalizedInput
from trace_plan.schema import (
    DurationSpec,
    PlanRequest,
    Resource,
    ResourceRequirement,
    SourceSpan,
    TraceableValue,
)


class ClarificationItem(BaseModel):
    """A specific missing or ambiguous requirement requiring user input."""

    field_path: str
    task_id: str | None = None
    reason: str
    question: str
    source_span: SourceSpan | None = None


class ClarificationReport(BaseModel):
    """Outcome of deterministic semantic checks before invoking Z3."""

    needs_clarification: bool
    items: list[ClarificationItem] = Field(default_factory=list)
    primary_question: str | None = None


def check_clarifications(
    request: PlanRequest,
    normalized: NormalizedInput | None = None,
    *,
    confidence_threshold: float = 0.7,
) -> ClarificationReport:
    """Pause and return targeted clarification questions when essentials are unclear.

    Note: Explicit numerical/structural conflicts (e.g., circular dependencies or
    deadlines shorter than stated durations) are intentionally NOT blocked here so
    that Z3 can formally prove UNSAT and produce a traceable unsat core.
    """
    items: list[ClarificationItem] = []

    if not request.tasks:
        items.append(
            ClarificationItem(
                field_path="tasks",
                reason="No tasks were extracted from the request.",
                question="Which tasks need to be scheduled, and how long does each take?",
            )
        )

    for task in request.tasks:
        dur = task.duration
        if dur.needs_clarification or (dur.is_uncertain and dur.confidence < confidence_threshold):
            items.append(
                ClarificationItem(
                    field_path=f"tasks[{task.id}].duration",
                    task_id=task.id,
                    reason=dur.clarification_reason or "Task duration is missing or uncertain.",
                    question=(
                        f"How long does task '{task.name}' ({task.id}) take "
                        f"(exact duration or min-max range)?"
                    ),
                    source_span=dur.source_span or task.source_span,
                )
            )

        rel = task.release_time
        if rel.needs_clarification or (rel.is_uncertain and rel.confidence < confidence_threshold):
            items.append(
                ClarificationItem(
                    field_path=f"tasks[{task.id}].release_time",
                    task_id=task.id,
                    reason=rel.clarification_reason or "Task release time is uncertain.",
                    question=f"What is the earliest start time for task '{task.name}' ({task.id})?",
                    source_span=rel.source_span or task.source_span,
                )
            )

        if task.deadline is not None:
            dl = task.deadline
            if dl.needs_clarification or (dl.is_uncertain and dl.confidence < confidence_threshold):
                items.append(
                    ClarificationItem(
                        field_path=f"tasks[{task.id}].deadline",
                        task_id=task.id,
                        reason=dl.clarification_reason or "Task deadline is uncertain.",
                        question=f"What is the exact deadline for task '{task.name}' ({task.id})?",
                        source_span=dl.source_span or task.source_span,
                    )
                )

    if normalized is not None and normalized.flagged_ambiguities:
        priorities = {t.priority for t in request.tasks}
        for amb in normalized.flagged_ambiguities:
            low = amb.phrase.lower()
            # If user wrote "important task" but priorities are undifferentiated, ask!
            if "important" in low and len(priorities) <= 1 and len(request.tasks) > 1:
                items.append(
                    ClarificationItem(
                        field_path="tasks[*].priority",
                        reason=amb.reason,
                        question=(
                            f"You wrote '{amb.phrase}'—which specific task(s) should be "
                            "prioritized or scheduled first?"
                        ),
                        source_span=SourceSpan(
                            text=amb.phrase,
                            start_char=amb.start_char,
                            end_char=amb.end_char,
                        ),
                    )
                )
            elif any(tok in low for tok in ("tbd", "unknown", "to be decided")):
                items.append(
                    ClarificationItem(
                        field_path="raw_text",
                        reason=amb.reason,
                        question=(
                            f"Your request contains '{amb.phrase}'. Please provide the "
                            "concrete duration, deadline, or resource value."
                        ),
                        source_span=SourceSpan(
                            text=amb.phrase,
                            start_char=amb.start_char,
                            end_char=amb.end_char,
                        ),
                    )
                )
            elif any(tok in low for tok in ("someone", "anybody", "some worker")):
                items.append(
                    ClarificationItem(
                        field_path="resources",
                        reason=amb.reason,
                        question=(
                            f"You mentioned '{amb.phrase}'. Which specific resource or "
                            "worker should be assigned, and how many are available?"
                        ),
                        source_span=SourceSpan(
                            text=amb.phrase,
                            start_char=amb.start_char,
                            end_char=amb.end_char,
                        ),
                    )
                )

    primary = items[0].question if items else None
    return ClarificationReport(
        needs_clarification=len(items) > 0,
        items=items,
        primary_question=primary,
    )


class ClarificationAnswer(BaseModel):
    """Structured or free-text user answer resolving a ClarificationItem."""

    field_path: str
    task_id: str | None = None
    answer_text: str
    duration: DurationSpec | None = None
    deadline: int | None = None
    release_time: int | None = None
    priority: int | None = None
    resource_id: str | None = None
    resource_name: str | None = None
    resource_capacity: int | None = None


def _parse_duration_from_answer(text: str) -> DurationSpec | None:
    rng = re.search(r"(\d+)\s*-\s*(\d+)", text)
    if rng:
        return DurationSpec(min_duration=int(rng.group(1)), max_duration=int(rng.group(2)))
    single = re.search(r"(\d+)", text)
    if single:
        v = int(single.group(1))
        return DurationSpec(min_duration=v, max_duration=v)
    return None


def apply_clarifications(
    request: PlanRequest,
    answers: list[ClarificationAnswer],
) -> PlanRequest:
    """Apply user clarification answers onto a cloned PlanRequest with provenance."""
    updated = request.model_copy(deep=True)
    task_map = {t.id: t for t in updated.tasks}
    res_map = {r.id: r for r in updated.resources}

    for ans in answers:
        span = SourceSpan(text=ans.answer_text)
        task = task_map.get(ans.task_id) if ans.task_id else None

        if ans.field_path.endswith(".duration") and task is not None:
            dur = ans.duration or _parse_duration_from_answer(ans.answer_text)
            if dur is not None:
                task.duration = TraceableValue(
                    value=dur,
                    source_span=span,
                    confidence=1.0,
                    is_uncertain=False,
                    needs_clarification=False,
                )
        elif ans.field_path.endswith(".release_time") and task is not None:
            val = ans.release_time
            if val is None:
                m = re.search(r"(\d+)", ans.answer_text)
                val = int(m.group(1)) if m else None
            if val is not None:
                task.release_time = TraceableValue(
                    value=val,
                    source_span=span,
                    confidence=1.0,
                    is_uncertain=False,
                    needs_clarification=False,
                )
        elif ans.field_path.endswith(".deadline") and task is not None:
            val = ans.deadline
            if val is None:
                m = re.search(r"(\d+)", ans.answer_text)
                val = int(m.group(1)) if m else None
            if val is not None:
                task.deadline = TraceableValue(
                    value=val,
                    source_span=span,
                    confidence=1.0,
                    is_uncertain=False,
                    needs_clarification=False,
                )
        elif "priority" in ans.field_path:
            if task is not None:
                task.priority = ans.priority if ans.priority is not None else 10
            else:
                # Match task id or name mentioned in answer_text
                for t in updated.tasks:
                    if re.search(rf"\b{re.escape(t.id)}\b", ans.answer_text, re.IGNORECASE) or (
                        t.name.lower() in ans.answer_text.lower()
                    ):
                        t.priority = ans.priority if ans.priority is not None else 10
        elif ans.field_path == "resources":
            r_name = ans.resource_name or ans.answer_text.strip().split()[0]
            r_id = (ans.resource_id or r_name).lower()
            cap = ans.resource_capacity or 1
            if r_id not in res_map:
                new_res = Resource(id=r_id, name=r_name, capacity=cap, source_span=span)
                res_map[r_id] = new_res
                updated.resources.append(new_res)
            if task is not None and not any(
                rr.resource_id == r_id for rr in task.resource_requirements
            ):
                task.resource_requirements.append(ResourceRequirement(resource_id=r_id, units=1))

    return PlanRequest.model_validate(updated.model_dump())
