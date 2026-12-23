"""LLM-based and deterministic fallback extraction into canonical PlanRequest."""

from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel

from trace_plan.llm import LLMClient
from trace_plan.normalizer import NormalizedInput
from trace_plan.schema import (
    AvailabilityWindow,
    Dependency,
    DurationSpec,
    IntervalPolicy,
    PlanRequest,
    Resource,
    ResourceRequirement,
    SourceSpan,
    Task,
    TimeUnit,
    TraceableValue,
)


class ExtractionResult(BaseModel):
    """Canonical PlanRequest alongside LLM accounting metadata."""

    request: PlanRequest
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extraction_latency_ms: float = 0.0
    raw_model_output: str | None = None


def strip_json_fences(raw: str) -> str:
    """Remove optional ```json ... ``` markdown fences around LLM JSON output."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def build_extraction_prompts(normalized: NormalizedInput) -> tuple[str, str]:
    """Build strict schema-guided extraction prompts with provenance requirements."""
    schema_json = json.dumps(PlanRequest.model_json_schema(), indent=2)
    system_prompt = (
        "You are TRACE-Plan's structured extraction module.\n"
        "Convert the user's scheduling request into a valid JSON object matching the "
        "PlanRequest schema below.\n\n"
        "STRICT RULES:\n"
        "1. NEVER invent missing durations, deadlines, release times, or resources.\n"
        "2. If a duration or constraint is missing, vague, or ambiguous (e.g., 'TBD', "
        "'important task', 'ASAP'), set is_uncertain=true, needs_clarification=true, "
        "confidence<=0.4, and explain why in clarification_reason.\n"
        "3. Express interval durations like '2-3 hours' as min_duration=2, max_duration=3.\n"
        "4. If the request mixes time units (e.g., minutes and hours), convert ALL durations, "
        "release times, deadlines, and availability windows into minutes and set time_unit='minutes'.\n"
        "5. Populate source_span.text with the exact substring from the request.\n"
        "6. Output ONLY JSON.\n\n"
        f"PlanRequest JSON Schema:\n{schema_json}"
    )

    ambiguity_notes = ""
    if normalized.flagged_ambiguities:
        lines = [f"- '{a.phrase}': {a.reason}" for a in normalized.flagged_ambiguities]
        ambiguity_notes = "\n\nFlagged potential ambiguities:\n" + "\n".join(lines)

    user_prompt = (
        f"request_id: {normalized.capture.request_id}\n"
        f"Request text:\n{normalized.normalized_text}"
        f"{ambiguity_notes}"
    )
    return system_prompt, user_prompt


def _detect_canonical_time_unit(text: str) -> TimeUnit:
    has_hours = bool(re.search(r"\b(?:hours?|hrs?)\b", text, re.IGNORECASE))
    has_mins = bool(re.search(r"\b(?:minutes?|mins?)\b", text, re.IGNORECASE))
    if has_hours and has_mins:
        return TimeUnit.MINUTES
    if has_mins:
        return TimeUnit.MINUTES
    if has_hours:
        return TimeUnit.HOURS
    return TimeUnit.UNITS


def _scale_to_canonical(value: int, explicit_unit: str | None, canonical: TimeUnit) -> int:
    if canonical != TimeUnit.MINUTES:
        return value
    if explicit_unit and explicit_unit.lower().startswith(("h",)):
        return value * 60
    if explicit_unit and explicit_unit.lower().startswith(("m",)):
        return value
    return value


def _extract_deterministic_resources(text: str, canonical: TimeUnit) -> list[Resource]:
    resources: list[Resource] = []
    seen: set[str] = set()
    res_pattern = re.compile(
        r"Resource\s+([A-Za-z0-9_-]+)(?:\s*\(([^)]*)\))?",
        re.IGNORECASE,
    )
    for m in res_pattern.finditer(text):
        res_name = m.group(1)
        res_id = res_name.lower()
        if res_id in seen:
            continue
        seen.add(res_id)
        meta = m.group(2) or ""

        cap_match = re.search(r"capacity\s*[:=]?\s*(\d+)", meta, re.IGNORECASE)
        capacity = int(cap_match.group(1)) if cap_match else 1

        windows: list[AvailabilityWindow] = []
        for w in re.finditer(
            r"available\s+(\d+)\s*-\s*(\d+)(?:\s*(hours?|hrs?|minutes?|mins?))?",
            meta,
            re.IGNORECASE,
        ):
            unit = w.group(3)
            # If the prompt mixes units and availability omits explicit unit, assume hours if < 100
            if canonical == TimeUnit.MINUTES and unit is None:
                unit = "hours"
            windows.append(
                AvailabilityWindow(
                    start=_scale_to_canonical(int(w.group(1)), unit, canonical),
                    end=_scale_to_canonical(int(w.group(2)), unit, canonical),
                )
            )

        resources.append(
            Resource(
                id=res_id,
                name=res_name,
                capacity=capacity,
                availability=windows,
                source_span=SourceSpan(text=m.group(0), start_char=m.start(), end_char=m.end()),
            )
        )
    return resources


def deterministic_extract(normalized: NormalizedInput) -> PlanRequest:
    """Offline structured/semi-structured parser for tests and zero-LLM baseline runs."""
    text = normalized.normalized_text
    canonical_unit = _detect_canonical_time_unit(text)
    resources = _extract_deterministic_resources(text, canonical_unit)
    res_map: dict[str, Resource] = {r.id: r for r in resources}

    tasks: list[Task] = []
    raw_deps: list[tuple[str, str, SourceSpan]] = []

    # Split clauses on newlines or semicolons.
    clauses = [c.strip() for c in re.split(r"[\n;]+", text) if c.strip()]
    task_pattern = re.compile(
        r"^Task\s+([A-Za-z0-9_-]+)(?:\s+['\"]([^'\"]+)['\"])?\s*:\s*(.+)$",
        re.IGNORECASE,
    )

    for clause in clauses:
        if clause.lower().startswith("resource "):
            continue

        m = task_pattern.match(clause)
        if not m:
            continue

        task_id = m.group(1)
        task_name = m.group(2) or task_id
        body = m.group(3)

        # Duration: "3 hours", "90 minutes", "2-3 hours", "duration 4", or missing/TBD
        dur_range = re.search(
            r"(?:duration\s*[:=]?\s*|takes\s+)?(\d+)\s*-\s*(\d+)\s*(hours?|hrs?|minutes?|mins?|units?)?",
            body,
            re.IGNORECASE,
        )
        dur_single = re.search(
            r"(?:duration\s*[:=]?\s*|takes\s+)(\d+)\s*(hours?|hrs?|minutes?|mins?|units?)?\b"
            r"|(\d+)\s*(hours?|hrs?|minutes?|mins?|units?)\b",
            body,
            re.IGNORECASE,
        )

        if dur_range:
            unit = dur_range.group(3)
            lo = _scale_to_canonical(int(dur_range.group(1)), unit, canonical_unit)
            hi = _scale_to_canonical(int(dur_range.group(2)), unit, canonical_unit)
            dur_tv = TraceableValue(
                value=DurationSpec(min_duration=lo, max_duration=hi),
                source_span=SourceSpan(text=dur_range.group(0)),
                confidence=0.95,
            )
        elif dur_single:
            raw_v = int(dur_single.group(1) or dur_single.group(3))
            unit = dur_single.group(2) or dur_single.group(4)
            val = _scale_to_canonical(raw_v, unit, canonical_unit)
            dur_tv = TraceableValue(
                value=DurationSpec(min_duration=val, max_duration=val),
                source_span=SourceSpan(text=dur_single.group(0)),
                confidence=1.0,
            )
        else:
            dur_tv = TraceableValue(
                value=DurationSpec(min_duration=1, max_duration=1),
                source_span=SourceSpan(text=clause),
                confidence=0.1,
                is_uncertain=True,
                needs_clarification=True,
                clarification_reason=f"No explicit duration found for task '{task_id}'.",
            )

        rel_match = re.search(
            r"release\s*[:=]?\s*(\d+)\s*(hours?|hrs?|minutes?|mins?)?",
            body,
            re.IGNORECASE,
        )
        if rel_match:
            rel_unit = rel_match.group(2) or ("hours" if canonical_unit == TimeUnit.MINUTES else None)
            rel_val = _scale_to_canonical(int(rel_match.group(1)), rel_unit, canonical_unit)
        else:
            rel_val = 0
        rel_tv = TraceableValue(
            value=rel_val,
            source_span=SourceSpan(text=rel_match.group(0)) if rel_match else None,
        )

        dl_match = re.search(
            r"deadline\s*[:=]?\s*(\d+)\s*(hours?|hrs?|minutes?|mins?)?",
            body,
            re.IGNORECASE,
        )
        if dl_match:
            dl_unit = dl_match.group(2) or ("hours" if canonical_unit == TimeUnit.MINUTES else None)
            dl_val = _scale_to_canonical(int(dl_match.group(1)), dl_unit, canonical_unit)
            dl_tv = TraceableValue(
                value=dl_val,
                source_span=SourceSpan(text=dl_match.group(0)),
            )
        else:
            dl_tv = None

        prio_match = re.search(r"priority\s*[:=]?\s*(\d+)", body, re.IGNORECASE)
        priority = int(prio_match.group(1)) if prio_match else 1

        reqs: list[ResourceRequirement] = []
        for use_m in re.finditer(
            r"uses\s+([A-Za-z0-9_-]+)(?:\s*\(\s*(\d+)\s*\))?",
            body,
            re.IGNORECASE,
        ):
            r_name = use_m.group(1)
            r_id = r_name.lower()
            units = int(use_m.group(2)) if use_m.group(2) else 1
            if r_id not in res_map:
                res_obj = Resource(id=r_id, name=r_name, capacity=1)
                res_map[r_id] = res_obj
                resources.append(res_obj)
            reqs.append(ResourceRequirement(resource_id=r_id, units=units))

        for after_m in re.finditer(r"after\s+([A-Za-z0-9_,\s-]+?)(?:,|$)", body, re.IGNORECASE):
            preds = [p.strip() for p in after_m.group(1).split(",") if p.strip()]
            for pred_id in preds:
                raw_deps.append((pred_id, task_id, SourceSpan(text=after_m.group(0))))

        for before_m in re.finditer(r"before\s+([A-Za-z0-9_,\s-]+?)(?:,|$)", body, re.IGNORECASE):
            succs = [p.strip() for p in before_m.group(1).split(",") if p.strip()]
            for succ_id in succs:
                raw_deps.append((task_id, succ_id, SourceSpan(text=before_m.group(0))))

        tasks.append(
            Task(
                id=task_id,
                name=task_name,
                duration=dur_tv,
                release_time=rel_tv,
                deadline=dl_tv,
                resource_requirements=reqs,
                priority=priority,
                source_span=SourceSpan(text=clause),
            )
        )

    horizon_match = re.search(
        r"horizon\s*[:=]?\s*(\d+)\s*(hours?|hrs?|minutes?|mins?)?",
        text,
        re.IGNORECASE,
    )
    if horizon_match:
        h_unit = horizon_match.group(2) or ("hours" if canonical_unit == TimeUnit.MINUTES else None)
        horizon = _scale_to_canonical(int(horizon_match.group(1)), h_unit, canonical_unit)
    else:
        horizon = None

    task_ids = {t.id for t in tasks}
    seen_deps: set[tuple[str, str]] = set()
    dependencies: list[Dependency] = []
    for p, s, span in raw_deps:
        if p in task_ids and s in task_ids and (p, s) not in seen_deps:
            seen_deps.add((p, s))
            dependencies.append(Dependency(predecessor_id=p, successor_id=s, source_span=span))

    return PlanRequest(
        request_id=normalized.capture.request_id,
        raw_text=normalized.capture.raw_text,
        time_unit=canonical_unit,
        horizon=horizon,
        interval_policy=IntervalPolicy.WORST_CASE,
        tasks=tasks,
        resources=resources,
        dependencies=dependencies,
    )


def extract_plan_request(
    normalized: NormalizedInput,
    llm_client: LLMClient | None = None,
) -> ExtractionResult:
    """Extract a canonical PlanRequest using llm_client or offline deterministic fallback."""
    t0 = time.perf_counter()
    if llm_client is None:
        req = deterministic_extract(normalized)
        return ExtractionResult(
            request=req,
            llm_calls=0,
            extraction_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    system_prompt, user_prompt = build_extraction_prompts(normalized)
    resp = llm_client.generate(system_prompt, user_prompt, json_mode=True)
    cleaned = strip_json_fences(resp.content)
    payload = json.loads(cleaned)
    payload.setdefault("request_id", normalized.capture.request_id)
    payload["raw_text"] = normalized.capture.raw_text
    req = PlanRequest.model_validate(payload)

    return ExtractionResult(
        request=req,
        llm_calls=1,
        prompt_tokens=resp.usage.prompt_tokens,
        completion_tokens=resp.usage.completion_tokens,
        extraction_latency_ms=(time.perf_counter() - t0) * 1000.0,
        raw_model_output=resp.content,
    )
