"""Canonical Pydantic v2 schemas with field-level traceability for TRACE-Plan."""

from __future__ import annotations

from enum import Enum
from typing import Generic, TypeVar

from pydantic import BaseModel, Field, model_validator

T = TypeVar("T")


class SourceSpan(BaseModel):
    """Links an extracted field back to its exact span in the raw user input."""

    text: str
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_offsets(self) -> SourceSpan:
        if (
            self.start_char is not None
            and self.end_char is not None
            and self.end_char < self.start_char
        ):
            raise ValueError("end_char must be >= start_char")
        return self


class TraceableValue(BaseModel, Generic[T]):
    """Wraps a parsed value with provenance and uncertainty metadata."""

    value: T
    source_span: SourceSpan | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_uncertain: bool = False
    needs_clarification: bool = False
    clarification_reason: str | None = None


class IntervalPolicy(str, Enum):
    """Explicit policy for converting duration intervals into deterministic durations."""

    WORST_CASE = "worst_case"
    BEST_CASE = "best_case"
    MIDPOINT = "midpoint"


class TimeUnit(str, Enum):
    """Canonical time unit used for all integer timestamps/durations in a PlanRequest."""

    UNITS = "units"
    MINUTES = "minutes"
    HOURS = "hours"


class DurationSpec(BaseModel):
    """Fixed duration (min == max) or bounded interval duration."""

    min_duration: int = Field(gt=0)
    max_duration: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> DurationSpec:
        if self.max_duration < self.min_duration:
            raise ValueError(
                f"max_duration ({self.max_duration}) must be >= min_duration ({self.min_duration})"
            )
        return self

    def resolve(self, policy: IntervalPolicy = IntervalPolicy.WORST_CASE) -> int:
        """Resolve an interval duration to an integer under an explicit policy."""
        if policy == IntervalPolicy.WORST_CASE:
            return self.max_duration
        if policy == IntervalPolicy.BEST_CASE:
            return self.min_duration
        return (self.min_duration + self.max_duration + 1) // 2


class AvailabilityWindow(BaseModel):
    """Half-open availability interval [start, end) for a resource."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_window(self) -> AvailabilityWindow:
        if self.end <= self.start:
            raise ValueError(f"availability end ({self.end}) must be > start ({self.start})")
        return self


class Resource(BaseModel):
    """A capacitated resource with optional availability windows."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    capacity: int = Field(default=1, ge=1)
    availability: list[AvailabilityWindow] = Field(default_factory=list)
    source_span: SourceSpan | None = None


class DependencyType(str, Enum):
    """Supported precedence relationships between tasks."""

    FINISH_TO_START = "finish_to_start"


class Dependency(BaseModel):
    """Precedence constraint: successor starts at or after predecessor finishes + min_lag."""

    predecessor_id: str = Field(min_length=1)
    successor_id: str = Field(min_length=1)
    kind: DependencyType = DependencyType.FINISH_TO_START
    min_lag: int = Field(default=0, ge=0)
    source_span: SourceSpan | None = None

    @model_validator(mode="after")
    def _validate_not_self(self) -> Dependency:
        if self.predecessor_id == self.successor_id:
            raise ValueError(f"self-dependency on task '{self.predecessor_id}' is not allowed")
        return self


class ResourceRequirement(BaseModel):
    """Amount of a resource required by a task throughout its execution."""

    resource_id: str = Field(min_length=1)
    units: int = Field(default=1, ge=1)


class Task(BaseModel):
    """A finite, non-preemptive task to schedule."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    duration: TraceableValue[DurationSpec]
    release_time: TraceableValue[int] = Field(default_factory=lambda: TraceableValue(value=0))
    deadline: TraceableValue[int] | None = None
    resource_requirements: list[ResourceRequirement] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1)
    fixed_start: int | None = Field(default=None, ge=0)
    source_span: SourceSpan | None = None

    @model_validator(mode="after")
    def _validate_task_times(self) -> Task:
        if self.release_time.value < 0:
            raise ValueError("release_time must be >= 0")
        if self.deadline is not None and self.deadline.value <= 0:
            raise ValueError("deadline must be > 0")
        return self


class PlanRequest(BaseModel):
    """Canonical input to the deterministic Z3 encoder and independent validator."""

    request_id: str = Field(min_length=1)
    raw_text: str | None = None
    time_unit: TimeUnit = TimeUnit.UNITS
    horizon: int | None = Field(default=None, gt=0)
    interval_policy: IntervalPolicy = IntervalPolicy.WORST_CASE
    tasks: list[Task]
    resources: list[Resource] = Field(default_factory=list)
    dependencies: list[Dependency] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_references(self) -> PlanRequest:
        task_ids = [t.id for t in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("duplicate task IDs found in PlanRequest")
        task_id_set = set(task_ids)

        resource_ids = [r.id for r in self.resources]
        if len(resource_ids) != len(set(resource_ids)):
            raise ValueError("duplicate resource IDs found in PlanRequest")
        resource_id_set = set(resource_ids)

        for dep in self.dependencies:
            if dep.predecessor_id not in task_id_set:
                raise ValueError(f"dependency references unknown predecessor '{dep.predecessor_id}'")
            if dep.successor_id not in task_id_set:
                raise ValueError(f"dependency references unknown successor '{dep.successor_id}'")

        for task in self.tasks:
            for req in task.resource_requirements:
                if req.resource_id not in resource_id_set:
                    raise ValueError(
                        f"task '{task.id}' references unknown resource '{req.resource_id}'"
                    )

        return self


class SolverStatus(str, Enum):
    """Explicit 3-valued solver outcome; UNKNOWN is never treated as valid."""

    SAT = "SAT"
    UNSAT = "UNSAT"
    UNKNOWN = "UNKNOWN"


class ConstraintTrace(BaseModel):
    """Maps a Z3 tracked constraint ID back to its human-readable requirement."""

    constraint_id: str
    category: str
    description: str
    task_ids: list[str] = Field(default_factory=list)
    resource_id: str | None = None


class ScheduleEntry(BaseModel):
    """Scheduled start/end times for a single task."""

    task_id: str
    start: int
    end: int
    duration: int
    resources_used: dict[str, int] = Field(default_factory=dict)


class ScheduleResult(BaseModel):
    """Output of the trusted Z3 solver, including traceability and unsat diagnostics."""

    request_id: str
    status: SolverStatus
    entries: list[ScheduleEntry] = Field(default_factory=list)
    makespan: int | None = None
    solve_time_ms: float = Field(ge=0.0)
    unsat_core_ids: list[str] = Field(default_factory=list)
    unsat_explanations: list[str] = Field(default_factory=list)
    constraint_traces: dict[str, ConstraintTrace] = Field(default_factory=dict)
    unknown_reason: str | None = None


class ValidationReport(BaseModel):
    """Output of the independent non-Z3 schedule validator."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    checked_constraints: int = 0
