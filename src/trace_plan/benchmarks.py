"""Controlled benchmark suite covering clean, noisy, ambiguous, infeasible, dynamic, and scaling cases."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from trace_plan.normalizer import capture_and_normalize
from trace_plan.extractor import deterministic_extract
from trace_plan.pipeline import PipelineStatus
from trace_plan.replan import ReplanEvent, ReplanEventType
from trace_plan.schema import DurationSpec, PlanRequest, ResourceRequirement, Task, TraceableValue


class BenchmarkCategory(str, Enum):
    """Benchmark dimensions evaluated by TRACE-Plan."""

    CLEAN = "clean"
    NOISY = "noisy"
    AMBIGUOUS = "ambiguous"
    INFEASIBLE = "infeasible"
    DYNAMIC = "dynamic"
    SCALING = "scaling"


class BenchmarkCase(BaseModel):
    """Single benchmark instance with expected behavior and optional dynamic events."""

    case_id: str
    category: BenchmarkCategory
    raw_text: str
    expected_status: PipelineStatus
    ground_truth_request: PlanRequest | None = None
    dynamic_events: list[ReplanEvent] = Field(default_factory=list)
    expected_replan_success: bool | None = None
    num_tasks: int = 0


def generate_scaling_case(
    num_tasks: int,
    *,
    infeasible: bool = False,
) -> BenchmarkCase:
    """Generate a synthetic scheduling benchmark with 10..100+ tasks."""
    lines: list[str] = [
        "Resource Printer (capacity 2, available 0-500)",
        "Resource Bench (capacity 3, available 0-500)",
    ]
    resources = ["Printer", "Bench"]
    for idx in range(1, num_tasks + 1):
        res = resources[idx % len(resources)]
        dur = 2 + (idx % 3)
        parts = [f"Task t{idx} 'Job {idx}': {dur} hours", f"uses {res}"]
        if idx > 1 and idx % 4 != 0:
            parts.append(f"after t{idx - 1}")
        if infeasible and idx == num_tasks:
            # Make final task impossible within deadline
            parts.append("deadline 2")
        lines.append(", ".join(parts))

    raw_text = "\n".join(lines)
    case_id = f"scale-{num_tasks}{'-unsat' if infeasible else ''}"
    norm = capture_and_normalize(raw_text, request_id=case_id)
    gt = deterministic_extract(norm)
    return BenchmarkCase(
        case_id=case_id,
        category=BenchmarkCategory.SCALING,
        raw_text=raw_text,
        expected_status=(
            PipelineStatus.INFEASIBLE if infeasible else PipelineStatus.VALID_SCHEDULE
        ),
        ground_truth_request=gt,
        num_tasks=num_tasks,
    )


def build_benchmark_suite(*, include_large_scaling: bool = True) -> list[BenchmarkCase]:
    """Construct the full controlled benchmark suite across all 6 categories."""
    cases: list[BenchmarkCase] = []

    # 1. Clean cases
    clean_specs = [
        (
            "clean-1",
            (
                "Resource Oven (capacity 1, available 0-20)\n"
                "Task t1 'Prep Dough': 2 hours, deadline 6\n"
                "Task t2 'Bake Loaf': 3 hours, after t1, uses Oven, deadline 12"
            ),
            2,
        ),
        (
            "clean-2",
            (
                "Resource CNC (capacity 2, available 0-30)\n"
                "Task t1 'Cut Frame': 2-4 hours, uses CNC, deadline 10\n"
                "Task t2 'Mill Bracket': 3 hours, uses CNC, deadline 10\n"
                "Task t3 'Assemble': 4 hours, after t1, t2, deadline 18"
            ),
            3,
        ),
    ]
    for cid, text, n in clean_specs:
        gt = deterministic_extract(capture_and_normalize(text, request_id=cid))
        cases.append(
            BenchmarkCase(
                case_id=cid,
                category=BenchmarkCategory.CLEAN,
                raw_text=text,
                expected_status=PipelineStatus.VALID_SCHEDULE,
                ground_truth_request=gt,
                num_tasks=n,
            )
        )

    # 2. Noisy cases (typos, unicode dashes, erratic spacing)
    noisy_specs = [
        (
            "noisy-1",
            (
                "Resourse Printer (capacity 1, availble 0–15)\n"
                "Taks t1 'CAD   Design':  2–3 houres,  deadlin 6\n"
                "Tsak t2 'Print   Part': 4 hours, aftre t1, uses Printer, deadlne 12"
            ),
            2,
        ),
        (
            "noisy-2",
            (
                "Resourse Lab (capacity 1, avalable 2–20)\n"
                "Taks t1 'Mix': duraton 3 hours, release 2, uses Lab, deadlin 8\n"
                "Taks t2 'Test': 4 hours, befor t3, after t1, uses Lab, deadlin 15\n"
                "Taks t3 'Report': 2 hours, after t2, deadlin 18"
            ),
            3,
        ),
        (
            "noisy-mixed-units",
            (
                "Resourse Oven (capacity 1, availble 0–6 hours)\n"
                "Taks t1 'Prep': 90 minutes, deadlin 2 hours\n"
                "Tsak t2 'Bake': 2 hours, aftre t1, uses Oven, deadlne 4 hours"
            ),
            2,
        ),
    ]
    for cid, text, n in noisy_specs:
        gt = deterministic_extract(capture_and_normalize(text, request_id=cid))
        cases.append(
            BenchmarkCase(
                case_id=cid,
                category=BenchmarkCategory.NOISY,
                raw_text=text,
                expected_status=PipelineStatus.VALID_SCHEDULE,
                ground_truth_request=gt,
                num_tasks=n,
            )
        )

    # 3. Ambiguous / incomplete cases (must trigger Clarification Gate)
    ambiguous_specs = [
        (
            "ambig-missing-duration",
            "Task t1 'Write Spec': TBD\nTask t2 'Review': 2 hours, after t1",
            2,
        ),
        (
            "ambig-important-task",
            (
                "Do the important task first.\n"
                "Task t1 'Audit': 3 hours, deadline 10\n"
                "Task t2 'Cleanup': 2 hours, deadline 10"
            ),
            2,
        ),
        (
            "ambig-someone",
            "Assign someone to run Task t1 'Deploy': 2 hours, deadline 6",
            1,
        ),
    ]
    for cid, text, n in ambiguous_specs:
        cases.append(
            BenchmarkCase(
                case_id=cid,
                category=BenchmarkCategory.AMBIGUOUS,
                raw_text=text,
                expected_status=PipelineStatus.NEEDS_CLARIFICATION,
                num_tasks=n,
            )
        )

    # 4. Infeasible cases (must produce UNSAT / INFEASIBLE, never silent relaxation)
    infeasible_specs = [
        (
            "unsat-cycle",
            (
                "Task t1 'Alpha': 2 hours, after t2\n"
                "Task t2 'Beta': 2 hours, after t1"
            ),
            2,
        ),
        (
            "unsat-capacity-deadline",
            (
                "Resource Oven (capacity 1)\n"
                "Task t1 'Bake A': 4 hours, uses Oven, deadline 5\n"
                "Task t2 'Bake B': 4 hours, uses Oven, deadline 5"
            ),
            2,
        ),
        (
            "unsat-window",
            (
                "Resource Cleanroom (capacity 1, available 10-14)\n"
                "Task t1 'Sterilize': 6 hours, uses Cleanroom"
            ),
            1,
        ),
    ]
    for cid, text, n in infeasible_specs:
        gt = deterministic_extract(capture_and_normalize(text, request_id=cid))
        cases.append(
            BenchmarkCase(
                case_id=cid,
                category=BenchmarkCategory.INFEASIBLE,
                raw_text=text,
                expected_status=PipelineStatus.INFEASIBLE,
                ground_truth_request=gt,
                num_tasks=n,
            )
        )

    # 5. Dynamic event cases
    dyn_base = (
        "Resource Tech (capacity 1, available 0-40)\n"
        "Task t1 'Inspect': 3 hours, uses Tech, deadline 10\n"
        "Task t2 'Calibrate': 4 hours, after t1, uses Tech, deadline 20\n"
        "Task t3 'Signoff': 2 hours, after t2, deadline 30"
    )
    dyn_gt = deterministic_extract(capture_and_normalize(dyn_base, request_id="dyn-1"))
    cases.append(
        BenchmarkCase(
            case_id="dyn-multi-event",
            category=BenchmarkCategory.DYNAMIC,
            raw_text=dyn_base,
            expected_status=PipelineStatus.VALID_SCHEDULE,
            ground_truth_request=dyn_gt,
            num_tasks=3,
            dynamic_events=[
                ReplanEvent(
                    event_type=ReplanEventType.MACHINE_BREAKDOWN,
                    event_time=3,
                    resource_id="tech",
                    unavailable_until=6,
                    description="Tech equipment unavailable from 3 to 6",
                ),
                ReplanEvent(
                    event_type=ReplanEventType.URGENT_TASK,
                    event_time=4,
                    urgent_task=Task(
                        id="t_urgent",
                        name="Emergency Patch",
                        duration=TraceableValue(value=DurationSpec(min_duration=2, max_duration=2)),
                        release_time=TraceableValue(value=4),
                        deadline=TraceableValue(value=12),
                        resource_requirements=[ResourceRequirement(resource_id="tech", units=1)],
                        priority=10,
                    ),
                    description="Urgent patch arrives at t=4",
                ),
            ],
            expected_replan_success=True,
        )
    )

    # 6. Scaling cases (10, 25, 50, 100)
    sizes = [10, 25, 50, 100] if include_large_scaling else [10, 25]
    for sz in sizes:
        cases.append(generate_scaling_case(sz, infeasible=False))

    return cases


def build_prose_benchmark_suite() -> list[BenchmarkCase]:
    """Free-form natural-language cases intended for evaluating live LLM extraction."""
    from trace_plan.schema import AvailabilityWindow, Dependency, Resource, TimeUnit

    c1_text = (
        "Hey team, we have one 3D Printer available from hour 0 to hour 14. "
        "First we need to slice the model (takes 2 hours, must finish by hour 4). "
        "After slicing finishes, we must print the casing (5 hours on the 3D Printer) "
        "and print the bracket (4 hours on the 3D Printer), both due by hour 14."
    )
    c1_gt = PlanRequest(
        request_id="prose-clean-1",
        raw_text=c1_text,
        time_unit=TimeUnit.HOURS,
        resources=[
            Resource(
                id="3d_printer",
                name="3D Printer",
                capacity=1,
                availability=[AvailabilityWindow(start=0, end=14)],
            )
        ],
        tasks=[
            Task(
                id="t1",
                name="Slice model",
                duration=TraceableValue(value=DurationSpec(min_duration=2, max_duration=2)),
                deadline=TraceableValue(value=4),
            ),
            Task(
                id="t2",
                name="Print casing",
                duration=TraceableValue(value=DurationSpec(min_duration=5, max_duration=5)),
                deadline=TraceableValue(value=14),
                resource_requirements=[ResourceRequirement(resource_id="3d_printer", units=1)],
            ),
            Task(
                id="t3",
                name="Print bracket",
                duration=TraceableValue(value=DurationSpec(min_duration=4, max_duration=4)),
                deadline=TraceableValue(value=14),
                resource_requirements=[ResourceRequirement(resource_id="3d_printer", units=1)],
            ),
        ],
        dependencies=[
            Dependency(predecessor_id="t1", successor_id="t2"),
            Dependency(predecessor_id="t1", successor_id="t3"),
        ],
    )

    c2_text = (
        "Urgent sprint note: We only have 1 Senior Reviewer. "
        "Code Audit takes 4 hours on the Senior Reviewer and must wrap up by hour 5. "
        "Security Signoff also needs 4 hours on the Senior Reviewer and must wrap up by hour 5."
    )
    c2_gt = PlanRequest(
        request_id="prose-unsat-1",
        raw_text=c2_text,
        time_unit=TimeUnit.HOURS,
        resources=[Resource(id="senior_reviewer", name="Senior Reviewer", capacity=1)],
        tasks=[
            Task(
                id="t1",
                name="Code Audit",
                duration=TraceableValue(value=DurationSpec(min_duration=4, max_duration=4)),
                deadline=TraceableValue(value=5),
                resource_requirements=[ResourceRequirement(resource_id="senior_reviewer", units=1)],
            ),
            Task(
                id="t2",
                name="Security Signoff",
                duration=TraceableValue(value=DurationSpec(min_duration=4, max_duration=4)),
                deadline=TraceableValue(value=5),
                resource_requirements=[ResourceRequirement(resource_id="senior_reviewer", units=1)],
            ),
        ],
    )

    c3_text = (
        "Please schedule the database migration and the UI polish tomorrow. "
        "Make sure we do the important task first! UI polish takes 2 hours."
    )

    return [
        BenchmarkCase(
            case_id="prose-clean-1",
            category=BenchmarkCategory.CLEAN,
            raw_text=c1_text,
            expected_status=PipelineStatus.VALID_SCHEDULE,
            ground_truth_request=c1_gt,
            num_tasks=3,
        ),
        BenchmarkCase(
            case_id="prose-unsat-1",
            category=BenchmarkCategory.INFEASIBLE,
            raw_text=c2_text,
            expected_status=PipelineStatus.INFEASIBLE,
            ground_truth_request=c2_gt,
            num_tasks=2,
        ),
        BenchmarkCase(
            case_id="prose-ambig-1",
            category=BenchmarkCategory.AMBIGUOUS,
            raw_text=c3_text,
            expected_status=PipelineStatus.NEEDS_CLARIFICATION,
            num_tasks=2,
        ),
    ]
