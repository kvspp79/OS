# TRACE-Plan

**TRACE-Plan** (*Noise-Aware LLM Planning with Z3 Verification and Adaptive Replanning*) separates natural-language interpretation from formal verification and deterministic validation.

## Architecture

- **[schema.py](src/trace_plan/schema.py)**: Canonical Pydantic v2 models (`PlanRequest`, `Task`, `Resource`, `Dependency`) with field-level `SourceSpan` traceability and `TraceableValue` uncertainty metadata.
- **[normalizer.py](src/trace_plan/normalizer.py)**: Immutable raw input capture (`RawCapture`) + conservative typo/whitespace/dash normalization and ambiguity flagging.
- **[llm.py](src/trace_plan/llm.py)** & **[extractor.py](src/trace_plan/extractor.py)**: Pluggable `LLMClient` (`OpenAICompatibleClient` for Ollama/vLLM/OpenAI, `GeminiClient`, `MockLLMClient`) plus an offline deterministic fallback extractor.
- **[clarifier.py](src/trace_plan/clarifier.py)**: Deterministic Clarification Gate that pauses on missing durations, low confidence, or vague phrasing instead of guessing.
- **[solver.py](src/trace_plan/solver.py)**: Trusted Python → Z3 encoder with `assert_and_track` constraint traceability, strict timeouts, and explicit `SAT` / `UNSAT` / `UNKNOWN` outcomes.
- **[repair.py](src/trace_plan/repair.py)**: UNSAT-core conflict diagnosis and bounded repair loop (`max_repairs=3`) with a silent-relaxation guardrail backed by `source_span` grounding.
- **[validator.py](src/trace_plan/validator.py)**: Independent pure-Python schedule verifier (zero Z3 dependencies).
- **[replan.py](src/trace_plan/replan.py)**: Immutable versioned snapshots (`v1`, `v2`, ...) handling 6 dynamic event types (`worker_unavailable`, `machine_breakdown`, `urgent_task`, `deadline_change`, `task_overrun`, `task_cancellation`).
- **[audit.py](src/trace_plan/audit.py)**, **[benchmarks.py](src/trace_plan/benchmarks.py)**, **[eval.py](src/trace_plan/eval.py)**: JSONL audit logger, 6-category benchmark suite (up to 100 tasks), and 5-baseline comparison harness.

## Quick Start

```powershell
# Run full test suite
.\.venv\Scripts\pytest.exe -v

# Run full benchmark comparison offline (deterministic mode)
.\.venv\Scripts\python.exe -m trace_plan benchmark

# Solve a request with a local Ollama model (optional)
.\.venv\Scripts\python.exe -m trace_plan solve --provider ollama --model llama3.1:8b --text "Task t1 'Prep': 2 hours, deadline 5"

# Solve a request with Gemini API (requires GEMINI_API_KEY)
.\.venv\Scripts\python.exe -m trace_plan solve --provider gemini --text "Task t1 'Prep': 2 hours, deadline 5"
```
