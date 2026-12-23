"""Pluggable LLM client adapters (OpenAI/Ollama-compatible, Gemini, and Mock)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class LLMUsage(BaseModel):
    """Token and latency accounting for a single LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLMResponse(BaseModel):
    """Structured response returned by any LLMClient implementation."""

    content: str
    usage: LLMUsage
    model: str


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for pluggable LLM backends."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        ...


class OpenAICompatibleClient:
    """Client for OpenAI, Ollama (/v1), vLLM, LM Studio, or Groq endpoints."""

    def __init__(
        self,
        *,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible API error {exc.code}: {body}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        content = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage", {})
        return LLMResponse(
            content=content,
            model=data.get("model", self.model),
            usage=LLMUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                latency_ms=elapsed_ms,
            ),
        )


class GeminiClient:
    """Client for the Google Gemini REST API using GEMINI_API_KEY."""

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GeminiClient requires api_key or GEMINI_API_KEY environment variable")
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        gen_config: dict[str, object] = {"temperature": self.temperature}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API error {exc.code}: {body}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")
        content = candidates[0]["content"]["parts"][0]["text"]
        meta = data.get("usageMetadata", {})
        return LLMResponse(
            content=content,
            model=self.model,
            usage=LLMUsage(
                prompt_tokens=int(meta.get("promptTokenCount", 0)),
                completion_tokens=int(meta.get("candidatesTokenCount", 0)),
                latency_ms=elapsed_ms,
            ),
        )


class MockLLMClient:
    """Deterministic in-memory LLM client for offline tests and reproducible experiments."""

    def __init__(
        self,
        responses: list[str] | None = None,
        handler: Callable[[str, str], str] | None = None,
        model: str = "mock-llm",
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.model = model
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = True,
    ) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        if self._handler is not None:
            content = self._handler(system_prompt, user_prompt)
        elif self._responses:
            content = self._responses.pop(0)
        else:
            raise RuntimeError("MockLLMClient ran out of scripted responses")

        prompt_toks = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        comp_toks = max(1, len(content) // 4)
        return LLMResponse(
            content=content,
            model=self.model,
            usage=LLMUsage(
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                latency_ms=0.5,
            ),
        )
