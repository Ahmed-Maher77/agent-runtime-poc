"""Pydantic-validated structured output runner with repair loop and exponential backoff."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from agent_runtime.llm import LLMMessage, LLMProvider
from agent_runtime.structured.metrics import StructuredOutputMetrics
from agent_runtime.structured.schemas import SchemaRegistry

TModel = TypeVar("TModel", bound=BaseModel)
SleepFn = Callable[[float], Awaitable[None]]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class StructuredOutputExhaustedError(RuntimeError):
    """Raised when structured output validation fails after all repair attempts."""

    def __init__(self, message: str, *, attempts: int, last_errors: list[str]) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_errors = last_errors


@dataclass(frozen=True)
class StructuredResult(Generic[TModel]):
    """Validated structured output along with repair and migration metadata."""

    value: TModel
    attempts: int
    repaired: bool
    migrated_from: str | None
    raw_output: str


def extract_json_payload(raw_text: str) -> Any:
    """Parse raw text or fenced JSON block into a Python object."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    return json.loads(text)


class StructuredOutputRunner:
    """Validates LLM outputs against Pydantic schemas with repair re-prompting."""

    def __init__(
        self,
        llm: LLMProvider,
        *,
        metrics: StructuredOutputMetrics | None = None,
        registry: SchemaRegistry | None = None,
        max_attempts: int = 3,
        base_delay_s: float = 0.05,
        backoff_factor: float = 2.0,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.llm = llm
        self.metrics = metrics or StructuredOutputMetrics()
        self.registry = registry
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.backoff_factor = backoff_factor
        self._sleep = sleep_fn or asyncio.sleep

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        schema: type[TModel],
        *,
        schema_name: str | None = None,
        target_version: str = "2.0",
        temperature: float = 0.0,
    ) -> StructuredResult[TModel]:
        """Generate and validate structured output, repairing violations with backoff."""
        resolved_name = schema_name or schema.__name__
        conversation = list(messages)
        errors: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            self.metrics.record_attempt(resolved_name, target_version)
            response = await self.llm.generate(
                conversation,
                response_schema=schema,
                temperature=temperature,
            )
            raw_output = response.content

            try:
                parsed = extract_json_payload(raw_output)
                if not isinstance(parsed, dict):
                    raise TypeError(f"Expected JSON object, got {type(parsed).__name__}")
                if self.registry is not None and resolved_name in {
                    name for name, _ver in self.registry._schemas
                }:
                    validated_obj, migrated_from = self.registry.validate_and_migrate(
                        resolved_name,
                        parsed,
                        target_version=target_version,
                    )
                    if not isinstance(validated_obj, schema):
                        validated = schema.model_validate(validated_obj.model_dump())
                    else:
                        validated = validated_obj
                else:
                    validated = schema.model_validate(parsed)
                    migrated_from = None

                if attempt > 1:
                    self.metrics.record_repair_success(resolved_name, target_version)
                return StructuredResult(
                    value=validated,
                    attempts=attempt,
                    repaired=attempt > 1,
                    migrated_from=migrated_from,
                    raw_output=raw_output,
                )
            # KeyError: unknown schema_version from SchemaRegistry.get_schema is a validation
            # failure like any other, so it goes through the repair loop.
            except (json.JSONDecodeError, TypeError, ValidationError, ValueError, KeyError) as exc:
                error_type = type(exc).__name__
                error_detail = str(exc)
                errors.append(f"attempt {attempt} ({error_type}): {error_detail}")
                self.metrics.record_violation(resolved_name, target_version, error_type)

                if attempt >= self.max_attempts:
                    self.metrics.record_exhausted(resolved_name, target_version)
                    raise StructuredOutputExhaustedError(
                        f"Failed to produce valid {resolved_name}@{target_version} "
                        f"after {self.max_attempts} attempts: {error_detail}",
                        attempts=attempt,
                        last_errors=errors,
                    ) from exc

                repair_prompt = (
                    f"Your previous output failed validation for {resolved_name} "
                    f"({target_version}).\n"
                    f"Failed output:\n{raw_output}\n\n"
                    f"Validation error:\n{error_detail}\n\n"
                    f"Return ONLY valid JSON matching schema:\n"
                    f"{json.dumps(schema.model_json_schema(), sort_keys=True)}"
                )
                conversation.append(LLMMessage(role="assistant", content=raw_output))
                conversation.append(LLMMessage(role="user", content=repair_prompt))

                delay = self.base_delay_s * (self.backoff_factor ** (attempt - 1))
                if delay > 0:
                    await self._sleep(delay)

        raise AssertionError("Unreachable")
