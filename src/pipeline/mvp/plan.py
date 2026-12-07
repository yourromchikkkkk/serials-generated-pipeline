"""Planning step: one LLM call with structured output turns the idea into a setting, characters
and one shot per spoken line.

Two modes:
- locked: the idea has quoted lines. The LLM only assigns speakers and motion; whatever it writes in
  `line` is thrown away and replaced by the regex-extracted text (verbatim by construction).
- free: no quoted lines. The LLM writes 1-2 short lines once; from then on that text is the source
  of truth and is never rewritten again."""

from collections.abc import Callable
from typing import Literal

import litellm
from pydantic import BaseModel, ValidationError

from pipeline.config import get_settings
from pipeline.mvp.dialogue import extract_quoted_lines

MAX_SHOTS = 4
MAX_PLAN_ATTEMPTS = 3

_SYSTEM_PROMPT = """You plan a short vertical (9:16) video of 8-30 seconds from a user's idea.
Return JSON with:
- setting: one or two sentences describing the location, lighting and visual style. No people.
- characters: everyone who speaks. id = short lowercase name. appearance = concrete visual
  description for an image model (age, clothing, hair, expression). voice = female or male.
- shots: exactly one shot per spoken line, in order. speaker_id = the character speaking.
  line = the spoken line. motion_prompt = one sentence for an image-to-video model: the speaker
  talks to the camera with subtle natural motion. No cuts, no other people in frame."""


class Character(BaseModel):
    id: str
    appearance: str
    voice: Literal["female", "male"]


class Shot(BaseModel):
    speaker_id: str
    line: str
    motion_prompt: str


class Plan(BaseModel):
    setting: str
    characters: list[Character]
    shots: list[Shot]


class PlanError(ValueError):
    pass


def api_key_for(model: str) -> str | None:
    settings = get_settings()
    return settings.anthropic_api_key if model.startswith("anthropic/") else settings.openai_api_key


def _call_llm(messages: list[dict]) -> Plan:
    model = get_settings().mvp_llm_model
    response = litellm.completion(model=model, messages=messages, response_format=Plan, api_key=api_key_for(model))
    return Plan.model_validate_json(response.choices[0].message.content or "")


def _user_prompt(idea: str, locked: list[str]) -> str:
    if locked:
        numbered = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(locked))
        return (
            f"Idea:\n{idea}\n\nThe spoken lines are fixed. Produce exactly {len(locked)} shots, one per "
            f"line, in this order, copying each line character for character:\n{numbered}"
        )
    return (
        f"Idea:\n{idea}\n\nThe idea has no quoted dialogue. Write 1 or 2 short spoken lines "
        f"(under 15 words each) that fit the idea, one shot per line."
    )


def finalize(plan: Plan, locked: list[str]) -> Plan:
    """Validates the LLM's plan and, in locked mode, overwrites every line with the source text.
    Raises PlanError on anything that would make the downstream steps ambiguous."""
    ids = [c.id for c in plan.characters]
    if not ids or len(set(ids)) != len(ids):
        raise PlanError(f"character ids must be non-empty and unique, got {ids}")
    unknown = [s.speaker_id for s in plan.shots if s.speaker_id not in ids]
    if unknown:
        raise PlanError(f"shots reference unknown speakers {unknown}, known: {ids}")

    if locked:
        if len(plan.shots) != len(locked):
            raise PlanError(f"expected {len(locked)} shots (one per quoted line), got {len(plan.shots)}")
        shots = [shot.model_copy(update={"line": line}) for shot, line in zip(plan.shots, locked)]
        return plan.model_copy(update={"shots": shots})

    if not 1 <= len(plan.shots) <= 2 or any(not s.line.strip() for s in plan.shots):
        raise PlanError(f"expected 1-2 non-empty written lines, got {len(plan.shots)} shots")
    return plan


def build_plan(idea: str, llm: Callable[[list[dict]], Plan] = _call_llm) -> tuple[Plan, str]:
    """Returns (plan, mode). Re-prompts on schema/validation failures — cheap, no human needed."""
    locked = extract_quoted_lines(idea)
    if len(locked) > MAX_SHOTS:
        raise PlanError(f"{len(locked)} quoted lines; v0 supports at most {MAX_SHOTS} (one shot each, 30 s cap)")

    messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": _user_prompt(idea, locked)}]
    last_error: Exception | None = None
    for _ in range(MAX_PLAN_ATTEMPTS):
        try:
            return finalize(llm(messages), locked), ("locked" if locked else "free")
        except (ValidationError, PlanError) as exc:
            last_error = exc
    raise PlanError(f"planning failed after {MAX_PLAN_ATTEMPTS} attempts: {last_error}") from last_error
