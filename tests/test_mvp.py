"""Offline tests for the v0 verbatim guarantee: no network, no paid calls."""

from pathlib import Path

import pytest

from pipeline.mvp.dialogue import extract_quoted_lines, is_verbatim, normalize_for_match, word_diff
from pipeline.mvp.plan import Character, Plan, PlanError, Shot, build_plan, finalize

SCRIPTS = Path(__file__).resolve().parent.parent / "test_scripts"


def test_extracts_lines_from_elevator_script():
    text = (SCRIPTS / "1" / "test_script.txt").read_text()
    assert extract_quoted_lines(text) == ["You're late again.", "Late is just early for tomorrow."]


def test_extracts_lines_from_odysseus_script():
    text = (SCRIPTS / "2" / "test_script_v2.txt").read_text()
    assert extract_quoted_lines(text) == [
        "A wise man wins with his mind.",
        "A remembered man wins with his courage.",
        "The dead remember nothing.",
        "Then I'll leave the remembering to the living.",
    ]


def test_curly_quotes_and_guillemets():
    assert extract_quoted_lines("She said “Run.” He said «Never.»") == ["Run.", "Never."]


def test_no_quotes_means_free_mode():
    assert extract_quoted_lines("A cat steals a croissant in Paris.") == []


@pytest.mark.parametrize(
    "source, transcript",
    [
        ("You're late again.", "you're late again"),
        ("You’re late again!", "You're late, again."),
        ("Late is just early for tomorrow.", "  Late is just early   for tomorrow "),
    ],
)
def test_verbatim_ignores_case_punctuation_whitespace(source, transcript):
    assert is_verbatim(source, transcript)


@pytest.mark.parametrize(
    "source, transcript",
    [
        ("You're late again.", "You are late again."),  # contraction expanded = paraphrase
        ("You owe me 25 dollars.", "You owe me twenty-five dollars."),  # numerals: v1 work
        ("The dead remember nothing.", "The dead remember everything."),
    ],
)
def test_verbatim_rejects_word_changes(source, transcript):
    assert not is_verbatim(source, transcript)


def test_word_diff_names_the_change():
    assert word_diff("The dead remember nothing.", "The dead remember everything.") == "-nothing +everything"


def test_normalize_keeps_inner_apostrophes():
    assert normalize_for_match("'I'll go,' she said.") == "i'll go she said"


def _plan(lines: list[str], speakers: list[str] | None = None) -> Plan:
    speakers = speakers or ["maya"] * len(lines)
    return Plan(
        setting="An office elevator.",
        characters=[Character(id="maya", appearance="30s, suit", voice="female")],
        shots=[Shot(speaker_id=s, line=l, motion_prompt="talks") for s, l in zip(speakers, lines)],
    )


def test_locked_mode_overwrites_llm_paraphrase():
    llm_plan = _plan(["You are late, again!"])
    assert finalize(llm_plan, ["You're late again."]).shots[0].line == "You're late again."


def test_locked_mode_rejects_wrong_shot_count():
    with pytest.raises(PlanError):
        finalize(_plan(["a", "b"]), ["only one"])


def test_unknown_speaker_rejected():
    with pytest.raises(PlanError):
        finalize(_plan(["hi"], speakers=["ghost"]), [])


def test_build_plan_retries_then_succeeds():
    calls = []

    def flaky_llm(messages):
        calls.append(messages)
        return _plan(["a", "b"]) if len(calls) == 1 else _plan(["x"])

    plan, mode = build_plan('Maya says "You\'re late again."', llm=flaky_llm)
    assert mode == "locked" and len(calls) == 2
    assert plan.shots[0].line == "You're late again."


def test_too_many_lines_fails_before_llm():
    idea = " ".join(f'"line {i}"' for i in range(5))
    with pytest.raises(PlanError):
        build_plan(idea, llm=lambda m: pytest.fail("LLM must not be called"))
