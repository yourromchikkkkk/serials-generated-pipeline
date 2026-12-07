"""Pure text helpers for the verbatim requirement — no model calls, fully unit-tested.

The v0 guarantee is structural: if the input contains quoted lines, they are extracted here with a
regex and become the only text ever sent to TTS. The LLM never gets a chance to rewrite them."""

import difflib
import re

# "straight", “curly” and «guillemet» double quotes. Single quotes are deliberately not supported:
# they collide with apostrophes ("You're late again").
_QUOTE_RE = re.compile(r'"([^"]+)"|“([^”]+)”|«([^»]+)»')

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_NON_WORD = re.compile(r"[^\w\s']")


def extract_quoted_lines(text: str) -> list[str]:
    """Returns every double-quoted span in order, stripped, exactly as written otherwise."""
    lines = []
    for match in _QUOTE_RE.finditer(text):
        line = next(group for group in match.groups() if group is not None).strip()
        if line:
            lines.append(line)
    return lines


def normalize_for_match(text: str) -> str:
    """Case, punctuation and whitespace are not part of what is *spoken*, so they are ignored.
    Words, their order and numerals are kept as-is: "25" vs "twenty-five" still mismatches (v1)."""
    text = text.translate(_APOSTROPHES).lower()
    text = _NON_WORD.sub(" ", text)
    words = [word.strip("'") for word in text.split()]
    return " ".join(word for word in words if word)


def is_verbatim(source: str, transcript: str) -> bool:
    return normalize_for_match(source) == normalize_for_match(transcript)


def word_diff(source: str, transcript: str) -> str:
    """Human-readable word-level diff for logs and run.json: `-missing +extra`."""
    a, b = normalize_for_match(source).split(), normalize_for_match(transcript).split()
    parts = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if op == "equal":
            continue
        if a1 > a0:
            parts.append("-" + " ".join(a[a0:a1]))
        if b1 > b0:
            parts.append("+" + " ".join(b[b0:b1]))
    return " ".join(parts)
