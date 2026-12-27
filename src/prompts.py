"""Prompt templates and single-letter answer parsing for Belebele QA.

Prompt wording is adapted from Meta's official `sample_zero_shot_instructions.md`
in `facebookresearch/belebele` and Bandarkar et al., "The Belebele Benchmark" (ACL 2024).
Instructions remain strictly in English for every target language so that only the
passage, question, and answer options vary across languages.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

SYSTEM_INSTRUCTION = (
    "Given the following passage, query, and answer choices, output the letter "
    "corresponding to the correct answer. Do not write any explanation. "
    "Only output the letter within A, B, C, or D that corresponds to the correct answer."
)

_DIRECT_START_RE = re.compile(r"^\s*\(?([A-Da-d])\)?(?:[\.\)\s,:;!?]|$)")
_EXPLICIT_LABEL_RE = re.compile(
    r"(?:answer|option|choice)\s*(?:is)?\s*[:\-]?\s*\(?([A-Da-d])\)?(?![A-Za-z])",
    flags=re.IGNORECASE,
)
_STANDALONE_UPPER_RE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")


def format_question_block(item: Mapping[str, Any]) -> str:
    """Format a single multiple-choice reading comprehension item."""
    return (
        f"### Passage:\n{item['flores_passage']}\n\n"
        f"### Query:\n{item['question']}\n\n"
        f"### Choices:\n"
        f"(A) {item['mc_answer1']}\n"
        f"(B) {item['mc_answer2']}\n"
        f"(C) {item['mc_answer3']}\n"
        f"(D) {item['mc_answer4']}\n\n"
        f"### Answer:"
    )


def build_messages(
    item: Mapping[str, Any],
    few_shot_examples: Sequence[Mapping[str, Any]] | None = None,
    num_shots: int = 0,
) -> list[dict[str, str]]:
    """Build chat messages for zero-shot (num_shots=0) or few-shot prompting."""
    if num_shots < 0:
        raise ValueError(f"num_shots must be >= 0, got {num_shots}")

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_INSTRUCTION}
    ]

    if num_shots > 0:
        if not few_shot_examples or len(few_shot_examples) < num_shots:
            available = 0 if not few_shot_examples else len(few_shot_examples)
            raise ValueError(
                f"Requested {num_shots} few-shot examples, but only {available} provided."
            )
        for ex in few_shot_examples[:num_shots]:
            messages.append({"role": "user", "content": format_question_block(ex)})
            messages.append(
                {"role": "assistant", "content": str(ex["correct_letter"]).strip().upper()}
            )

    messages.append({"role": "user", "content": format_question_block(item)})
    return messages


def messages_to_plain_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    """Render a message list into a readable plain-text prompt for display/logging."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg["role"]).upper()
        parts.append(f"[{role}]\n{msg['content']}")
    return "\n\n".join(parts)


def parse_answer_letter(raw_output: str | None) -> tuple[str, bool]:
    """Extract the first A/B/C/D choice letter from model output.

    Returns:
        (predicted_letter, invalid_flag)
        where invalid_flag is True if no valid A-D letter could be parsed.
    """
    if raw_output is None:
        return "", True
    text = str(raw_output).strip()
    if not text:
        return "", True

    m = _DIRECT_START_RE.match(text)
    if m:
        return m.group(1).upper(), False

    m = _EXPLICIT_LABEL_RE.search(text)
    if m:
        return m.group(1).upper(), False

    m = _STANDALONE_UPPER_RE.search(text)
    if m:
        return m.group(1).upper(), False

    return "", True
