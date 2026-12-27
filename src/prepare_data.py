"""Prepare aligned Belebele 4-language test sets and passage-level few-shot holdouts.

Follows the KD04403 handover protocol:
1. Load zsm_Latn, eng_Latn, zho_Hans, and tam_Taml JSONL files.
2. Assign question_id = "{link}::{question_number}" and verify 900/900 alignment.
3. Apply light preprocessing only (strip whitespace, map 1-4 -> A-D; preserve casing and text).
4. Sample 5 whole passages with a fixed seed (42), remove all questions on those passages
   from all 4 languages to prevent passage leakage, and save 5 parallel few-shot examples.
5. Save full (~890) and deterministic 450-question test IDs plus dataset statistics.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ANSWER_NUM_TO_LETTER,
    DATA_PREPARED_DIR,
    LANGUAGES,
    NUM_HELD_OUT_PASSAGES,
    PROJECT_ROOT,
    SEED,
    SUBSET_SIZE,
)


def _preprocess_row(raw: dict[str, Any], expected_lang: str) -> dict[str, Any]:
    """Apply light preprocessing without altering casing or stopwords."""
    link = str(raw["link"]).strip()
    question_number = int(raw["question_number"])
    question_id = f"{link}::{question_number}"

    ans_num = str(raw["correct_answer_num"]).strip()
    if ans_num not in ANSWER_NUM_TO_LETTER:
        raise ValueError(
            f"Unexpected correct_answer_num={raw.get('correct_answer_num')!r} "
            f"for {question_id} in {expected_lang}"
        )

    return {
        "question_id": question_id,
        "link": link,
        "question_number": question_number,
        "language": expected_lang,
        "flores_passage": str(raw["flores_passage"]).strip(),
        "question": str(raw["question"]).strip(),
        "mc_answer1": str(raw["mc_answer1"]).strip(),
        "mc_answer2": str(raw["mc_answer2"]).strip(),
        "mc_answer3": str(raw["mc_answer3"]).strip(),
        "mc_answer4": str(raw["mc_answer4"]).strip(),
        "correct_answer_num": ans_num,
        "correct_letter": ANSWER_NUM_TO_LETTER[ans_num],
    }


def load_raw_language_jsonl(path: Path, lang_code: str) -> list[dict[str, Any]]:
    """Read and validate a single raw Belebele JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            row = _preprocess_row(raw, lang_code)
            qid = row["question_id"]
            if qid in seen_ids:
                raise ValueError(
                    f"Duplicate question_id {qid!r} in {path} at line {line_no}"
                )
            seen_ids.add(qid)
            rows.append(row)
    return rows


def _compute_language_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute descriptive statistics for a language split."""
    passage_chars = [len(r["flores_passage"]) for r in rows]
    passage_words = [len(r["flores_passage"].split()) for r in rows]
    question_chars = [len(r["question"]) for r in rows]
    answer_counts = Counter(r["correct_letter"] for r in rows)

    return {
        "count": len(rows),
        "distinct_passages": len({r["link"] for r in rows}),
        "answer_distribution": {
            letter: answer_counts.get(letter, 0) for letter in ("A", "B", "C", "D")
        },
        "passage_char_mean": round(statistics.mean(passage_chars), 2) if rows else 0.0,
        "passage_char_median": round(statistics.median(passage_chars), 2) if rows else 0.0,
        "passage_word_mean": round(statistics.mean(passage_words), 2) if rows else 0.0,
        "question_char_mean": round(statistics.mean(question_chars), 2) if rows else 0.0,
    }


def prepare_datasets(
    raw_dir: Path = PROJECT_ROOT,
    output_dir: Path = DATA_PREPARED_DIR,
    seed: int = SEED,
    num_held_out_passages: int = NUM_HELD_OUT_PASSAGES,
    subset_size: int = SUBSET_SIZE,
) -> dict[str, Any]:
    """Validate alignment, create passage-level holdout, and write prepared files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_by_lang: dict[str, list[dict[str, Any]]] = {}
    by_id: dict[str, dict[str, dict[str, Any]]] = {}

    for lang_code, meta in LANGUAGES.items():
        path = raw_dir / meta["filename"]
        rows = load_raw_language_jsonl(path, lang_code)
        raw_by_lang[lang_code] = rows
        by_id[lang_code] = {r["question_id"]: r for r in rows}

    # Verify exact 900/900 alignment across all 4 languages
    id_sets = {lang: set(mapping.keys()) for lang, mapping in by_id.items()}
    reference_ids = id_sets["eng_Latn"]
    for lang_code, qids in id_sets.items():
        if len(qids) != 900:
            raise ValueError(
                f"Expected 900 rows in {lang_code}, found {len(qids)}"
            )
        if qids != reference_ids:
            missing = sorted(reference_ids - qids)[:5]
            extra = sorted(qids - reference_ids)[:5]
            raise ValueError(
                f"Question ID mismatch between eng_Latn and {lang_code}: "
                f"missing={missing}, extra={extra}"
            )

    # Also verify correct_letter agrees across all 4 languages for every question_id
    for qid in reference_ids:
        letters = {lang: by_id[lang][qid]["correct_letter"] for lang in LANGUAGES}
        if len(set(letters.values())) != 1:
            raise ValueError(f"Answer mismatch across languages for {qid}: {letters}")

    # Deterministic whole-passage sampling from sorted English passage links
    sorted_links = sorted({r["link"] for r in raw_by_lang["eng_Latn"]})
    rng = random.Random(seed)
    held_out_links_list = sorted(rng.sample(sorted_links, num_held_out_passages))
    held_out_links = set(held_out_links_list)

    # Build held-out few-shot examples (1 per held-out passage: lowest question_number)
    # and remove ALL questions on held-out passages from the test set across all languages.
    few_shot_examples: dict[str, list[dict[str, Any]]] = {lang: [] for lang in LANGUAGES}
    test_by_lang: dict[str, list[dict[str, Any]]] = {}
    removed_qids: set[str] = set()

    for lang_code in LANGUAGES:
        rows = raw_by_lang[lang_code]
        test_rows = [r for r in rows if r["link"] not in held_out_links]
        removed_rows = [r for r in rows if r["link"] in held_out_links]
        if lang_code == "eng_Latn":
            removed_qids = {r["question_id"] for r in removed_rows}

        # Deterministic sort by question_id
        test_rows.sort(key=lambda r: (r["link"], r["question_number"]))
        test_by_lang[lang_code] = test_rows

        # Verify zero leakage on both link and passage text
        held_out_passages_text = {r["flores_passage"] for r in removed_rows}
        test_links = {r["link"] for r in test_rows}
        test_passages_text = {r["flores_passage"] for r in test_rows}
        if held_out_links & test_links:
            raise AssertionError(f"Link leakage detected in {lang_code}")
        if held_out_passages_text & test_passages_text:
            raise AssertionError(f"Passage text leakage detected in {lang_code}")

        # Pick lowest question_number per held-out link in deterministic order
        for link in held_out_links_list:
            candidates = sorted(
                (r for r in removed_rows if r["link"] == link),
                key=lambda r: r["question_number"],
            )
            if not candidates:
                raise AssertionError(f"Missing held-out link {link} in {lang_code}")
            few_shot_examples[lang_code].append(candidates[0])

    # Verify all languages have identical test question_ids
    full_test_ids = [r["question_id"] for r in test_by_lang["eng_Latn"]]
    for lang_code, rows in test_by_lang.items():
        lang_ids = [r["question_id"] for r in rows]
        if lang_ids != full_test_ids:
            raise AssertionError(f"Test ID order/set mismatch in {lang_code}")

    if subset_size > len(full_test_ids):
        raise ValueError(
            f"subset_size={subset_size} exceeds full test size={len(full_test_ids)}"
        )

    subset_rng = random.Random(seed)
    subset_id_set = set(subset_rng.sample(full_test_ids, subset_size))
    test_ids_450 = [qid for qid in full_test_ids if qid in subset_id_set]

    # Write prepared artifacts
    (output_dir / "held_out_passages.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "num_held_out_passages": num_held_out_passages,
                "held_out_links": held_out_links_list,
                "removed_question_ids": sorted(removed_qids),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (output_dir / "few_shot_examples.json").write_text(
        json.dumps(few_shot_examples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (output_dir / "test_ids_full.json").write_text(
        json.dumps(full_test_ids, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (output_dir / "test_ids_450.json").write_text(
        json.dumps(test_ids_450, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for lang_code, rows in test_by_lang.items():
        out_jsonl = output_dir / f"test_{lang_code}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "seed": seed,
        "raw_questions_per_language": 900,
        "raw_distinct_passages": len(sorted_links),
        "held_out_passages": num_held_out_passages,
        "removed_questions_per_language": len(removed_qids),
        "full_test_questions_per_language": len(full_test_ids),
        "subset_450_questions_per_language": len(test_ids_450),
        "languages": {
            lang_code: {
                "name": LANGUAGES[lang_code]["name"],
                "raw": _compute_language_stats(raw_by_lang[lang_code]),
                "test_full": _compute_language_stats(test_by_lang[lang_code]),
            }
            for lang_code in LANGUAGES
        },
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return stats


def load_prepared_test_data(
    lang_code: str,
    subset: str = "full",
    prepared_dir: Path = DATA_PREPARED_DIR,
) -> list[dict[str, Any]]:
    """Load prepared test questions for a language ('full' or '450')."""
    test_path = prepared_dir / f"test_{lang_code}.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Prepared test file not found: {test_path}. Run `python src/prepare_data.py` first."
        )

    rows: list[dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    if subset == "450":
        ids_path = prepared_dir / "test_ids_450.json"
        target_ids = set(json.loads(ids_path.read_text(encoding="utf-8")))
        rows = [r for r in rows if r["question_id"] in target_ids]
    elif subset != "full":
        raise ValueError(f"Unsupported subset={subset!r}; expected 'full' or '450'")

    return rows


def load_few_shot_examples(
    lang_code: str,
    prepared_dir: Path = DATA_PREPARED_DIR,
) -> list[dict[str, Any]]:
    """Load the 5 held-out few-shot examples for the given language."""
    examples_path = prepared_dir / "few_shot_examples.json"
    if not examples_path.exists():
        raise FileNotFoundError(
            f"Prepared few-shot file not found: {examples_path}. Run `python src/prepare_data.py` first."
        )
    all_examples = json.loads(examples_path.read_text(encoding="utf-8"))
    if lang_code not in all_examples:
        raise KeyError(f"Language {lang_code!r} not in {examples_path}")
    return all_examples[lang_code]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare aligned Belebele 4-language test sets and few-shot holdout."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory containing zsm_Latn.jsonl, eng_Latn.jsonl, zho_Hans.jsonl, tam_Taml.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PREPARED_DIR,
        help="Output directory for prepared splits and metadata",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--held-out-passages", type=int, default=NUM_HELD_OUT_PASSAGES)
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE)
    args = parser.parse_args()

    stats = prepare_datasets(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        num_held_out_passages=args.held_out_passages,
        subset_size=args.subset_size,
    )

    print("=== Belebele Data Preparation Complete ===")
    print(f"Raw aligned questions/lang : {stats['raw_questions_per_language']}")
    print(f"Distinct passages          : {stats['raw_distinct_passages']}")
    print(f"Held-out passages (seed={stats['seed']}): {stats['held_out_passages']}")
    print(f"Removed questions/lang     : {stats['removed_questions_per_language']}")
    print(f"Full test questions/lang   : {stats['full_test_questions_per_language']}")
    print(f"450-subset questions/lang  : {stats['subset_450_questions_per_language']}")
    print(f"Output directory           : {args.output_dir}")


if __name__ == "__main__":
    main()
