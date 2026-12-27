"""Experiment runner for Belebele C1-C5 configurations with CSV checkpointing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backends import BaseBackend, create_backend
from src.backends.ollama_backend import OllamaBackend
from src.config import (
    CONFIGS,
    DATA_PREPARED_DIR,
    DEFAULT_MAX_NEW_TOKENS,
    LANGUAGES,
    PROJECT_ROOT,
    RESULTS_RAW_DIR,
    SEED,
)
from src.prepare_data import (
    load_few_shot_examples,
    load_prepared_test_data,
    prepare_datasets,
)
from src.prompts import build_messages, parse_answer_letter

CSV_COLUMNS = [
    "question_id",
    "language",
    "config",
    "model_name",
    "backend",
    "predicted_letter",
    "correct_letter",
    "is_correct",
    "invalid_flag",
    "input_tokens",
    "output_tokens",
    "seconds_taken",
    "raw_output",
]


def _ensure_prepared_data(prepared_dir: Path) -> None:
    """Create prepared splits automatically if missing."""
    required = [
        prepared_dir / "few_shot_examples.json",
        prepared_dir / "test_ids_450.json",
        *[prepared_dir / f"test_{lang}.jsonl" for lang in LANGUAGES],
    ]
    if all(p.exists() for p in required):
        return
    if prepared_dir == DATA_PREPARED_DIR:
        print("Prepared dataset files missing; running prepare_data.py...")
        prepare_datasets(raw_dir=PROJECT_ROOT, output_dir=prepared_dir)
    else:
        raise FileNotFoundError(
            f"Prepared data missing in {prepared_dir}. Run `python src/prepare_data.py` first."
        )


def _read_completed_ids(csv_path: Path) -> set[str]:
    """Read already-completed question IDs from an existing result CSV."""
    if not csv_path.exists():
        return set()
    completed: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row.get("question_id")
            if qid:
                completed.add(qid)
    return completed


def _expand_configs(requested: list[str]) -> list[str]:
    expanded: list[str] = []
    for item in requested:
        if item == "all_prompting":
            for cid in ("C1", "C2", "C3", "C4"):
                if cid not in expanded:
                    expanded.append(cid)
        elif item in CONFIGS:
            if item not in expanded:
                expanded.append(item)
        else:
            raise ValueError(
                f"Unknown config {item!r}. Valid choices: {list(CONFIGS)} or 'all_prompting'"
            )
    return expanded


def _resolve_model_name(
    config_id: str,
    backend_name: str,
    model_override: str | None,
) -> str:
    if model_override:
        return model_override
    cfg = CONFIGS[config_id]
    if backend_name == "ollama":
        return cfg.ollama_model_name
    if backend_name == "hf":
        return cfg.hf_model_id
    raise ValueError(f"Unsupported backend={backend_name!r}")


def run_evaluation(
    configs: list[str],
    languages: list[str],
    backend_name: str = "ollama",
    subset: str = "full",
    num_shots_override: int | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    adapter_path: str | None = None,
    model_override: str | None = None,
    limit: int | None = None,
    output_dir: Path = RESULTS_RAW_DIR,
    prepared_dir: Path = DATA_PREPARED_DIR,
    ollama_url: str = "http://127.0.0.1:11434",
    batch_size: int = 1,
    resume: bool = True,
    backend_factory: Callable[[str, str | None], BaseBackend] | None = None,
) -> list[Path]:
    """Run requested config/language pairs and save per-question CSV + metadata."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    _ensure_prepared_data(prepared_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_ids = _expand_configs(configs)
    for lang in languages:
        if lang not in LANGUAGES:
            raise ValueError(f"Unknown language {lang!r}. Valid: {list(LANGUAGES)}")

    # Group work by (resolved_model, effective_adapter) so a loaded model is reused
    jobs: list[tuple[str, str, str, str | None]] = []
    for cid in config_ids:
        cfg = CONFIGS[cid]
        eff_adapter = adapter_path if cfg.uses_adapter else None
        if cfg.uses_adapter and backend_name == "hf" and not eff_adapter and backend_factory is None:
            raise ValueError(
                "Config C5 requires `--adapter-path` pointing to the trained QLoRA adapter."
            )
        model_name = _resolve_model_name(cid, backend_name, model_override)
        for lang in languages:
            jobs.append((cid, lang, model_name, eff_adapter))

    # Sort/group preserving order while keeping identical model+adapter runs adjacent
    grouped_keys: list[tuple[str, str | None]] = []
    for _, _, m_name, adp in jobs:
        key = (m_name, adp)
        if key not in grouped_keys:
            grouped_keys.append(key)

    written_paths: list[Path] = []

    for model_name, eff_adapter in grouped_keys:
        group_jobs = [j for j in jobs if (j[2], j[3]) == (model_name, eff_adapter)]
        backend: BaseBackend | None = None

        try:
            for cid, lang, _, _ in group_jobs:
                cfg = CONFIGS[cid]
                num_shots = (
                    num_shots_override
                    if (cfg.mode == "few_shot" and num_shots_override is not None)
                    else cfg.num_shots
                )
                if cfg.mode == "few_shot" and not (1 <= num_shots <= 5):
                    raise ValueError(
                        f"num_shots must be between 1 and 5 (got {num_shots})"
                    )

                csv_path = output_dir / f"{cid}_{lang}.csv"
                meta_path = output_dir / f"{cid}_{lang}_meta.json"

                test_items = load_prepared_test_data(
                    lang, subset=subset, prepared_dir=prepared_dir
                )
                if limit is not None:
                    test_items = test_items[:limit]

                few_shot = (
                    load_few_shot_examples(lang, prepared_dir=prepared_dir)
                    if num_shots > 0
                    else None
                )

                completed_ids = _read_completed_ids(csv_path) if resume else set()
                pending_items = [
                    item for item in test_items if item["question_id"] not in completed_ids
                ]

                print(
                    f"\n[{cid} | {lang} | {model_name}] "
                    f"total={len(test_items)}, completed={len(completed_ids)}, pending={len(pending_items)}"
                )

                if pending_items and backend is None:
                    if backend_factory is not None:
                        backend = backend_factory(model_name, eff_adapter)
                    else:
                        backend = create_backend(
                            backend_name=backend_name,
                            model_name=model_name,
                            adapter_path=eff_adapter,
                            ollama_url=ollama_url,
                        )
                        if isinstance(backend, OllamaBackend):
                            backend.check_connection_and_model()

                file_exists_and_resuming = resume and csv_path.exists() and len(completed_ids) > 0
                mode = "a" if file_exists_and_resuming else "w"

                run_start = time.perf_counter()
                correct_in_run = 0
                invalid_in_run = 0

                with csv_path.open(mode, encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                    if mode == "w":
                        writer.writeheader()
                        f.flush()

                    processed = 0
                    next_log_at = 25
                    for start_idx in range(0, len(pending_items), batch_size):
                        batch_items = pending_items[start_idx : start_idx + batch_size]
                        messages_batch = [
                            build_messages(
                                item, few_shot_examples=few_shot, num_shots=num_shots
                            )
                            for item in batch_items
                        ]
                        assert backend is not None
                        if len(messages_batch) == 1:
                            batch_results = [
                                backend.generate(
                                    messages_batch[0], max_new_tokens=max_new_tokens
                                )
                            ]
                        else:
                            batch_results = backend.generate_batch(
                                messages_batch, max_new_tokens=max_new_tokens
                            )

                        for item, res in zip(batch_items, batch_results):
                            pred_letter, invalid_flag = parse_answer_letter(res.raw_output)
                            correct_letter = item["correct_letter"]
                            is_correct = (not invalid_flag) and (pred_letter == correct_letter)

                            if is_correct:
                                correct_in_run += 1
                            if invalid_flag:
                                invalid_in_run += 1

                            writer.writerow(
                                {
                                    "question_id": item["question_id"],
                                    "language": lang,
                                    "config": cid,
                                    "model_name": model_name,
                                    "backend": backend_name,
                                    "predicted_letter": pred_letter,
                                    "correct_letter": correct_letter,
                                    "is_correct": int(is_correct),
                                    "invalid_flag": int(invalid_flag),
                                    "input_tokens": res.input_tokens,
                                    "output_tokens": res.output_tokens,
                                    "seconds_taken": res.seconds_taken,
                                    "raw_output": res.raw_output.replace("\r", " ").replace("\n", " "),
                                }
                            )
                        f.flush()

                        processed += len(batch_items)
                        if processed >= next_log_at or processed == len(pending_items):
                            running_acc = (correct_in_run / processed) * 100.0
                            print(
                                f"  [{cid} {lang}] {processed}/{len(pending_items)} "
                                f"| run_acc={running_acc:.1f}% | invalid={invalid_in_run}"
                            )
                            while next_log_at <= processed:
                                next_log_at += 25

                run_elapsed = round(time.perf_counter() - run_start, 2)
                hw_info = (
                    backend.get_hardware_info()
                    if backend is not None
                    else {"backend": backend_name, "model_name": model_name, "note": "all rows cached"}
                )
                meta = {
                    "config": cid,
                    "language": lang,
                    "model_name": model_name,
                    "adapter_path": eff_adapter,
                    "backend": backend_name,
                    "subset": subset,
                    "seed": SEED,
                    "num_shots": num_shots,
                    "max_new_tokens": max_new_tokens,
                    "batch_size": batch_size,
                    "total_target_questions": len(test_items),
                    "newly_evaluated_questions": len(pending_items),
                    "run_elapsed_seconds": run_elapsed,
                    "hardware": hw_info,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                written_paths.append(csv_path)
        finally:
            if backend is not None:
                backend.close()

    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Belebele QA inference across configurations C1-C5."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["C3"],
        help="Configs to run (C1 C2 C3 C4 C5 or all_prompting)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(LANGUAGES.keys()),
        help="Languages to evaluate (default: all 4)",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "hf"],
        default="ollama",
        help="Inference backend: local 'ollama' or Colab/GPU 'hf'",
    )
    parser.add_argument(
        "--subset",
        choices=["full", "450"],
        default="full",
        help="Evaluation set size (~890 'full' or deterministic '450' sample)",
    )
    parser.add_argument(
        "--num-shots",
        type=int,
        default=None,
        help="Override few-shot count (3-5) for C2/C4",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Max tokens to generate per question (default: 5)",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Path to PEFT QLoRA adapter directory (required for C5 on hf)",
    )
    parser.add_argument(
        "--model-override",
        type=str,
        default=None,
        help="Optional model name/ID override (e.g., qwen2.5:0.5b for smoke tests)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on questions per language (for smoke testing)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_RAW_DIR,
        help="Directory for raw CSV outputs",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Ollama server URL",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference (recommended: 4 for C1, 2 for C2, 8 for C5 on Colab T4)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite existing CSVs instead of resuming",
    )
    args = parser.parse_args()

    run_evaluation(
        configs=args.configs,
        languages=args.languages,
        backend_name=args.backend,
        subset=args.subset,
        num_shots_override=args.num_shots,
        max_new_tokens=args.max_new_tokens,
        adapter_path=args.adapter_path,
        model_override=args.model_override,
        limit=args.limit,
        output_dir=args.output_dir,
        ollama_url=args.ollama_url,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
