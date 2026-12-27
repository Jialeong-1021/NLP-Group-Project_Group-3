"""Automated unit and integration tests for the KD04403 Belebele QA pipeline."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends.base import BaseBackend, InferenceResult
from src.backends.ollama_backend import OllamaBackend
from src.config import DATA_PREPARED_DIR, LANGUAGES
from src.evaluate import compute_all_mcnemar_tests, evaluate_all, run_mcnemar_test
from src.prepare_data import load_few_shot_examples, load_prepared_test_data, prepare_datasets
from src.prompts import SYSTEM_INSTRUCTION, build_messages, parse_answer_letter
from src.run_eval import run_evaluation


class _MockBackend(BaseBackend):
    """Deterministic mock backend for testing runner & resume behavior."""

    def __init__(self, model_name: str, responses: dict[str, str] | None = None) -> None:
        self.model_name = model_name
        self.responses = responses or {}
        self.calls: int = 0
        self.batch_calls: int = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 5,
    ) -> InferenceResult:
        self.calls += 1
        user_text = messages[-1]["content"]
        raw = self.responses.get(user_text, "A")
        return InferenceResult(
            raw_output=raw,
            input_tokens=len(user_text.split()),
            output_tokens=1,
            seconds_taken=0.01,
        )

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int = 5,
    ) -> list[InferenceResult]:
        self.batch_calls += 1
        return [self.generate(m, max_new_tokens=max_new_tokens) for m in messages_list]

    def get_hardware_info(self) -> dict[str, Any]:
        return {"backend": "mock", "model_name": self.model_name}


class TestDataPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stats = prepare_datasets(raw_dir=PROJECT_ROOT, output_dir=DATA_PREPARED_DIR)

    def test_alignment_and_zero_leakage(self) -> None:
        self.assertEqual(self.stats["raw_questions_per_language"], 900)
        self.assertEqual(self.stats["raw_distinct_passages"], 488)
        self.assertEqual(self.stats["held_out_passages"], 5)
        self.assertEqual(self.stats["subset_450_questions_per_language"], 450)

        held_meta = json.loads(
            (DATA_PREPARED_DIR / "held_out_passages.json").read_text(encoding="utf-8")
        )
        held_links = set(held_meta["held_out_links"])
        self.assertEqual(len(held_links), 5)

        full_ids_by_lang = {}
        subset_ids_by_lang = {}
        for lang in LANGUAGES:
            full_rows = load_prepared_test_data(lang, subset="full")
            sub_rows = load_prepared_test_data(lang, subset="450")
            few_shot = load_few_shot_examples(lang)

            self.assertEqual(len(few_shot), 5)
            self.assertEqual(len(sub_rows), 450)
            self.assertGreaterEqual(len(full_rows), 885)
            self.assertLessEqual(len(full_rows), 895)

            test_links = {r["link"] for r in full_rows}
            test_passages = {r["flores_passage"] for r in full_rows}
            few_links = {r["link"] for r in few_shot}
            few_passages = {r["flores_passage"] for r in few_shot}

            self.assertEqual(few_links, held_links)
            self.assertTrue(test_links.isdisjoint(held_links))
            self.assertTrue(test_passages.isdisjoint(few_passages))

            full_ids_by_lang[lang] = [r["question_id"] for r in full_rows]
            subset_ids_by_lang[lang] = [r["question_id"] for r in sub_rows]

        # Identical question IDs in identical order across all 4 languages
        ref_full = full_ids_by_lang["eng_Latn"]
        ref_sub = subset_ids_by_lang["eng_Latn"]
        for lang in LANGUAGES:
            self.assertEqual(full_ids_by_lang[lang], ref_full)
            self.assertEqual(subset_ids_by_lang[lang], ref_sub)

    def test_preprocessing_preserves_casing_and_maps_letters(self) -> None:
        eng_rows = load_prepared_test_data("eng_Latn", subset="full")
        sample = eng_rows[0]
        self.assertIn(sample["correct_letter"], ("A", "B", "C", "D"))
        # Original text preserves uppercase characters
        self.assertTrue(any(ch.isupper() for ch in sample["flores_passage"]))


class TestPromptsAndParser(unittest.TestCase):
    def test_zero_shot_and_few_shot_messages(self) -> None:
        item = load_prepared_test_data("zsm_Latn", subset="450")[0]
        few_shot = load_few_shot_examples("zsm_Latn")

        zs = build_messages(item, num_shots=0)
        self.assertEqual(len(zs), 2)
        self.assertEqual(zs[0]["role"], "system")
        self.assertEqual(zs[0]["content"], SYSTEM_INSTRUCTION)
        self.assertEqual(zs[1]["role"], "user")
        self.assertIn("### Passage:", zs[1]["content"])

        fs = build_messages(item, few_shot_examples=few_shot, num_shots=5)
        # 1 system + 5*(user + assistant) + 1 test user = 12 messages
        self.assertEqual(len(fs), 12)
        for i in range(1, 11, 2):
            self.assertEqual(fs[i]["role"], "user")
            self.assertEqual(fs[i + 1]["role"], "assistant")
            self.assertIn(fs[i + 1]["content"], ("A", "B", "C", "D"))

    def test_parse_answer_letter_cases(self) -> None:
        valid_cases = [
            ("A", "A"),
            ("b", "B"),
            ("(C)", "C"),
            ("D.", "D"),
            ("Answer: B", "B"),
            ("The correct answer is C.", "C"),
            ("Option (D)", "D"),
            ("Choice: a", "A"),
            ("I think B is right", "B"),
        ]
        for raw, expected in valid_cases:
            pred, invalid = parse_answer_letter(raw)
            self.assertEqual(pred, expected, f"Failed on {raw!r}")
            self.assertFalse(invalid, f"Unexpected invalid on {raw!r}")

        invalid_cases = ["", "   ", None, "I do not know", "Answer", "42"]
        for raw in invalid_cases:
            pred, invalid = parse_answer_letter(raw)
            self.assertEqual(pred, "", f"Expected empty prediction for {raw!r}")
            self.assertTrue(invalid, f"Expected invalid_flag=True for {raw!r}")


class TestRunnerAndEvaluate(unittest.TestCase):
    def test_run_eval_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "raw"
            created_backends: list[_MockBackend] = []

            def factory(model_name: str, adapter_path: str | None) -> BaseBackend:
                b = _MockBackend(model_name)
                created_backends.append(b)
                return b

            # First run: 3 questions
            run_evaluation(
                configs=["C3"],
                languages=["eng_Latn", "zsm_Latn"],
                backend_name="ollama",
                subset="450",
                limit=3,
                output_dir=out_dir,
                prepared_dir=DATA_PREPARED_DIR,
                resume=True,
                backend_factory=factory,
            )
            self.assertEqual(len(created_backends), 1)
            self.assertEqual(created_backends[0].calls, 6)

            # Second run with limit=5 should resume and only run 2 more per language (4 calls)
            run_evaluation(
                configs=["C3"],
                languages=["eng_Latn", "zsm_Latn"],
                backend_name="ollama",
                subset="450",
                limit=5,
                output_dir=out_dir,
                prepared_dir=DATA_PREPARED_DIR,
                resume=True,
                backend_factory=factory,
            )
            self.assertEqual(created_backends[1].calls, 4)

            with (out_dir / "C3_eng_Latn.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 5)

    def test_ollama_localhost_normalization(self) -> None:
        b = OllamaBackend("qwen2.5:1.5b", base_url="http://localhost:11434")
        self.assertEqual(b.base_url, "http://127.0.0.1:11434")
        b_default = OllamaBackend("qwen2.5:1.5b")
        self.assertEqual(b_default.base_url, "http://127.0.0.1:11434")

    def test_run_eval_batched_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "raw"
            created_backends: list[_MockBackend] = []

            def factory(model_name: str, adapter_path: str | None) -> BaseBackend:
                b = _MockBackend(model_name)
                created_backends.append(b)
                return b

            # First run: 5 questions with batch_size=3 -> batches of 3 and 2
            run_evaluation(
                configs=["C1"],
                languages=["eng_Latn"],
                backend_name="hf",
                subset="450",
                limit=5,
                batch_size=3,
                output_dir=out_dir,
                prepared_dir=DATA_PREPARED_DIR,
                resume=True,
                backend_factory=factory,
            )
            self.assertEqual(created_backends[0].batch_calls, 2)
            self.assertEqual(created_backends[0].calls, 5)

            # Second run with limit=7 -> resumes and runs remaining 2 as 1 batch
            run_evaluation(
                configs=["C1"],
                languages=["eng_Latn"],
                backend_name="hf",
                subset="450",
                limit=7,
                batch_size=3,
                output_dir=out_dir,
                prepared_dir=DATA_PREPARED_DIR,
                resume=True,
                backend_factory=factory,
            )
            self.assertEqual(created_backends[1].batch_calls, 1)
            self.assertEqual(created_backends[1].calls, 2)

            with (out_dir / "C1_eng_Latn.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertEqual(len({r["question_id"] for r in rows}), 7)

    def test_mcnemar_and_evaluate_outputs(self) -> None:
        # Exact small-sample McNemar test
        small = run_mcnemar_test([1] * 10 + [0] * 10, [1] * 10 + [1] * 9 + [0])
        self.assertLess(small["p_value"], 0.01)
        self.assertTrue(small["significant_005"])

        # Large-sample chi2 McNemar test
        large = run_mcnemar_test([1] * 30 + [0] * 30, [1] * 30 + [1] * 25 + [0] * 5)
        self.assertLess(large["p_value"], 0.01)
        self.assertTrue(large["significant_005"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir(parents=True)

            eng_items = load_prepared_test_data("eng_Latn", subset="450")[:40]
            zsm_items = load_prepared_test_data("zsm_Latn", subset="450")[:40]

            for cfg, acc_offset in [("C1", 0), ("C3", 10)]:
                for lang, items in [("eng_Latn", eng_items), ("zsm_Latn", zsm_items)]:
                    csv_path = raw_dir / f"{cfg}_{lang}.csv"
                    with csv_path.open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(
                            f,
                            fieldnames=[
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
                            ],
                        )
                        writer.writeheader()
                        for idx, item in enumerate(items):
                            wrong = idx < (10 + acc_offset)
                            pred = "X" if idx == 0 else (
                                "B" if (wrong and item["correct_letter"] == "A") else (
                                    "A" if wrong else item["correct_letter"]
                                )
                            )
                            invalid = 1 if idx == 0 else 0
                            is_corr = 0 if (wrong or invalid) else 1
                            writer.writerow(
                                {
                                    "question_id": item["question_id"],
                                    "language": lang,
                                    "config": cfg,
                                    "model_name": "mock-model",
                                    "backend": "mock",
                                    "predicted_letter": "" if invalid else pred,
                                    "correct_letter": item["correct_letter"],
                                    "is_correct": is_corr,
                                    "invalid_flag": invalid,
                                    "input_tokens": 200 if lang == "eng_Latn" else 260,
                                    "output_tokens": 1,
                                    "seconds_taken": 0.25,
                                    "raw_output": "invalid" if invalid else pred,
                                }
                            )

            result = evaluate_all(
                raw_dir=raw_dir,
                out_dir=tmp_path,
                prepared_dir=DATA_PREPARED_DIR,
            )
            self.assertTrue(result["metrics_csv"].exists())
            self.assertTrue(result["mcnemar_csv"].exists())
            self.assertTrue(result["results_md"].exists())
            self.assertEqual(len(result["figures"]), 3)
            self.assertGreaterEqual(len(result["error_files"]), 1)
            # Check error sample size <= 20
            with result["error_files"][0].open("r", encoding="utf-8-sig") as f:
                err_rows = list(csv.DictReader(f))
            self.assertLessEqual(len(err_rows), 20)
            self.assertIn("error_category", err_rows[0])


if __name__ == "__main__":
    unittest.main()
