"""QLoRA fine-tuning pipeline (Config C5) for Qwen2.5-1.5B-Instruct on English MCQA.

Follows KD04403 handover Section "Fine-tuning pipeline (C5, optional)":
- Uses Belebele's English training set (via Meta's `assemble_training_set.py` JSONL)
  or an automatic Hugging Face fallback built from official Belebele training sources
  (RACE + SciQ).
- Enforces zero passage overlap against all 4 Belebele test files.
- Samples 2,000-5,000 examples (default 3,000) formatted identically to C3 zero-shot,
  masking prompt tokens so loss is computed strictly on the single-letter target.
- Supports `--time-only-100` to benchmark 100 steps before running full 1-epoch training.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ANSWER_NUM_TO_LETTER,
    LANGUAGES,
    MODEL_B_HF,
    MODELS_DIR,
    PROJECT_ROOT,
    SEED,
)
from src.prompts import SYSTEM_INSTRUCTION, format_question_block

TRAINING_SOURCE_LICENSES = {
    "RACE": "Research/non-commercial use (Lai et al., EMNLP 2017)",
    "SciQ": "CC BY-NC 3.0 (Welbl et al., WNUT 2017)",
    "MultiRC": "Non-commercial research license (Khashabi et al., NAACL 2018)",
    "MCTest": "MSR-LA / research license (Richardson et al., EMNLP 2013)",
    "MCScript2.0": "CC BY-NC-SA 4.0 (Ostermann et al., NAACL 2019)",
    "ReClor": "Non-commercial research license (Yu et al., ICLR 2020)",
}


def _collect_belebele_test_passages(raw_dir: Path = PROJECT_ROOT) -> set[str]:
    """Collect all passage texts from the 4 Belebele test files for leakage checks."""
    passages: set[str] = set()
    for lang_meta in LANGUAGES.values():
        path = raw_dir / lang_meta["filename"]
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                passages.add(str(row["flores_passage"]).strip())
    return passages


def load_training_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load English MCQA training rows produced by Meta's assemble_training_set.py."""
    if not path.exists():
        raise FileNotFoundError(f"Training JSONL not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            passage = str(raw.get("flores_passage") or raw.get("passage") or "").strip()
            question = str(raw["question"]).strip()
            ans1 = str(raw["mc_answer1"]).strip()
            ans2 = str(raw["mc_answer2"]).strip()
            ans3 = str(raw["mc_answer3"]).strip()
            ans4 = str(raw["mc_answer4"]).strip()

            if "correct_answer_num" in raw:
                letter = ANSWER_NUM_TO_LETTER[str(raw["correct_answer_num"]).strip()]
            elif "correct_letter" in raw:
                letter = str(raw["correct_letter"]).strip().upper()
            else:
                raise KeyError("Training row missing correct_answer_num / correct_letter")

            rows.append(
                {
                    "flores_passage": passage,
                    "question": question,
                    "mc_answer1": ans1,
                    "mc_answer2": ans2,
                    "mc_answer3": ans3,
                    "mc_answer4": ans4,
                    "correct_letter": letter,
                    "source": raw.get("source", "belebele_train_jsonl"),
                }
            )
    return rows


def load_hf_fallback_training(seed: int = SEED) -> list[dict[str, Any]]:
    """Load RACE + SciQ from Hugging Face as an English MCQA training fallback."""
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    print("Loading ehovy/race (all, train)...")
    race_ds = load_dataset("ehovy/race", "all", split="train")
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    for ex in race_ds:
        options = [str(o).strip() for o in ex["options"]]
        ans = str(ex["answer"]).strip().upper()
        if len(options) != 4 or ans not in letter_to_idx:
            continue
        items.append(
            {
                "flores_passage": str(ex["article"]).strip(),
                "question": str(ex["question"]).strip(),
                "mc_answer1": options[0],
                "mc_answer2": options[1],
                "mc_answer3": options[2],
                "mc_answer4": options[3],
                "correct_letter": ans,
                "source": "RACE",
            }
        )

    print("Loading allenai/sciq (train)...")
    sciq_ds = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    for ex in sciq_ds:
        support = str(ex.get("support") or "").strip()
        if not support:
            continue
        correct = str(ex["correct_answer"]).strip()
        choices = [
            correct,
            str(ex["distractor1"]).strip(),
            str(ex["distractor2"]).strip(),
            str(ex["distractor3"]).strip(),
        ]
        rng.shuffle(choices)
        correct_letter = letters[choices.index(correct)]
        items.append(
            {
                "flores_passage": support,
                "question": str(ex["question"]).strip(),
                "mc_answer1": choices[0],
                "mc_answer2": choices[1],
                "mc_answer3": choices[2],
                "mc_answer4": choices[3],
                "correct_letter": correct_letter,
                "source": "SciQ",
            }
        )

    return items


def assert_no_test_leakage(
    train_items: list[dict[str, Any]],
    raw_dir: Path = PROJECT_ROOT,
) -> None:
    """Ensure zero Belebele test passages appear in the training set."""
    test_passages = _collect_belebele_test_passages(raw_dir)
    leaked = [it for it in train_items if it["flores_passage"] in test_passages]
    if leaked:
        raise AssertionError(
            f"Detected {len(leaked)} training items matching Belebele test passages! "
            "Never fine-tune on Belebele test passages."
        )


def _tokenize_and_mask_example(
    item: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int,
) -> dict[str, list[int]] | None:
    """Format item like C3 zero-shot and mask prompt tokens so loss trains only on the letter."""
    prompt_messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": format_question_block(item)},
    ]
    full_messages = [
        *prompt_messages,
        {"role": "assistant", "content": item["correct_letter"]},
    ]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids):
        return None

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def train_qlora(
    model_id: str = MODEL_B_HF,
    output_dir: Path = MODELS_DIR / "qwen2.5-1.5b-qlora",
    source: str = "hf_fallback",
    train_jsonl: Path | None = None,
    num_samples: int = 3000,
    max_seq_len: int = 512,
    batch_size: int = 2,
    grad_accum_steps: int = 8,
    learning_rate: float = 2e-4,
    save_steps: int = 50,
    seed: int = SEED,
    time_only_100: bool = False,
    resume_from_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run 4-bit QLoRA fine-tuning (1 epoch) and save PEFT adapter checkpoints."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires a CUDA GPU (e.g. Google Colab T4)."
        )

    if train_jsonl is not None or source == "jsonl":
        if train_jsonl is None:
            raise ValueError("--train-jsonl is required when --source jsonl")
        raw_pool = load_training_jsonl(train_jsonl)
    elif source == "hf_fallback":
        raw_pool = load_hf_fallback_training(seed=seed)
    else:
        raise ValueError(f"Unsupported source={source!r}")

    assert_no_test_leakage(raw_pool)

    rng = random.Random(seed)
    rng.shuffle(raw_pool)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_count = 100 if time_only_100 else num_samples
    tokenized_examples: list[dict[str, list[int]]] = []
    used_sources: dict[str, int] = {}

    for item in raw_pool:
        encoded = _tokenize_and_mask_example(item, tokenizer, max_seq_len=max_seq_len)
        if encoded is None:
            continue
        tokenized_examples.append(encoded)
        src = str(item.get("source", "unknown"))
        used_sources[src] = used_sources.get(src, 0) + 1
        if len(tokenized_examples) >= target_count:
            break

    if len(tokenized_examples) < target_count:
        raise RuntimeError(
            f"Only {len(tokenized_examples)} examples fit within max_seq_len={max_seq_len} "
            f"(requested {target_count})."
        )

    class ListDataset(Dataset):
        def __init__(self, rows: list[dict[str, list[int]]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.rows[idx]

    class CausalLMDataCollator:
        def __init__(self, pad_token_id: int) -> None:
            self.pad_token_id = pad_token_id

        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids, attention_mask, labels = [], [], []
            for f in features:
                pad_len = max_len - len(f["input_ids"])
                input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
                attention_mask.append(f["attention_mask"] + [0] * pad_len)
                labels.append(f["labels"] + [-100] * pad_len)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    run_dir = output_dir / ("benchmark_100" if time_only_100 else "")
    run_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=1,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_strategy="no" if time_only_100 else "steps",
        save_steps=save_steps,
        save_total_limit=2,
        fp16=(compute_dtype == torch.float16),
        bf16=(compute_dtype == torch.bfloat16),
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(tokenized_examples),
        data_collator=CausalLMDataCollator(tokenizer.pad_token_id),
    )

    has_checkpoints = (
        (not time_only_100)
        and resume_from_checkpoint
        and any(run_dir.glob("checkpoint-*"))
    )
    if has_checkpoints:
        print(f"Resuming QLoRA training from latest checkpoint in {run_dir}...")

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=True if has_checkpoints else None)
    torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - start, 2)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    gpu_name = torch.cuda.get_device_properties(torch.cuda.current_device()).name

    if time_only_100:
        projected_min = round((elapsed / 100.0) * num_samples / 60.0, 2)
        print(
            f"\n[100-Example Benchmark] Elapsed: {elapsed:.2f}s | "
            f"Projected {num_samples} examples: ~{projected_min:.2f} min | "
            f"Peak VRAM: {peak_vram_gb} GB"
        )
        return {
            "mode": "time_only_100",
            "elapsed_seconds": elapsed,
            "projected_minutes_for_full": projected_min,
            "peak_vram_gb": peak_vram_gb,
            "gpu_name": gpu_name,
        }

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    meta = {
        "model_id": model_id,
        "output_dir": str(output_dir),
        "num_examples": len(tokenized_examples),
        "source_breakdown": used_sources,
        "source_licenses": {
            k: TRAINING_SOURCE_LICENSES.get(k, "See upstream dataset card")
            for k in used_sources
        },
        "max_seq_len": max_seq_len,
        "epochs": 1,
        "lora_r": 16,
        "lora_alpha": 32,
        "learning_rate": learning_rate,
        "train_loss": round(float(train_result.training_loss), 4),
        "training_seconds": elapsed,
        "training_minutes": round(elapsed / 60.0, 2),
        "gpu_name": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "C5_training_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        f"\n[C5 QLoRA Complete] Saved adapter to {output_dir} | "
        f"Time: {meta['training_minutes']} min | Loss: {meta['train_loss']}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-1.5B-Instruct with 4-bit QLoRA on English MCQA (C5)."
    )
    parser.add_argument("--model-id", type=str, default=MODEL_B_HF)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR / "qwen2.5-1.5b-qlora",
    )
    parser.add_argument(
        "--source",
        choices=["hf_fallback", "jsonl"],
        default="hf_fallback",
        help="Use 'jsonl' with Meta's assemble_training_set.py output, or 'hf_fallback' (RACE+SciQ)",
    )
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=3000)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--time-only-100",
        action="store_true",
        help="Benchmark 100 examples first and estimate full training time",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoint-* directories and train from scratch",
    )
    args = parser.parse_args()

    train_qlora(
        model_id=args.model_id,
        output_dir=args.output_dir,
        source=args.source,
        train_jsonl=args.train_jsonl,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        save_steps=args.save_steps,
        seed=args.seed,
        time_only_100=args.time_only_100,
        resume_from_checkpoint=not args.no_resume,
    )


if __name__ == "__main__":
    main()
