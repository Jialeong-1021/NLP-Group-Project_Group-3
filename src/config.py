"""Central configuration and experiment registry for KD04403 Belebele QA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_RAW_DIR = RESULTS_DIR / "raw"
RESULTS_SUMMARY_DIR = RESULTS_DIR / "summary"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_ERRORS_DIR = RESULTS_DIR / "error_analysis"
MODELS_DIR = PROJECT_ROOT / "models"

SEED = 42
NUM_HELD_OUT_PASSAGES = 5
DEFAULT_NUM_SHOTS = 5
SUBSET_SIZE = 450
DEFAULT_MAX_NEW_TOKENS = 5

LANGUAGES: dict[str, dict[str, str]] = {
    "zsm_Latn": {
        "name": "Standard Malay",
        "short_name": "Malay",
        "filename": "zsm_Latn.jsonl",
    },
    "eng_Latn": {
        "name": "English",
        "short_name": "English",
        "filename": "eng_Latn.jsonl",
    },
    "zho_Hans": {
        "name": "Simplified Chinese",
        "short_name": "Chinese",
        "filename": "zho_Hans.jsonl",
    },
    "tam_Taml": {
        "name": "Tamil",
        "short_name": "Tamil",
        "filename": "tam_Taml.jsonl",
    },
}

ANSWER_NUM_TO_LETTER: dict[str, str] = {
    "1": "A",
    "2": "B",
    "3": "C",
    "4": "D",
}
VALID_LETTERS = ("A", "B", "C", "D")

MODEL_A_HF = "Qwen/Qwen2.5-7B-Instruct"
MODEL_A_OLLAMA = "qwen2.5:7b"
MODEL_B_HF = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_B_OLLAMA = "qwen2.5:1.5b"


@dataclass(frozen=True)
class ExperimentConfig:
    """Definition of an evaluation configuration (C1-C5)."""

    config_id: str
    model_role: str
    hf_model_id: str
    ollama_model_name: str
    mode: str  # "zero_shot" or "few_shot"
    num_shots: int
    uses_adapter: bool
    description: str


CONFIGS: dict[str, ExperimentConfig] = {
    "C1": ExperimentConfig(
        config_id="C1",
        model_role="Model A (7B)",
        hf_model_id=MODEL_A_HF,
        ollama_model_name=MODEL_A_OLLAMA,
        mode="zero_shot",
        num_shots=0,
        uses_adapter=False,
        description="Model A (Qwen2.5-7B-Instruct) zero-shot baseline",
    ),
    "C2": ExperimentConfig(
        config_id="C2",
        model_role="Model A (7B)",
        hf_model_id=MODEL_A_HF,
        ollama_model_name=MODEL_A_OLLAMA,
        mode="few_shot",
        num_shots=DEFAULT_NUM_SHOTS,
        uses_adapter=False,
        description="Model A (Qwen2.5-7B-Instruct) few-shot prompting (5 examples)",
    ),
    "C3": ExperimentConfig(
        config_id="C3",
        model_role="Model B (1.5B)",
        hf_model_id=MODEL_B_HF,
        ollama_model_name=MODEL_B_OLLAMA,
        mode="zero_shot",
        num_shots=0,
        uses_adapter=False,
        description="Model B (Qwen2.5-1.5B-Instruct) zero-shot baseline",
    ),
    "C4": ExperimentConfig(
        config_id="C4",
        model_role="Model B (1.5B)",
        hf_model_id=MODEL_B_HF,
        ollama_model_name=MODEL_B_OLLAMA,
        mode="few_shot",
        num_shots=DEFAULT_NUM_SHOTS,
        uses_adapter=False,
        description="Model B (Qwen2.5-1.5B-Instruct) few-shot prompting (5 examples)",
    ),
    "C5": ExperimentConfig(
        config_id="C5",
        model_role="Model B + QLoRA (1.5B)",
        hf_model_id=MODEL_B_HF,
        ollama_model_name=MODEL_B_OLLAMA,
        mode="zero_shot",
        num_shots=0,
        uses_adapter=True,
        description="Model B (Qwen2.5-1.5B-Instruct) + English QLoRA adapter, zero-shot",
    ),
}
