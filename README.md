# KD04403 Natural Language Processing — Group Project (Question Answering)

Multilingual multiple-choice reading comprehension benchmark evaluating open instruction-tuned LLMs across Malaysia's four main languages (**Standard Malay**, **English**, **Simplified Chinese**, and **Tamil**) using the **Meta Belebele** dataset.

## Research Question & Configurations

> *Can open LLMs answer reading-comprehension questions in Malaysia's four main languages equally well, and how much do few-shot prompting and English QLoRA fine-tuning help?*

| Config | Model | Approach | Purpose |
|---|---|---|---|
| **C1** | `Qwen/Qwen2.5-7B-Instruct` (`qwen2.5:7b`) | Zero-shot | Stronger 7B baseline |
| **C2** | `Qwen/Qwen2.5-7B-Instruct` (`qwen2.5:7b`) | Few-shot (5 examples) | Few-shot gain on 7B |
| **C3** | `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2.5:1.5b`) | Zero-shot | Smaller 1.5B baseline |
| **C4** | `Qwen/Qwen2.5-1.5B-Instruct` (`qwen2.5:1.5b`) | Few-shot (5 examples) | Few-shot gain on 1.5B |
| **C5** | `Qwen/Qwen2.5-1.5B-Instruct` + QLoRA | Zero-shot after English fine-tuning | Cross-lingual transfer from English MCQA |

## Directory Structure

```text
NLP Group Project/
├── zsm_Latn.jsonl, eng_Latn.jsonl, zho_Hans.jsonl, tam_Taml.jsonl  # Belebele 4-language test data
├── requirements.txt                # Local CPU/Ollama + evaluation + Gradio dependencies
├── requirements-colab.txt          # Google Colab GPU dependencies (torch, transformers, bitsandbytes, peft)
├── app.py                          # Gradio interactive QA demo + evaluation dashboard
├── notebooks/
│   ├── C1_C4_Inference_Colab.ipynb # Colab runner for C1-C4 (4-bit NF4)
│   └── C5_QLoRA_Colab.ipynb        # Colab runner for C5 QLoRA fine-tuning + evaluation
├── src/
│   ├── config.py                   # Paths, seed (42), language & model config registry
│   ├── prepare_data.py             # 900/900 alignment check, 5-passage holdout, 450-subset sampling
│   ├── prompts.py                  # Belebele English instruction prompt + A-D parser
│   ├── run_eval.py                 # Batch inference runner with CSV resume/checkpointing
│   ├── evaluate.py                 # Accuracy, 95% MoE, McNemar tests, charts, 20-error sampling
│   ├── finetune_qlora.py           # 4-bit QLoRA trainer with passage-leakage guard
│   └── backends/
│       ├── base.py                 # InferenceResult & BaseBackend interface
│       ├── ollama_backend.py       # Local Ollama /api/chat client
│       └── hf_backend.py           # Hugging Face 4-bit + optional PEFT LoRA backend
├── data/prepared/                  # Generated deterministic splits and dataset_stats.json
├── results/                        # Generated raw CSVs, summary tables, figures, error samples
└── tests/test_pipeline.py          # Automated unit & integration tests
```

## Setup & Execution

### 1. Prepare Aligned Dataset Splits (Run Once)
```bash
python src/prepare_data.py
```
Verifies all 4 files have 900 matching `link + question_number` IDs across 488 passages, holds out 5 whole passages (`seed=42`) for few-shot examples (removing all questions on those passages across all 4 languages to prevent leakage), and outputs `data/prepared/test_{lang}.jsonl`, `few_shot_examples.json`, `test_ids_full.json`, `test_ids_450.json`, and `dataset_stats.json`.

### 2. Run Experiments on Google Colab (Recommended for 7B & QLoRA)
1. Upload/sync this project folder to Google Drive.
2. Open [notebooks/C1_C4_Inference_Colab.ipynb](notebooks/C1_C4_Inference_Colab.ipynb) with **T4 GPU** runtime to run `C1–C4` (`--subset full` or `--subset 450`).
3. Open [notebooks/C5_QLoRA_Colab.ipynb](notebooks/C5_QLoRA_Colab.ipynb) with **T4 GPU** runtime to benchmark 100 examples, train the `C5` English QLoRA adapter, and evaluate across all 4 languages.

### 3. Run Locally with Ollama (e.g., for 1.5B Model or Demo)
> **Hardware note**: On a 4 GB VRAM laptop GPU (e.g., RTX 3050 Laptop), `qwen2.5:1.5b` runs fast locally, whereas `qwen2.5:7b` partially offloads to system RAM and is slower than Colab T4.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:7b   # optional if running Model A locally

# Run C3 & C4 locally (add `--subset 450` for faster runs; rerunning safely resumes)
python src/run_eval.py --configs C3 C4 --backend ollama --subset full
```

### 4. Generate Metrics, McNemar Tests, Charts & Error Samples
```bash
python src/evaluate.py
```
Outputs:
- `results/summary/metrics_summary.csv` and `results/summary/results_table.md`
- `results/summary/mcnemar_tests.csv` (paired config & cross-lingual significance tests)
- `results/figures/accuracy_comparison.png`, `compute_tokens_and_latency.png`, `accuracy_gap_vs_english.png`
- `results/error_analysis/{config}_{language}_errors_sample20.csv` (20 sampled wrong answers/language for manual error coding)

### 5. Launch Functional QA Demo (`app.py`)
```bash
python app.py
```

### 6. Run Automated Verification Tests
```bash
python -m unittest discover -s tests -v
```

## Citations & Licenses
- **Belebele Dataset**: Bandarkar et al., *"The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants"*, ACL 2024. (`facebook/belebele`, CC BY-SA 4.0).
- **Prompt Format**: Adapted from `sample_zero_shot_instructions.md` in `facebookresearch/belebele`.
- **C5 English Training Sources** (for report Section 2/7):
  - RACE (Lai et al., EMNLP 2017 — research/non-commercial)
  - SciQ (Welbl et al., WNUT 2017 — CC BY-NC 3.0)
  - If using Meta's `assemble_training_set.py`: additionally MultiRC, MCTest, MCScript2.0, ReClor (cite each upstream license).

## AI Usage Disclosure Log (Brief Section 9 Template)
Record tools, model versions, prompts used, and human verification steps below before submitting the final report:
- *Code scaffolding & pipeline implementation*: [Tool / Model / Date / Human verification performed]
- *Experiment execution & error analysis*: [Confirmed run locally / on Colab; all reported numbers directly generated from `results/summary/`]
