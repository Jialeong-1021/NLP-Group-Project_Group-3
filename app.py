"""Functional Multilingual QA Demo Application (KD04403 Deliverable 7C).

Run locally with Ollama or on Google Colab with Hugging Face (+ optional QLoRA adapter):
    python app.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backends import BaseBackend, create_backend
from src.backends.ollama_backend import OllamaBackend
from src.config import (
    DATA_PREPARED_DIR,
    LANGUAGES,
    MODEL_A_HF,
    MODEL_A_OLLAMA,
    MODEL_B_HF,
    MODEL_B_OLLAMA,
    RESULTS_FIGURES_DIR,
    RESULTS_SUMMARY_DIR,
)
from src.prepare_data import (
    load_few_shot_examples,
    load_prepared_test_data,
    prepare_datasets,
)
from src.prompts import build_messages, messages_to_plain_prompt, parse_answer_letter

_BACKEND_CACHE: dict[tuple[str, str, str, str], BaseBackend] = {}


def _ensure_prepared() -> None:
    if not (DATA_PREPARED_DIR / "few_shot_examples.json").exists():
        prepare_datasets(raw_dir=PROJECT_ROOT, output_dir=DATA_PREPARED_DIR)


def _get_backend(
    backend_name: str,
    model_name: str,
    adapter_path: str = "",
    ollama_url: str = "http://127.0.0.1:11434",
) -> BaseBackend:
    key = (backend_name.strip(), model_name.strip(), adapter_path.strip(), ollama_url.strip())
    if key not in _BACKEND_CACHE:
        backend = create_backend(
            backend_name=key[0],
            model_name=key[1],
            adapter_path=key[2] or None,
            ollama_url=key[3],
        )
        if isinstance(backend, OllamaBackend):
            backend.check_connection_and_model()
        _BACKEND_CACHE[key] = backend
    return _BACKEND_CACHE[key]


def load_random_question(lang_code: str) -> tuple[str, str, str, str, str, str, str, str]:
    """Sample one prepared Belebele test question for interactive testing."""
    _ensure_prepared()
    items = load_prepared_test_data(lang_code, subset="full")
    item = random.choice(items)
    return (
        item["question_id"],
        item["flores_passage"],
        item["question"],
        item["mc_answer1"],
        item["mc_answer2"],
        item["mc_answer3"],
        item["mc_answer4"],
        item["correct_letter"],
    )


def _run_single(
    lang_code: str,
    passage: str,
    question: str,
    opt_a: str,
    opt_b: str,
    opt_c: str,
    opt_d: str,
    ground_truth: str,
    backend_name: str,
    model_name: str,
    adapter_path: str,
    mode: str,
    num_shots: int,
    ollama_url: str,
) -> dict[str, Any]:
    _ensure_prepared()
    item = {
        "flores_passage": passage.strip(),
        "question": question.strip(),
        "mc_answer1": opt_a.strip(),
        "mc_answer2": opt_b.strip(),
        "mc_answer3": opt_c.strip(),
        "mc_answer4": opt_d.strip(),
    }
    shots = int(num_shots) if mode == "Few-shot" else 0
    few_shot = load_few_shot_examples(lang_code) if shots > 0 else None
    messages = build_messages(item, few_shot_examples=few_shot, num_shots=shots)
    prompt_preview = messages_to_plain_prompt(messages)

    backend = _get_backend(backend_name, model_name, adapter_path, ollama_url)
    res = backend.generate(messages, max_new_tokens=5)
    pred, invalid = parse_answer_letter(res.raw_output)

    gt = ground_truth.strip().upper()
    if invalid:
        status = "INVALID OUTPUT (no A-D letter parsed)"
    elif gt in ("A", "B", "C", "D"):
        status = f"{pred} ({'CORRECT' if pred == gt else f'WRONG — expected {gt}'})"
    else:
        status = f"{pred} (custom question — no ground truth)"

    return {
        "status": status,
        "raw_output": res.raw_output,
        "seconds": res.seconds_taken,
        "input_tokens": res.input_tokens,
        "prompt": prompt_preview,
    }


def run_interactive_qa(
    lang_code: str,
    passage: str,
    question: str,
    opt_a: str,
    opt_b: str,
    opt_c: str,
    opt_d: str,
    ground_truth: str,
    backend_name: str,
    model_name: str,
    adapter_path: str,
    mode: str,
    num_shots: int,
    ollama_url: str,
) -> tuple[str, str, str, str]:
    try:
        out = _run_single(
            lang_code,
            passage,
            question,
            opt_a,
            opt_b,
            opt_c,
            opt_d,
            ground_truth,
            backend_name,
            model_name,
            adapter_path,
            mode,
            num_shots,
            ollama_url,
        )
        metrics_txt = (
            f"Latency: {out['seconds']:.3f}s | Input tokens: {out['input_tokens']}"
        )
        return out["status"], out["raw_output"], metrics_txt, out["prompt"]
    except Exception as exc:
        return f"ERROR: {exc}", "", "", ""


def run_side_by_side(
    lang_code: str,
    passage: str,
    question: str,
    opt_a: str,
    opt_b: str,
    opt_c: str,
    opt_d: str,
    ground_truth: str,
    backend_a: str,
    model_a: str,
    mode_a: str,
    shots_a: int,
    backend_b: str,
    model_b: str,
    mode_b: str,
    shots_b: int,
    ollama_url: str,
) -> tuple[str, str]:
    def fmt(res: dict[str, Any], label: str) -> str:
        return (
            f"### {label}\n"
            f"- **Prediction**: {res['status']}\n"
            f"- **Raw Output**: `{res['raw_output']}`\n"
            f"- **Latency**: {res['seconds']:.3f}s\n"
            f"- **Input Tokens**: {res['input_tokens']}"
        )

    try:
        res_a = _run_single(
            lang_code,
            passage,
            question,
            opt_a,
            opt_b,
            opt_c,
            opt_d,
            ground_truth,
            backend_a,
            model_a,
            "",
            mode_a,
            shots_a,
            ollama_url,
        )
        md_a = fmt(res_a, f"Setup A ({model_a}, {mode_a})")
    except Exception as exc:
        md_a = f"### Setup A Error\n`{exc}`"

    try:
        res_b = _run_single(
            lang_code,
            passage,
            question,
            opt_a,
            opt_b,
            opt_c,
            opt_d,
            ground_truth,
            backend_b,
            model_b,
            "",
            mode_b,
            shots_b,
            ollama_url,
        )
        md_b = fmt(res_b, f"Setup B ({model_b}, {mode_b})")
    except Exception as exc:
        md_b = f"### Setup B Error\n`{exc}`"

    return md_a, md_b


def load_dashboard() -> tuple[pd.DataFrame, pd.DataFrame, str | None, str | None, str | None]:
    metrics_path = RESULTS_SUMMARY_DIR / "metrics_summary.csv"
    mcnemar_path = RESULTS_SUMMARY_DIR / "mcnemar_tests.csv"

    metrics_df = (
        pd.read_csv(metrics_path)
        if metrics_path.exists()
        else pd.DataFrame({"Notice": ["No metrics_summary.csv found yet. Run src/run_eval.py and src/evaluate.py first."]})
    )
    mcnemar_df = (
        pd.read_csv(mcnemar_path)
        if mcnemar_path.exists()
        else pd.DataFrame({"Notice": ["No mcnemar_tests.csv found yet."]})
    )

    def _fig(name: str) -> str | None:
        p = RESULTS_FIGURES_DIR / name
        return str(p) if p.exists() else None

    return (
        metrics_df,
        mcnemar_df,
        _fig("accuracy_comparison.png"),
        _fig("compute_tokens_and_latency.png"),
        _fig("accuracy_gap_vs_english.png"),
    )


def build_demo() -> gr.Blocks:
    lang_choices = [(f"{meta['short_name']} ({code})", code) for code, meta in LANGUAGES.items()]

    with gr.Blocks(title="KD04403 Multilingual Reading Comprehension QA (Belebele)") as demo:
        gr.Markdown(
            "# KD04403 Multilingual Question Answering Demo (Meta Belebele)\n"
            "Evaluate **Standard Malay**, **English**, **Simplified Chinese**, and **Tamil** "
            "reading comprehension with zero-shot, few-shot, or QLoRA-tuned Qwen2.5 models."
        )

        with gr.Tab("Interactive QA"):
            with gr.Row():
                lang_dd = gr.Dropdown(choices=lang_choices, value="zsm_Latn", label="Language")
                load_btn = gr.Button("Load Random Belebele Question", variant="secondary")
                qid_box = gr.Textbox(label="Question ID", interactive=False)
                gt_box = gr.Textbox(label="Ground Truth (A-D, optional)", value="")

            passage_box = gr.Textbox(label="Passage", lines=5)
            question_box = gr.Textbox(label="Question", lines=2)
            with gr.Row():
                opt_a_box = gr.Textbox(label="Option (A)")
                opt_b_box = gr.Textbox(label="Option (B)")
            with gr.Row():
                opt_c_box = gr.Textbox(label="Option (C)")
                opt_d_box = gr.Textbox(label="Option (D)")

            with gr.Row():
                backend_dd = gr.Dropdown(["ollama", "hf"], value="ollama", label="Backend")
                model_box = gr.Textbox(
                    value=MODEL_B_OLLAMA,
                    label=f"Model Name (e.g. {MODEL_A_OLLAMA}, {MODEL_B_OLLAMA}, {MODEL_B_HF})",
                )
                adapter_box = gr.Textbox(
                    value="",
                    label="Optional PEFT Adapter Path (HF C5 only)",
                )
                mode_rd = gr.Radio(["Zero-shot", "Few-shot"], value="Zero-shot", label="Prompt Mode")
                shots_sl = gr.Slider(3, 5, value=5, step=1, label="Few-shot Examples")
                ollama_url_box = gr.Textbox(value="http://127.0.0.1:11434", label="Ollama URL")

            run_btn = gr.Button("Run Question Answering", variant="primary")
            with gr.Row():
                pred_out = gr.Textbox(label="Parsed Prediction & Verification")
                raw_out = gr.Textbox(label="Raw Model Output")
                perf_out = gr.Textbox(label="Compute Metrics")
            prompt_out = gr.Textbox(label="Formatted Prompt Sent to Model", lines=10)

            load_btn.click(
                load_random_question,
                inputs=[lang_dd],
                outputs=[qid_box, passage_box, question_box, opt_a_box, opt_b_box, opt_c_box, opt_d_box, gt_box],
            )
            run_btn.click(
                run_interactive_qa,
                inputs=[
                    lang_dd,
                    passage_box,
                    question_box,
                    opt_a_box,
                    opt_b_box,
                    opt_c_box,
                    opt_d_box,
                    gt_box,
                    backend_dd,
                    model_box,
                    adapter_box,
                    mode_rd,
                    shots_sl,
                    ollama_url_box,
                ],
                outputs=[pred_out, raw_out, perf_out, prompt_out],
            )

        with gr.Tab("Side-by-Side Comparison"):
            with gr.Row():
                cmp_lang = gr.Dropdown(choices=lang_choices, value="zsm_Latn", label="Language")
                cmp_load = gr.Button("Load Random Belebele Question")
                cmp_qid = gr.Textbox(label="Question ID", interactive=False)
                cmp_gt = gr.Textbox(label="Ground Truth (A-D)", value="")

            cmp_passage = gr.Textbox(label="Passage", lines=4)
            cmp_question = gr.Textbox(label="Question", lines=2)
            with gr.Row():
                cmp_a = gr.Textbox(label="Option (A)")
                cmp_b = gr.Textbox(label="Option (B)")
                cmp_c = gr.Textbox(label="Option (C)")
                cmp_d = gr.Textbox(label="Option (D)")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Setup A")
                    be_a = gr.Dropdown(["ollama", "hf"], value="ollama", label="Backend A")
                    mod_a = gr.Textbox(value=MODEL_A_OLLAMA, label=f"Model A (e.g. {MODEL_A_OLLAMA} or {MODEL_A_HF})")
                    mode_a = gr.Radio(["Zero-shot", "Few-shot"], value="Zero-shot", label="Mode A")
                    shots_a = gr.Slider(3, 5, value=5, step=1, label="Shots A")
                with gr.Column():
                    gr.Markdown("#### Setup B")
                    be_b = gr.Dropdown(["ollama", "hf"], value="ollama", label="Backend B")
                    mod_b = gr.Textbox(value=MODEL_B_OLLAMA, label=f"Model B (e.g. {MODEL_B_OLLAMA} or {MODEL_B_HF})")
                    mode_b = gr.Radio(["Zero-shot", "Few-shot"], value="Few-shot", label="Mode B")
                    shots_b = gr.Slider(3, 5, value=5, step=1, label="Shots B")

            cmp_ollama_url = gr.Textbox(value="http://127.0.0.1:11434", label="Ollama URL")
            cmp_btn = gr.Button("Compare Setups", variant="primary")
            with gr.Row():
                cmp_out_a = gr.Markdown()
                cmp_out_b = gr.Markdown()

            cmp_load.click(
                load_random_question,
                inputs=[cmp_lang],
                outputs=[cmp_qid, cmp_passage, cmp_question, cmp_a, cmp_b, cmp_c, cmp_d, cmp_gt],
            )
            cmp_btn.click(
                run_side_by_side,
                inputs=[
                    cmp_lang,
                    cmp_passage,
                    cmp_question,
                    cmp_a,
                    cmp_b,
                    cmp_c,
                    cmp_d,
                    cmp_gt,
                    be_a,
                    mod_a,
                    mode_a,
                    shots_a,
                    be_b,
                    mod_b,
                    mode_b,
                    shots_b,
                    cmp_ollama_url,
                ],
                outputs=[cmp_out_a, cmp_out_b],
            )

        with gr.Tab("Evaluation Dashboard"):
            refresh_btn = gr.Button("Refresh Results & Charts", variant="secondary")
            metrics_tbl = gr.Dataframe(label="Metrics Summary (metrics_summary.csv)")
            mcnemar_tbl = gr.Dataframe(label="McNemar Paired Tests (mcnemar_tests.csv)")
            with gr.Row():
                fig_acc = gr.Image(label="Accuracy Comparison", type="filepath")
                fig_comp = gr.Image(label="Tokens & Latency", type="filepath")
            fig_gap = gr.Image(label="Cross-Lingual Gap vs English", type="filepath")

            refresh_btn.click(
                load_dashboard,
                inputs=[],
                outputs=[metrics_tbl, mcnemar_tbl, fig_acc, fig_comp, fig_gap],
            )
            demo.load(
                load_dashboard,
                inputs=[],
                outputs=[metrics_tbl, mcnemar_tbl, fig_acc, fig_comp, fig_gap],
            )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", inbrowser=True)
