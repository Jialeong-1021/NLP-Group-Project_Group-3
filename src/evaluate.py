"""Evaluate raw Belebele predictions: accuracy, 95% MoE, McNemar tests, charts, error samples."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONFIGS, DATA_PREPARED_DIR, LANGUAGES, RESULTS_DIR, RESULTS_RAW_DIR, SEED

CONFIG_ORDER = ["C1", "C2", "C3", "C4", "C5"]
LANG_ORDER = ["zsm_Latn", "eng_Latn", "zho_Hans", "tam_Taml"]


def load_raw_results(raw_dir: Path) -> pd.DataFrame:
    """Load and deduplicate all C*_*.csv raw prediction files."""
    csv_files = sorted(raw_dir.glob("C*_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No raw prediction CSVs found in {raw_dir}. Run `src/run_eval.py` first."
        )

    frames: list[pd.DataFrame] = []
    for p in csv_files:
        df = pd.read_csv(p, dtype={"question_id": str, "predicted_letter": str, "correct_letter": str})
        if not df.empty:
            frames.append(df)

    if not frames:
        raise ValueError(f"All CSV files in {raw_dir} are empty.")

    combined = pd.concat(frames, ignore_index=True)
    combined["predicted_letter"] = combined["predicted_letter"].fillna("").astype(str)
    combined["is_correct"] = combined["is_correct"].astype(int)
    combined["invalid_flag"] = combined["invalid_flag"].astype(int)
    combined["input_tokens"] = pd.to_numeric(combined["input_tokens"], errors="coerce").fillna(0.0)
    combined["output_tokens"] = pd.to_numeric(combined["output_tokens"], errors="coerce").fillna(0.0)
    combined["seconds_taken"] = pd.to_numeric(combined["seconds_taken"], errors="coerce").fillna(0.0)
    combined = combined.drop_duplicates(
        subset=["config", "language", "question_id"], keep="last"
    ).reset_index(drop=True)
    return combined


def compute_summary_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(config, language) accuracy, 95% margin of error, invalid rate, and compute."""
    rows: list[dict[str, Any]] = []
    for (config_id, lang_code), grp in df.groupby(["config", "language"], sort=False):
        n = len(grp)
        correct = int(grp["is_correct"].sum())
        p = correct / n if n > 0 else 0.0
        acc_pct = p * 100.0
        moe_95_pct = (1.96 * math.sqrt(p * (1.0 - p) / n) * 100.0) if n > 0 else 0.0
        invalid_count = int(grp["invalid_flag"].sum())
        invalid_rate_pct = (invalid_count / n * 100.0) if n > 0 else 0.0

        rows.append(
            {
                "config": config_id,
                "language": lang_code,
                "language_name": LANGUAGES.get(lang_code, {}).get("short_name", lang_code),
                "model_name": str(grp["model_name"].iloc[-1]),
                "backend": str(grp["backend"].iloc[-1]),
                "n": n,
                "correct": correct,
                "accuracy_pct": round(acc_pct, 2),
                "moe_95_pct": round(moe_95_pct, 2),
                "invalid_count": invalid_count,
                "invalid_rate_pct": round(invalid_rate_pct, 2),
                "mean_seconds": round(float(grp["seconds_taken"].mean()), 4),
                "median_seconds": round(float(grp["seconds_taken"].median()), 4),
                "total_seconds": round(float(grp["seconds_taken"].sum()), 2),
                "mean_input_tokens": round(float(grp["input_tokens"].mean()), 1),
                "mean_output_tokens": round(float(grp["output_tokens"].mean()), 2),
            }
        )

    summary = pd.DataFrame(rows)
    cfg_rank = {c: i for i, c in enumerate(CONFIG_ORDER)}
    lang_rank = {l: i for i, l in enumerate(LANG_ORDER)}
    summary["_c"] = summary["config"].map(lambda x: cfg_rank.get(x, 99))
    summary["_l"] = summary["language"].map(lambda x: lang_rank.get(x, 99))
    summary = summary.sort_values(["_c", "_l"]).drop(columns=["_c", "_l"]).reset_index(drop=True)
    return summary


def run_mcnemar_test(a_correct: list[int], b_correct: list[int]) -> dict[str, Any]:
    """Run paired McNemar's test using statsmodels when available, with exact stdlib fallback."""
    if len(a_correct) != len(b_correct):
        raise ValueError("Paired arrays must have equal length.")

    n_both_correct = sum(1 for a, b in zip(a_correct, b_correct) if a == 1 and b == 1)
    n_a_only = sum(1 for a, b in zip(a_correct, b_correct) if a == 1 and b == 0)
    n_b_only = sum(1 for a, b in zip(a_correct, b_correct) if a == 0 and b == 1)
    n_both_wrong = sum(1 for a, b in zip(a_correct, b_correct) if a == 0 and b == 0)

    table = [[n_both_correct, n_a_only], [n_b_only, n_both_wrong]]
    discordant = n_a_only + n_b_only
    use_exact = discordant < 25

    try:
        from statsmodels.stats.contingency_tables import mcnemar

        res = mcnemar(table, exact=use_exact, correction=True)
        statistic = float(res.statistic)
        p_value = float(res.pvalue)
        method = "statsmodels_exact" if use_exact else "statsmodels_chi2_cc"
    except ImportError:
        if discordant == 0:
            statistic = 0.0
            p_value = 1.0
            method = "fallback_identical"
        elif use_exact:
            k = min(n_a_only, n_b_only)
            # Two-sided exact binomial test with p = 0.5
            tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) * (0.5**discordant)
            p_value = min(1.0, 2.0 * tail)
            statistic = float(k)
            method = "fallback_exact_binomial"
        else:
            # Edwards continuity-corrected chi-square (df=1)
            chi2 = ((abs(n_a_only - n_b_only) - 1.0) ** 2) / discordant
            p_value = math.erfc(math.sqrt(chi2 / 2.0))
            statistic = float(chi2)
            method = "fallback_chi2_cc"

    return {
        "n_both_correct": n_both_correct,
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "n_both_wrong": n_both_wrong,
        "statistic": round(statistic, 6),
        "p_value": round(p_value, 6),
        "significant_005": bool(p_value < 0.05),
        "method": method,
    }


def compute_all_mcnemar_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run paired McNemar tests across configs (within language) and languages (within config)."""
    records: list[dict[str, Any]] = []

    config_pairs = [
        ("C1", "C2"),
        ("C3", "C4"),
        ("C1", "C3"),
        ("C2", "C4"),
        ("C3", "C5"),
        ("C4", "C5"),
        ("C1", "C5"),
    ]
    present_configs = set(df["config"].unique())
    present_langs = [l for l in LANG_ORDER if l in set(df["language"].unique())]

    # 1. Config vs Config within each language
    for lang in present_langs:
        lang_df = df[df["language"] == lang]
        for cfg_a, cfg_b in config_pairs:
            if cfg_a not in present_configs or cfg_b not in present_configs:
                continue
            a_df = lang_df[lang_df["config"] == cfg_a][["question_id", "is_correct"]]
            b_df = lang_df[lang_df["config"] == cfg_b][["question_id", "is_correct"]]
            merged = pd.merge(a_df, b_df, on="question_id", suffixes=("_a", "_b"))
            if merged.empty:
                continue
            a_vals = merged["is_correct_a"].tolist()
            b_vals = merged["is_correct_b"].tolist()
            res = run_mcnemar_test(a_vals, b_vals)
            acc_a = sum(a_vals) / len(a_vals) * 100.0
            acc_b = sum(b_vals) / len(b_vals) * 100.0
            records.append(
                {
                    "comparison_type": "config_within_language",
                    "scope": lang,
                    "group_a": cfg_a,
                    "group_b": cfg_b,
                    "n_paired": len(merged),
                    "acc_a_pct": round(acc_a, 2),
                    "acc_b_pct": round(acc_b, 2),
                    "diff_pct": round(acc_b - acc_a, 2),
                    **res,
                }
            )

    # 2. Language vs Language within each config
    lang_pairs = [
        (present_langs[i], present_langs[j])
        for i in range(len(present_langs))
        for j in range(i + 1, len(present_langs))
    ]
    for cfg in [c for c in CONFIG_ORDER if c in present_configs]:
        cfg_df = df[df["config"] == cfg]
        for lang_a, lang_b in lang_pairs:
            a_df = cfg_df[cfg_df["language"] == lang_a][["question_id", "is_correct"]]
            b_df = cfg_df[cfg_df["language"] == lang_b][["question_id", "is_correct"]]
            merged = pd.merge(a_df, b_df, on="question_id", suffixes=("_a", "_b"))
            if merged.empty:
                continue
            a_vals = merged["is_correct_a"].tolist()
            b_vals = merged["is_correct_b"].tolist()
            res = run_mcnemar_test(a_vals, b_vals)
            acc_a = sum(a_vals) / len(a_vals) * 100.0
            acc_b = sum(b_vals) / len(b_vals) * 100.0
            records.append(
                {
                    "comparison_type": "language_within_config",
                    "scope": cfg,
                    "group_a": lang_a,
                    "group_b": lang_b,
                    "n_paired": len(merged),
                    "acc_a_pct": round(acc_a, 2),
                    "acc_b_pct": round(acc_b, 2),
                    "diff_pct": round(acc_b - acc_a, 2),
                    **res,
                }
            )

    return pd.DataFrame(records)


def build_results_markdown(summary_df: pd.DataFrame) -> str:
    """Format a report-ready Markdown results table matching the handover template."""
    present_configs = [c for c in CONFIG_ORDER if c in set(summary_df["config"])]
    present_langs = [l for l in LANG_ORDER if l in set(summary_df["language"])]

    lookup = {
        (row["config"], row["language"]): row
        for _, row in summary_df.iterrows()
    }

    lines = [
        "# Belebele Evaluation Results",
        "",
        "## Accuracy (%) ± 95% Margin of Error (Chance = 25.0%)",
        "",
    ]
    header_langs = " | ".join(LANGUAGES[l]["short_name"] for l in present_langs)
    lines.append(f"| Config | Description | {header_langs} |")
    lines.append("|---|---|" + "|".join("---" for _ in present_langs) + "|")

    for cid in present_configs:
        desc = CONFIGS[cid].description if cid in CONFIGS else cid
        cells = []
        for lang in present_langs:
            row = lookup.get((cid, lang))
            if row is None:
                cells.append("—")
            else:
                cells.append(f"{row['accuracy_pct']:.2f}% ± {row['moe_95_pct']:.2f}%")
        lines.append(f"| {cid} | {desc} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Computational & Invalid-Output Summary",
            "",
            "| Config | Language | N | Accuracy (%) | Invalid Rate (%) | Mean Input Tokens | Mean Sec/Q |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['config']} | {r['language_name']} ({r['language']}) | {int(r['n'])} | "
            f"{r['accuracy_pct']:.2f}% | {r['invalid_rate_pct']:.2f}% | "
            f"{r['mean_input_tokens']:.1f} | {r['mean_seconds']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def export_error_samples(
    df: pd.DataFrame,
    errors_dir: Path,
    prepared_dir: Path = DATA_PREPARED_DIR,
    sample_size: int = 20,
    seed: int = SEED,
) -> list[Path]:
    """Sample up to 20 wrong answers per (config, language) joined with full question text."""
    errors_dir.mkdir(parents=True, exist_ok=True)

    question_bank: dict[tuple[str, str], dict[str, Any]] = {}
    for lang in LANG_ORDER:
        test_file = prepared_dir / f"test_{lang}.jsonl"
        if not test_file.exists():
            continue
        with test_file.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                question_bank[(lang, row["question_id"])] = row

    written: list[Path] = []
    for (cfg, lang), grp in df.groupby(["config", "language"], sort=False):
        wrong = grp[grp["is_correct"] == 0].copy()
        if wrong.empty:
            continue

        wrong = wrong.sort_values("question_id").reset_index(drop=True)
        indices = list(range(len(wrong)))
        if len(indices) > sample_size:
            rng = random.Random(seed)
            picked = sorted(rng.sample(indices, sample_size))
            sampled = wrong.iloc[picked]
        else:
            sampled = wrong

        enriched_rows: list[dict[str, Any]] = []
        for _, r in sampled.iterrows():
            q = question_bank.get((lang, r["question_id"]), {})
            enriched_rows.append(
                {
                    "config": cfg,
                    "language": lang,
                    "question_id": r["question_id"],
                    "predicted_letter": r["predicted_letter"],
                    "correct_letter": r["correct_letter"],
                    "invalid_flag": r["invalid_flag"],
                    "raw_output": r["raw_output"],
                    "flores_passage": q.get("flores_passage", ""),
                    "question": q.get("question", ""),
                    "option_A": q.get("mc_answer1", ""),
                    "option_B": q.get("mc_answer2", ""),
                    "option_C": q.get("mc_answer3", ""),
                    "option_D": q.get("mc_answer4", ""),
                    "error_category": "",
                    "analyst_notes": "",
                }
            )

        out_path = errors_dir / f"{cfg}_{lang}_errors_sample{sample_size}.csv"
        pd.DataFrame(enriched_rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        written.append(out_path)

    return written


def generate_figures(summary_df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate publication-style Matplotlib charts for the technical report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    present_configs = [c for c in CONFIG_ORDER if c in set(summary_df["config"])]
    present_langs = [l for l in LANG_ORDER if l in set(summary_df["language"])]
    if not present_configs or not present_langs:
        return saved

    lookup = {(r["config"], r["language"]): r for _, r in summary_df.iterrows()}
    lang_labels = [LANGUAGES[l]["short_name"] for l in present_langs]

    # 1. Accuracy comparison grouped bar chart with 95% MoE error bars
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    n_cfg = len(present_configs)
    width = 0.78 / max(n_cfg, 1)
    x_positions = list(range(len(present_langs)))

    for idx, cid in enumerate(present_configs):
        offsets = [x - 0.39 + (idx + 0.5) * width for x in x_positions]
        accs = []
        moes = []
        for lang in present_langs:
            row = lookup.get((cid, lang))
            accs.append(float(row["accuracy_pct"]) if row is not None else 0.0)
            moes.append(float(row["moe_95_pct"]) if row is not None else 0.0)
        bars = ax.bar(offsets, accs, width=width, yerr=moes, capsize=3, label=cid)
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{acc:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax.axhline(25.0, color="#666666", linestyle="--", linewidth=1.1, label="Random Chance (25%)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(lang_labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Belebele Multilingual Reading Comprehension Accuracy (±95% MoE)")
    ax.legend(frameon=False, ncol=min(len(present_configs) + 1, 6), loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    acc_fig = figures_dir / "accuracy_comparison.png"
    fig.savefig(acc_fig)
    plt.close(fig)
    saved.append(acc_fig)

    # 2. Compute: mean input tokens & mean seconds per question
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for idx, cid in enumerate(present_configs):
        offsets = [x - 0.39 + (idx + 0.5) * width for x in x_positions]
        toks = [
            float(lookup[(cid, l)]["mean_input_tokens"]) if (cid, l) in lookup else 0.0
            for l in present_langs
        ]
        secs = [
            float(lookup[(cid, l)]["mean_seconds"]) if (cid, l) in lookup else 0.0
            for l in present_langs
        ]
        ax1.bar(offsets, toks, width=width, label=cid)
        ax2.bar(offsets, secs, width=width, label=cid)

    ax1.set_xticks(x_positions)
    ax1.set_xticklabels(lang_labels)
    ax1.set_ylabel("Mean Input Tokens")
    ax1.set_title("Tokenization Overhead by Language")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8)

    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(lang_labels)
    ax2.set_ylabel("Mean Seconds / Question")
    ax2.set_title("Inference Latency by Language & Config")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    compute_fig = figures_dir / "compute_tokens_and_latency.png"
    fig.savefig(compute_fig)
    plt.close(fig)
    saved.append(compute_fig)

    # 3. Cross-lingual gap relative to English (if eng_Latn is present)
    if "eng_Latn" in present_langs and len(present_langs) > 1:
        non_eng = [l for l in present_langs if l != "eng_Latn"]
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
        x_gap = list(range(len(non_eng)))
        for idx, cid in enumerate(present_configs):
            if (cid, "eng_Latn") not in lookup:
                continue
            eng_acc = float(lookup[(cid, "eng_Latn")]["accuracy_pct"])
            offsets = [x - 0.39 + (idx + 0.5) * width for x in x_gap]
            gaps = [
                (float(lookup[(cid, l)]["accuracy_pct"]) - eng_acc)
                if (cid, l) in lookup
                else 0.0
                for l in non_eng
            ]
            ax.bar(offsets, gaps, width=width, label=cid)

        ax.axhline(0.0, color="#333333", linewidth=1.0)
        ax.set_xticks(x_gap)
        ax.set_xticklabels([LANGUAGES[l]["short_name"] for l in non_eng])
        ax.set_ylabel("Accuracy Delta vs English (percentage points)")
        ax.set_title("Cross-Lingual Performance Gap Relative to English")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        gap_fig = figures_dir / "accuracy_gap_vs_english.png"
        fig.savefig(gap_fig)
        plt.close(fig)
        saved.append(gap_fig)

    return saved


def evaluate_all(
    raw_dir: Path = RESULTS_RAW_DIR,
    out_dir: Path = RESULTS_DIR,
    prepared_dir: Path = DATA_PREPARED_DIR,
) -> dict[str, Any]:
    """Run full evaluation pipeline and save tables, McNemar tests, charts, and errors."""
    summary_dir = out_dir / "summary"
    figures_dir = out_dir / "figures"
    errors_dir = out_dir / "error_analysis"
    summary_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_results(raw_dir)
    summary_df = compute_summary_metrics(df)
    mcnemar_df = compute_all_mcnemar_tests(df)
    results_md = build_results_markdown(summary_df)

    metrics_csv = summary_dir / "metrics_summary.csv"
    mcnemar_csv = summary_dir / "mcnemar_tests.csv"
    results_md_path = summary_dir / "results_table.md"

    summary_df.to_csv(metrics_csv, index=False, encoding="utf-8")
    mcnemar_df.to_csv(mcnemar_csv, index=False, encoding="utf-8")
    results_md_path.write_text(results_md, encoding="utf-8")

    figure_paths = generate_figures(summary_df, figures_dir)
    error_paths = export_error_samples(df, errors_dir, prepared_dir=prepared_dir)

    return {
        "total_rows": len(df),
        "summary_df": summary_df,
        "mcnemar_df": mcnemar_df,
        "metrics_csv": metrics_csv,
        "mcnemar_csv": mcnemar_csv,
        "results_md": results_md_path,
        "figures": figure_paths,
        "error_files": error_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Belebele evaluation metrics, McNemar tests, charts, and error samples."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RESULTS_RAW_DIR,
        help="Directory containing raw C*_*.csv files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Output root directory for summary/, figures/, and error_analysis/",
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=DATA_PREPARED_DIR,
        help="Prepared test dataset directory for error-analysis text lookup",
    )
    args = parser.parse_args()

    out = evaluate_all(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        prepared_dir=args.prepared_dir,
    )
    print(f"Evaluated {out['total_rows']} prediction rows.")
    print(f"Summary CSV  : {out['metrics_csv']}")
    print(f"Results Table: {out['results_md']}")
    print(f"McNemar CSV  : {out['mcnemar_csv']}")
    print(f"Figures ({len(out['figures'])}) : {[p.name for p in out['figures']]}")
    print(f"Error files  : {len(out['error_files'])} generated")


if __name__ == "__main__":
    main()
