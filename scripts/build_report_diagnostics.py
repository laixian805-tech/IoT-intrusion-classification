from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from iot_multiclass.reporting import ensure_output_dir  # noqa: E402

SELECTED_CLASSES = ["Brute Force", "Web-based", "Recon"]
ERROR_ROUTES = [
    ("Brute Force", "Recon"),
    ("Brute Force", "Benign"),
    ("Web-based", "Recon"),
    ("Web-based", "Benign"),
]


def _read_metrics(metrics_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(metrics_path)
    if "model" in frame.columns:
        frame = frame.rename(columns={"model": "model_variant"})
    return frame


def _read_report(report_path: Path) -> pd.DataFrame:
    return pd.read_csv(report_path, index_col=0)


def _read_confusion(confusion_path: Path) -> pd.DataFrame:
    return pd.read_csv(confusion_path, index_col=0)


def _safe_row(frame: pd.DataFrame, model_variant: str) -> pd.Series | None:
    rows = frame.loc[frame["model_variant"] == model_variant]
    if rows.empty:
        return None
    return rows.iloc[0]


def _best_row(frame: pd.DataFrame) -> pd.Series:
    sort_columns = ["macro_f1"]
    if "accuracy" in frame.columns:
        sort_columns.append("accuracy")
    return frame.sort_values(sort_columns, ascending=False).iloc[0]


def _imbalance_ratio(distribution_path: Path) -> float:
    frame = pd.read_csv(distribution_path)
    counts = frame["sample_count"].astype(float)
    return float(counts.max() / counts.min())


def _report_contexts(robust_15000_dir: Path) -> list[tuple[str, str, Path]]:
    return [
        ("15000/main", "random_forest", robust_15000_dir / "baseline_robust" / "random_forest_classification_report.csv"),
        ("15000/main", "xgboost", robust_15000_dir / "baseline_robust" / "xgboost_classification_report.csv"),
        ("15000/main", "lightgbm", robust_15000_dir / "baseline_robust" / "lightgbm_classification_report.csv"),
        (
            "15000/main",
            "pytorch_mlp_log1p",
            robust_15000_dir / "baseline_robust" / "pytorch_mlp_log1p_classification_report.csv",
        ),
        (
            "15000/improvement",
            "xgboost_optuna",
            robust_15000_dir / "improvement_optuna_xgboost" / "xgboost_optuna_classification_report.csv",
        ),
        (
            "15000/improvement",
            "lightgbm_optuna",
            robust_15000_dir / "improvement_optuna_lightgbm" / "lightgbm_optuna_classification_report.csv",
        ),
        (
            "full_volume/validation",
            "random_forest_full",
            robust_15000_dir / "validation_full_volume" / "random_forest_full_classification_report.csv",
        ),
        (
            "full_volume/validation",
            "xgboost_full",
            robust_15000_dir / "validation_full_volume" / "xgboost_full_classification_report.csv",
        ),
        (
            "full_volume/validation",
            "pytorch_mlp_full_log1p",
            robust_15000_dir / "validation_full_volume" / "pytorch_mlp_full_log1p_classification_report.csv",
        ),
    ]


def _confusion_contexts(robust_15000_dir: Path) -> list[tuple[str, str, Path]]:
    return [
        ("15000/main", "random_forest", robust_15000_dir / "baseline_robust" / "random_forest_confusion_matrix.csv"),
        ("15000/main", "xgboost", robust_15000_dir / "baseline_robust" / "xgboost_confusion_matrix.csv"),
        ("15000/main", "lightgbm", robust_15000_dir / "baseline_robust" / "lightgbm_confusion_matrix.csv"),
        (
            "15000/main",
            "pytorch_mlp_log1p",
            robust_15000_dir / "baseline_robust" / "pytorch_mlp_log1p_confusion_matrix.csv",
        ),
        (
            "15000/improvement",
            "xgboost_optuna",
            robust_15000_dir / "improvement_optuna_xgboost" / "xgboost_optuna_confusion_matrix.csv",
        ),
        (
            "15000/improvement",
            "lightgbm_optuna",
            robust_15000_dir / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv",
        ),
        (
            "full_volume/validation",
            "random_forest_full",
            robust_15000_dir / "validation_full_volume" / "random_forest_full_confusion_matrix.csv",
        ),
        (
            "full_volume/validation",
            "xgboost_full",
            robust_15000_dir / "validation_full_volume" / "xgboost_full_confusion_matrix.csv",
        ),
        (
            "full_volume/validation",
            "pytorch_mlp_full_log1p",
            robust_15000_dir / "validation_full_volume" / "pytorch_mlp_full_log1p_confusion_matrix.csv",
        ),
    ]


def build_minority_class_diagnostics(robust_15000_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for setting, model_name, report_path in _report_contexts(robust_15000_dir):
        if not report_path.exists():
            continue
        report = _read_report(report_path)
        for class_name in SELECTED_CLASSES:
            if class_name not in report.index:
                continue
            row = report.loc[class_name]
            rows.append(
                {
                    "setting": setting,
                    "model": model_name,
                    "class": class_name,
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1": float(row["f1-score"]),
                    "support": float(row["support"]),
                }
            )
    return pd.DataFrame(rows)


def build_confusion_error_analysis(robust_15000_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for setting, model_name, confusion_path in _confusion_contexts(robust_15000_dir):
        if not confusion_path.exists():
            continue
        confusion = _read_confusion(confusion_path)
        for class_name in SELECTED_CLASSES:
            if class_name not in confusion.index:
                continue
            support = int(confusion.loc[class_name].sum())
            correct_count = int(confusion.loc[class_name, class_name])
            error_row = confusion.loc[class_name].drop(labels=[class_name], errors="ignore").sort_values(ascending=False)
            for predicted_as, count in error_row.head(3).items():
                rows.append(
                    {
                        "setting": setting,
                        "model": model_name,
                        "true_class": class_name,
                        "predicted_as": str(predicted_as),
                        "count": int(count),
                        "support": support,
                        "share_of_true_class": float(count / support) if support else 0.0,
                        "correct_count": correct_count,
                    }
                )
    return pd.DataFrame(rows)


def _format_best_class_line(frame: pd.DataFrame, class_name: str, metric: str) -> str:
    class_frame = frame.loc[frame["class"] == class_name]
    best_row = class_frame.sort_values([metric, "f1"], ascending=False).iloc[0]
    return (
        f"- Best {class_name} {metric} in the 15000/class setting: "
        f"{best_row['model']} ({best_row[metric]:.6f} {metric}, {best_row['f1']:.6f} F1)."
    )


def _build_decision_markdown(
    robust_15000_dir: Path,
    followup_dir: Path | None,
    minority_frame: pd.DataFrame,
) -> str:
    summary_15000 = _read_metrics(robust_15000_dir / "report_suite_summary" / "robust_final_summary.csv")
    full_summary = summary_15000.loc[summary_15000["experiment_group"] == "full_volume_validation"].copy()
    main_summary = summary_15000.loc[summary_15000["experiment_group"] != "full_volume_validation"].copy()

    best_main = _best_row(main_summary)
    followup_lines: list[str] = []
    if followup_dir is not None:
        followup_summary_path = followup_dir / "report_suite_summary" / "improvement_summary.csv"
        if followup_summary_path.exists():
            followup_summary = _read_metrics(followup_summary_path)
            ce_row = _safe_row(followup_summary, "pytorch_mlp_ce_log1p")
            focal_row = _safe_row(followup_summary, "pytorch_mlp_focal_log1p")
            if ce_row is not None and focal_row is not None:
                followup_lines.append(
                    f"- Follow-up MLP comparison: `pytorch_mlp_ce_log1p` reached `{ce_row['macro_f1']:.6f}`, "
                    f"while `pytorch_mlp_focal_log1p` reached `{focal_row['macro_f1']:.6f}`."
                )

    lines = [
        "# Blackwell Robust Experiment Decision",
        "## Data Scope",
        "- Main experiment: sampled_iotdataset with per_class_limit=15000, preserving a tractable but still minority-sensitive comparison setup.",
        "- Full-volume validation: deduplicated sampled_iotdataset, 2,792,319 rows, limited to Random Forest / XGBoost / PyTorch MLP as confirmation rather than the main winner-selection stage.",
        "",
        "## Main Ranking by Macro-F1",
        main_summary.to_markdown(index=False),
        "",
        "## Full-Volume Validation",
        full_summary.to_markdown(index=False),
        "",
        "## Minority-Class Findings",
        _format_best_class_line(minority_frame.loc[minority_frame["setting"] == "15000/main"], "Brute Force", "recall"),
        _format_best_class_line(minority_frame.loc[minority_frame["setting"] == "15000/main"], "Web-based", "recall"),
        _format_best_class_line(minority_frame.loc[minority_frame["setting"].str.contains("15000")], "Recon", "f1"),
    ]
    if followup_lines:
        lines.extend(followup_lines)
    lines.extend(
        [
            "",
            "## Decision",
            f"- Primary recommended model: `{best_main['model_variant']}`, because it reaches the highest 15000/class Macro-F1 in the rerun outputs.",
            "- Minority-class trade-off model: `lightgbm_optuna`, because it typically raises Brute Force / Web-based recall at the cost of extra false positives from Benign / Recon / Spoofing.",
            "- PyTorch MLP remains a deep-learning baseline rather than a main-result model in the current experiment chain.",
            "- No new model families are recommended before paper synchronization; the next step is to rewrite the paper around the rerun evidence chain.",
            "",
            "## Output Artifacts",
            f"- Minority diagnostics: `{(robust_15000_dir / 'report_suite_summary' / 'minority_class_diagnostics.csv').as_posix()}`",
            f"- Confusion error analysis: `{(robust_15000_dir / 'report_suite_summary' / 'confusion_error_analysis.csv').as_posix()}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _maybe_confusion_shift_section(robust_15000_dir: Path, robust_50000_dir: Path) -> list[str]:
    comparisons = [
        (
            "xgboost_baseline",
            robust_15000_dir / "improvement_optuna_xgboost" / "xgboost_baseline_confusion_matrix.csv",
            robust_50000_dir / "improvement_optuna_xgboost" / "xgboost_baseline_confusion_matrix.csv",
        ),
        (
            "lightgbm_optuna",
            robust_15000_dir / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv",
            robust_50000_dir / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv",
        ),
    ]
    lines: list[str] = []
    for model_name, path_15000, path_50000 in comparisons:
        if not (path_15000.exists() and path_50000.exists()):
            continue
        confusion_15000 = _read_confusion(path_15000)
        confusion_50000 = _read_confusion(path_50000)
        lines.append(f"### {model_name}")
        for true_class, predicted_as in ERROR_ROUTES:
            if true_class not in confusion_15000.index or predicted_as not in confusion_15000.columns:
                continue
            count_15000 = int(confusion_15000.loc[true_class, predicted_as])
            count_50000 = int(confusion_50000.loc[true_class, predicted_as])
            lines.append(
                f"- `{true_class} -> {predicted_as}` changes from `{count_15000}` to `{count_50000}`."
            )
        lines.append("")
    return lines


def _build_scale_comparison_markdown(robust_15000_dir: Path, robust_50000_dir: Path) -> str:
    summary_15000 = _read_metrics(robust_15000_dir / "report_suite_summary" / "robust_final_summary.csv")
    summary_50000 = _read_metrics(robust_50000_dir / "report_suite_summary" / "robust_final_summary.csv")
    summary_15000_main = summary_15000.loc[summary_15000["experiment_group"] != "full_volume_validation"].copy()
    summary_50000_main = summary_50000.loc[summary_50000["experiment_group"] != "full_volume_validation"].copy()
    best_15000 = _best_row(summary_15000_main)
    best_50000 = _best_row(summary_50000_main)
    delta = float(best_50000["macro_f1"] - best_15000["macro_f1"])

    distribution_15000 = pd.read_csv(robust_15000_dir / "baseline_robust" / "class_distribution.csv")
    distribution_50000 = pd.read_csv(robust_50000_dir / "baseline_robust" / "class_distribution.csv")
    counts_table = pd.DataFrame(
        {
            "Setting": ["15000/class", "50000/class"],
            "Largest class": [
                int(distribution_15000["sample_count"].max()),
                int(distribution_50000["sample_count"].max()),
            ],
            "Smallest class": [
                int(distribution_15000["sample_count"].min()),
                int(distribution_50000["sample_count"].min()),
            ],
            "Imbalance ratio": [
                _imbalance_ratio(robust_15000_dir / "baseline_robust" / "class_distribution.csv"),
                _imbalance_ratio(robust_50000_dir / "baseline_robust" / "class_distribution.csv"),
            ],
        }
    )

    overlap_models = sorted(
        set(summary_15000_main["model_variant"]).intersection(summary_50000_main["model_variant"])
    )
    overlap_rows: list[dict[str, object]] = []
    for model_variant in overlap_models:
        row_15000 = _safe_row(summary_15000_main, model_variant)
        row_50000 = _safe_row(summary_50000_main, model_variant)
        if row_15000 is None or row_50000 is None:
            continue
        overlap_rows.append(
            {
                "model_variant": model_variant,
                "macro_f1_15000": float(row_15000["macro_f1"]),
                "macro_f1_50000": float(row_50000["macro_f1"]),
                "delta": float(row_50000["macro_f1"] - row_15000["macro_f1"]),
            }
        )
    overlap_frame = pd.DataFrame(overlap_rows).sort_values("delta")

    lines = [
        "# 15000/Class vs 50000/Class Diagnostic",
        "",
        "## Core Finding",
        f"- Best `15000/class` result: `{best_15000['model_variant']}`, `Macro-F1 = {best_15000['macro_f1']:.6f}`",
        f"- Best `50000/class` result: `{best_50000['model_variant']}`, `Macro-F1 = {best_50000['macro_f1']:.6f}`",
        f"- Absolute change: `{delta:+.6f}`",
        "",
        "The 50000/class run is not a uniformly larger version of the 15000/class setting. It restores much stronger class imbalance, so it should be interpreted as a realism-oriented scale-up stage rather than the main winner-selection stage.",
        "",
        "## Imbalance Shift",
        counts_table.to_markdown(index=False),
        "",
        "## Overlapping Model Variants",
        overlap_frame.to_markdown(index=False) if not overlap_frame.empty else "No overlapping model variants were found.",
        "",
    ]
    confusion_lines = _maybe_confusion_shift_section(robust_15000_dir, robust_50000_dir)
    if confusion_lines:
        lines.append("## Confusion Shift Examples")
        lines.extend(confusion_lines)
    return "\n".join(lines).rstrip() + "\n"


def build_report_diagnostics(
    *,
    robust_15000_dir: Path,
    robust_50000_dir: Path,
    followup_dir: Path | None = None,
) -> list[Path]:
    summary_dir_15000 = ensure_output_dir(robust_15000_dir / "report_suite_summary")
    summary_dir_50000 = ensure_output_dir(robust_50000_dir / "report_suite_summary")

    minority_frame = build_minority_class_diagnostics(robust_15000_dir)
    minority_path = summary_dir_15000 / "minority_class_diagnostics.csv"
    minority_frame.to_csv(minority_path, index=False)

    confusion_frame = build_confusion_error_analysis(robust_15000_dir)
    confusion_path = summary_dir_15000 / "confusion_error_analysis.csv"
    confusion_frame.to_csv(confusion_path, index=False)

    decision_path = summary_dir_15000 / "blackwell_robust_experiment_decision.md"
    decision_path.write_text(
        _build_decision_markdown(robust_15000_dir, followup_dir, minority_frame),
        encoding="utf-8",
    )

    scale_path = summary_dir_50000 / "scale_comparison_15000_vs_50000.md"
    scale_path.write_text(
        _build_scale_comparison_markdown(robust_15000_dir, robust_50000_dir),
        encoding="utf-8",
    )

    return [minority_path, confusion_path, decision_path, scale_path]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build report diagnostics from rerun Blackwell outputs.")
    parser.add_argument("--robust-15000-dir", type=Path, required=True)
    parser.add_argument("--robust-50000-dir", type=Path, required=True)
    parser.add_argument("--followup-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_report_diagnostics(
        robust_15000_dir=args.robust_15000_dir,
        robust_50000_dir=args.robust_50000_dir,
        followup_dir=args.followup_dir,
    )


if __name__ == "__main__":
    main()
