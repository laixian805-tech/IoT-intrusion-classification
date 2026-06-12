from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from iot_multiclass.reporting import (  # noqa: E402
    OKABE_ITO,
    ensure_output_dir,
    save_bar_chart,
    save_confusion_matrix_comparison,
    save_line_chart,
    save_text_image,
)

TEXT_DARK = "#23303B"
GRID_LIGHT = "#D8E0E8"


def _read_metrics(metrics_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(metrics_path)
    if "model" in frame.columns:
        frame = frame.rename(columns={"model": "model_variant"})
    return frame


def _require_row(frame: pd.DataFrame, model_variant: str) -> pd.Series:
    rows = frame.loc[frame["model_variant"] == model_variant]
    if rows.empty:
        raise ValueError(f"Model variant not found: {model_variant}")
    return rows.iloc[0]


def _best_route_row(
    frame: pd.DataFrame,
    *,
    model_variants: list[str] | None = None,
    base_models: list[str] | None = None,
) -> pd.Series:
    candidates = frame.copy()
    if model_variants is not None:
        candidates = candidates.loc[candidates["model_variant"].isin(model_variants)]
    if base_models is not None and "base_model" in candidates.columns:
        candidates = candidates.loc[candidates["base_model"].isin(base_models)]
    if candidates.empty:
        raise ValueError("No matching rows found for route selection.")
    sort_columns = ["macro_f1"]
    if "accuracy" in candidates.columns:
        sort_columns.append("accuracy")
    return candidates.sort_values(sort_columns, ascending=False).iloc[0]


def _read_confusion(confusion_path: Path) -> pd.DataFrame:
    return pd.read_csv(confusion_path, index_col=0)


def _resolve_followup_metrics_dir(followup_dir: Path) -> Path:
    if (followup_dir / "metrics_summary.csv").exists():
        return followup_dir
    suite_dir = followup_dir / "improvement_pytorch_focal"
    if (suite_dir / "metrics_summary.csv").exists():
        return suite_dir
    raise FileNotFoundError(f"Unable to locate follow-up metrics under: {followup_dir}")


def _build_class_distribution_figure(robust_15000_dir: Path, output_dir: Path) -> None:
    distribution = pd.read_csv(robust_15000_dir / "baseline_robust" / "class_distribution.csv")
    series = distribution.set_index("class_name")["sample_count"]
    save_bar_chart(
        series,
        output_dir / "figure1_class_distribution.png",
        title="15000/类主实验集类别分布",
        xlabel="类别",
        ylabel="样本数",
        highlight_labels={"Brute Force": "#D55E00", "Web-based": "#E69F00"},
        annotate=True,
        figsize=(10.4, 5.8),
    )


def _build_confusion_comparison_figure(robust_15000_dir: Path, output_dir: Path) -> None:
    xgboost_frame = _read_confusion(
        robust_15000_dir / "improvement_optuna_xgboost" / "xgboost_optuna_confusion_matrix.csv"
    )
    lightgbm_frame = _read_confusion(
        robust_15000_dir / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv"
    )
    save_confusion_matrix_comparison(
        [xgboost_frame, lightgbm_frame],
        output_dir / "figure2_confusion_comparison.png",
        titles=["Optuna-XGBoost", "Optuna-LightGBM"],
        figure_title="主实验混淆矩阵比较（按行归一化）",
        figsize=(7.8, 10.8),
        layout="vertical",
    )


def _build_scale_comparison_figure(
    robust_15000_dir: Path,
    robust_50000_dir: Path,
    followup_dir: Path,
    output_dir: Path,
) -> None:
    followup_metrics_dir = _resolve_followup_metrics_dir(followup_dir)
    summary_15000 = _read_metrics(robust_15000_dir / "report_suite_summary" / "robust_final_summary.csv")
    baseline_15000 = _read_metrics(robust_15000_dir / "baseline_robust" / "metrics_summary.csv")
    summary_50000 = _read_metrics(robust_50000_dir / "report_suite_summary" / "robust_final_summary.csv")
    summary_followup = _read_metrics(followup_metrics_dir / "metrics_summary.csv")
    summary_full = _read_metrics(robust_15000_dir / "validation_full_volume" / "metrics_summary.csv")

    xgboost_15000 = _best_route_row(
        summary_15000,
        model_variants=["xgboost_baseline", "xgboost_optuna"],
        base_models=["xgboost", "optuna_xgboost"],
    )
    xgboost_50000 = _best_route_row(
        summary_50000,
        model_variants=["xgboost_baseline", "xgboost_optuna"],
        base_models=["xgboost", "optuna_xgboost"],
    )
    lightgbm_15000 = _best_route_row(
        summary_15000,
        model_variants=["lightgbm_log1p_baseline", "lightgbm_optuna"],
        base_models=["lightgbm", "optuna_lightgbm"],
    )
    lightgbm_50000 = _best_route_row(
        summary_50000,
        model_variants=["lightgbm_log1p_baseline", "lightgbm_optuna"],
        base_models=["lightgbm", "optuna_lightgbm"],
    )
    pytorch_15000_candidates = pd.concat(
        [
            baseline_15000.loc[
                baseline_15000["model_variant"].isin(["pytorch_mlp_log1p"])
            ],
            summary_followup.loc[
                summary_followup["model_variant"].isin(
                    ["pytorch_mlp_ce_log1p", "pytorch_mlp_focal_log1p"]
                )
            ],
        ],
        ignore_index=True,
    )
    pytorch_15000 = _best_route_row(
        pytorch_15000_candidates,
        model_variants=["pytorch_mlp_log1p", "pytorch_mlp_ce_log1p", "pytorch_mlp_focal_log1p"],
        base_models=["pytorch_mlp"],
    )

    rows = [
        {"路线": "XGBoost", "设置": "15000/类", "Macro-F1": float(xgboost_15000["macro_f1"])},
        {"路线": "XGBoost", "设置": "50000/类", "Macro-F1": float(xgboost_50000["macro_f1"])},
        {"路线": "XGBoost", "设置": "全量验证", "Macro-F1": float(_require_row(summary_full, "xgboost_full")["macro_f1"])},
        {"路线": "LightGBM", "设置": "15000/类", "Macro-F1": float(lightgbm_15000["macro_f1"])},
        {"路线": "LightGBM", "设置": "50000/类", "Macro-F1": float(lightgbm_50000["macro_f1"])},
        {"路线": "PyTorch MLP", "设置": "15000/类", "Macro-F1": float(pytorch_15000["macro_f1"])},
        {"路线": "PyTorch MLP", "设置": "全量验证", "Macro-F1": float(_require_row(summary_full, "pytorch_mlp_full_log1p")["macro_f1"])},
        {"路线": "Random Forest", "设置": "15000/类", "Macro-F1": float(_require_row(baseline_15000, "random_forest")["macro_f1"])},
        {"路线": "Random Forest", "设置": "全量验证", "Macro-F1": float(_require_row(summary_full, "random_forest_full")["macro_f1"])},
    ]
    frame = pd.DataFrame(rows)
    frame["设置"] = pd.Categorical(frame["设置"], categories=["15000/类", "50000/类", "全量验证"], ordered=True)
    frame.to_csv(output_dir / "figure3_scale_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    sns.lineplot(
        data=frame,
        x="设置",
        y="Macro-F1",
        hue="路线",
        style="路线",
        markers=True,
        dashes=False,
        linewidth=2.2,
        palette=OKABE_ITO[: frame["路线"].nunique()],
        ax=ax,
    )
    ax.set_title("不同数据规模下的 Macro-F1 变化", pad=12, fontweight="semibold", color=TEXT_DARK)
    ax.set_xlabel("实验设置")
    ax.set_ylabel("Macro-F1")
    ax.grid(axis="y", color=GRID_LIGHT, linestyle="--", linewidth=0.7)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, title="")

    for _, row in frame.iterrows():
        ax.text(
            row["设置"],
            float(row["Macro-F1"]) + 0.006,
            f"{float(row['Macro-F1']):.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=TEXT_DARK,
        )

    fig.tight_layout()
    fig.savefig(output_dir / "figure3_scale_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _build_feature_importance_figure(robust_15000_dir: Path, output_dir: Path) -> None:
    importance = pd.read_csv(
        robust_15000_dir / "improvement_optuna_xgboost" / "xgboost_optuna_feature_importance.csv"
    )
    top_series = importance.head(12).set_index("feature")["importance"]
    save_bar_chart(
        top_series,
        output_dir / "figure4_xgboost_feature_importance.png",
        title="Optuna-XGBoost 特征重要性（Top 12）",
        xlabel="重要性",
        ylabel="特征",
        orientation="horizontal",
        annotate=True,
        value_format=".3f",
        figsize=(9.8, 5.8),
    )


def _build_mlp_loss_figure(followup_dir: Path, output_dir: Path) -> None:
    followup_metrics_dir = _resolve_followup_metrics_dir(followup_dir)
    ce_loss = pd.read_csv(followup_metrics_dir / "pytorch_mlp_ce_log1p_loss_curve.csv")
    ce_loss["变体"] = "交叉熵损失"
    focal_loss = pd.read_csv(followup_metrics_dir / "pytorch_mlp_focal_log1p_loss_curve.csv")
    focal_loss["变体"] = "Focal Loss"
    combined = pd.concat([ce_loss, focal_loss], ignore_index=True)
    combined.to_csv(output_dir / "figure5_mlp_loss_comparison.csv", index=False)
    save_line_chart(
        combined,
        output_dir / "figure5_mlp_loss_comparison.png",
        title="PyTorch MLP 训练损失对比",
        x="epoch",
        y="loss",
        hue="变体",
        xlabel="epoch",
        ylabel="loss",
    )


def _build_training_log_excerpt(followup_dir: Path, output_dir: Path) -> None:
    followup_metrics_dir = _resolve_followup_metrics_dir(followup_dir)
    ce_lines = (followup_metrics_dir / "pytorch_mlp_ce_log1p_training_log.txt").read_text(encoding="utf-8").splitlines()[:6]
    focal_lines = (
        followup_metrics_dir / "pytorch_mlp_focal_log1p_training_log.txt"
    ).read_text(encoding="utf-8").splitlines()[:6]
    merged_lines = ["[交叉熵损失]"]
    merged_lines.extend(ce_lines)
    merged_lines.append("")
    merged_lines.append("[Focal Loss]")
    merged_lines.extend(focal_lines)
    save_text_image(
        merged_lines,
        output_dir / "appendix_mlp_training_log.png",
        title="附录：PyTorch MLP 训练日志摘录",
        figsize=(11.2, 6.6),
        style="code_card",
    )


def build_publication_figures(
    *,
    robust_15000_dir: Path,
    robust_50000_dir: Path,
    followup_dir: Path,
    output_dir: Path,
) -> list[Path]:
    output_dir = ensure_output_dir(output_dir)
    _build_class_distribution_figure(robust_15000_dir, output_dir)
    _build_confusion_comparison_figure(robust_15000_dir, output_dir)
    _build_scale_comparison_figure(robust_15000_dir, robust_50000_dir, followup_dir, output_dir)
    _build_feature_importance_figure(robust_15000_dir, output_dir)
    _build_mlp_loss_figure(followup_dir, output_dir)
    _build_training_log_excerpt(followup_dir, output_dir)
    return sorted(output_dir.glob("*.png"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build publication figures from rerun experiment outputs.")
    parser.add_argument("--robust-15000-dir", type=Path, required=True)
    parser.add_argument("--robust-50000-dir", type=Path, required=True)
    parser.add_argument("--followup-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_publication_figures(
        robust_15000_dir=args.robust_15000_dir,
        robust_50000_dir=args.robust_50000_dir,
        followup_dir=args.followup_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
