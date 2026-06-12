from __future__ import annotations

from pathlib import Path
import json
from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .data import load_dataset, prepare_features
from .experiment_design import apply_feature_transform, apply_sampler
from .models import available_model_names, build_model, model_display_name
from .reporting import ensure_output_dir, save_bar_chart, save_heatmap, save_line_chart, save_text_image


def _extract_estimator(model):
    if isinstance(model, Pipeline):
        return model.named_steps["classifier"]
    return model


def _save_feature_importance(model, feature_names: list[str], output_dir: Path, model_name: str) -> None:
    estimator = _extract_estimator(model)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = abs(estimator.coef_).mean(axis=0)
    else:
        return

    importance_frame = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_frame.to_csv(output_dir / f"{model_name}_feature_importance.csv", index=False)
    top_features = importance_frame.head(15).set_index("feature")["importance"]
    save_bar_chart(
        top_features,
        output_dir / f"{model_name}_feature_importance.png",
        title=f"{model_name} 特征重要性",
        xlabel="重要性",
        ylabel="特征",
        orientation="horizontal",
        annotate=True,
        value_format=".3f",
        figsize=(9.8, 6.4),
    )


def _to_json_ready(value: Any):
    if isinstance(value, dict):
        return {str(key): _to_json_ready(inner_value) for key, inner_value in value.items()}
    if isinstance(value, list):
        return [_to_json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _save_model_metadata(model, output_dir: Path, model_name: str) -> None:
    estimator = _extract_estimator(model)
    metadata: dict[str, Any] = {}
    if hasattr(estimator, "metadata_"):
        metadata.update(_to_json_ready(getattr(estimator, "metadata_")))
    if hasattr(estimator, "best_params_") and "best_params" not in metadata:
        metadata["best_params"] = _to_json_ready(getattr(estimator, "best_params_"))
    if hasattr(estimator, "best_score_") and "best_score" not in metadata:
        metadata["best_score"] = _to_json_ready(getattr(estimator, "best_score_"))
    if not metadata:
        return
    (output_dir / f"{model_name}_model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _save_loss_curve(model, output_dir: Path, model_name: str, group_name: str) -> None:
    estimator = _extract_estimator(model)
    if not hasattr(estimator, "loss_curve_"):
        return

    loss_frame = pd.DataFrame(
        {
            "epoch": list(range(1, len(estimator.loss_curve_) + 1)),
            "loss": estimator.loss_curve_,
        }
    )
    loss_frame.to_csv(output_dir / f"{model_name}_loss_curve.csv", index=False)
    save_line_chart(
        loss_frame,
        output_dir / f"{model_name}_loss_curve.png",
        title=f"训练损失曲线（{group_name}）",
        x="epoch",
        y="loss",
        xlabel="epoch",
        ylabel="loss",
    )

    log_lines = [
        f"{group_name}：epoch {row.epoch}, loss={row.loss:.6f}, model=MLP"
        for row in loss_frame.itertuples()
    ]
    (output_dir / f"{model_name}_training_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    save_text_image(
        log_lines[:12],
        output_dir / f"{model_name}_training_log.png",
        title=f"训练日志摘录（{group_name}）",
        figsize=(10, 5),
        style="code_card",
    )


def _write_results_summary(
    *,
    output_dir: Path,
    metrics_frame: pd.DataFrame,
    class_distribution: pd.Series,
    target_column: str,
) -> None:
    best_row = metrics_frame.iloc[0]
    largest_class = class_distribution.idxmax()
    smallest_class = class_distribution.idxmin()
    imbalance_ratio = class_distribution.max() / class_distribution.min()

    lines = [
        "# 实验摘要",
        "",
        f"最佳模型：`{best_row['model']}`（`{best_row['estimator_name']}`）",
        f"- Accuracy：`{best_row['accuracy']:.4f}`",
        f"- Macro-F1：`{best_row['macro_f1']:.4f}`",
        f"- Macro-Recall：`{best_row['macro_recall']:.4f}`",
        "",
        "## 数据集概况",
        f"- 目标列：`{target_column}`",
        f"- 最大类别：`{largest_class}`（{int(class_distribution.max())} 条）",
        f"- 最小类别：`{smallest_class}`（{int(class_distribution.min())} 条）",
        f"- 类别不平衡比：`{imbalance_ratio:.2f}`",
        "",
        "## 模型结果",
    ]

    for row in metrics_frame.itertuples(index=False):
        lines.append(
            f"- `{row.model}`（`{row.estimator_name}`）：accuracy={row.accuracy:.4f}，"
            f"macro_f1={row.macro_f1:.4f}，train_seconds={row.train_seconds:.3f}，"
            f"predict_seconds={row.predict_seconds:.3f}"
        )

    (output_dir / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _write_variant_metadata(
    *,
    output_dir: Path,
    model_name: str,
    feature_names: list[str],
    transform_metadata: dict[str, Any],
    sampler_metadata: dict[str, Any],
) -> None:
    pd.DataFrame({"feature_name": feature_names}).to_csv(
        output_dir / f"{model_name}_selected_feature_names.csv",
        index=False,
    )
    (output_dir / f"{model_name}_transform_metadata.json").write_text(
        json.dumps(transform_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / f"{model_name}_resampling_summary.json").write_text(
        json.dumps(sampler_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_experiment(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    models_to_run: list[str] | None = None,
    model_specs: list[dict[str, Any]] | None = None,
    target_column: str = "coarse_label",
    test_size: float = 0.2,
    random_state: int = 42,
    per_class_limit: int | None = None,
    group_name: str = "team",
) -> dict[str, dict[str, float]]:
    dataset_path = Path(dataset_path)
    output_dir = ensure_output_dir(Path(output_dir))
    if model_specs is None:
        models_to_run = models_to_run or available_model_names()
        model_specs = [{"name": model_name} for model_name in models_to_run]

    frame = load_dataset(dataset_path, per_class_limit=per_class_limit, random_state=random_state)
    frame.to_csv(output_dir / "loaded_dataset_snapshot.csv", index=False)

    class_distribution = frame[target_column].value_counts().sort_index()
    class_distribution.rename_axis("class_name").reset_index(name="sample_count").to_csv(
        output_dir / "class_distribution.csv", index=False
    )
    save_bar_chart(
        class_distribution,
        output_dir / "class_distribution.png",
        title="类别分布",
        xlabel="类别",
        ylabel="样本数",
        highlight_labels={"Brute Force": "#D55E00", "Web-based": "#E69F00"},
        annotate=True,
        figsize=(10.2, 5.8),
    )

    X, y = prepare_features(frame, target_column=target_column)
    feature_names = list(X.columns)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    metrics_rows: list[dict[str, float | str]] = []
    results: dict[str, dict[str, float]] = {}

    for spec in model_specs:
        base_model_name = spec["name"]
        model_name = str(spec.get("variant", base_model_name))
        overrides = spec.get("overrides")
        feature_transform = spec.get("feature_transform")
        sampler = spec.get("sampler")
        model = build_model(base_model_name, random_state=random_state, overrides=overrides)
        estimator_name = model_display_name(base_model_name)

        X_train_variant, X_test_variant, feature_names_variant, transform_metadata = apply_feature_transform(
            X_train,
            X_test,
            y_train,
            feature_transform=feature_transform,
            random_state=random_state,
        )
        X_train_variant, y_train_variant, sampler_metadata = apply_sampler(
            X_train_variant,
            y_train,
            sampler=sampler,
            random_state=random_state,
            class_names=list(encoder.classes_),
        )
        _write_variant_metadata(
            output_dir=output_dir,
            model_name=model_name,
            feature_names=feature_names_variant,
            transform_metadata=transform_metadata,
            sampler_metadata=sampler_metadata,
        )

        train_start = perf_counter()
        model.fit(X_train_variant, y_train_variant)
        train_seconds = perf_counter() - train_start

        predict_start = perf_counter()
        predictions = model.predict(X_test_variant)
        predict_seconds = perf_counter() - predict_start

        accuracy = accuracy_score(y_test, predictions)
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        metrics_rows.append(
            {
                "model": model_name,
                "base_model": base_model_name,
                "estimator_name": estimator_name,
                "accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "train_seconds": train_seconds,
                "predict_seconds": predict_seconds,
            }
        )
        results[model_name] = {
            "accuracy": accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "train_seconds": train_seconds,
            "predict_seconds": predict_seconds,
        }

        report = classification_report(
            y_test,
            predictions,
            target_names=encoder.classes_,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report).transpose().to_csv(output_dir / f"{model_name}_classification_report.csv")

        confusion = confusion_matrix(y_test, predictions, labels=list(range(len(encoder.classes_))))
        confusion_frame = pd.DataFrame(confusion, index=encoder.classes_, columns=encoder.classes_)
        confusion_frame.to_csv(output_dir / f"{model_name}_confusion_matrix.csv")
        save_heatmap(
            confusion_frame,
            output_dir / f"{model_name}_confusion_matrix.png",
            title=f"{model_name} 混淆矩阵",
            xlabel="预测类别",
            ylabel="真实类别",
        )

        prediction_frame = pd.DataFrame(
            {
                "actual": encoder.inverse_transform(y_test),
                "predicted": encoder.inverse_transform(predictions),
            }
        )
        prediction_frame.to_csv(output_dir / f"{model_name}_predictions.csv", index=False)

        _save_feature_importance(model, feature_names_variant, output_dir, model_name)
        _save_loss_curve(model, output_dir, model_name, group_name)
        _save_model_metadata(model, output_dir, model_name)

    metrics_frame = pd.DataFrame(metrics_rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    metrics_frame.to_csv(output_dir / "metrics_summary.csv", index=False)
    _write_results_summary(
        output_dir=output_dir,
        metrics_frame=metrics_frame,
        class_distribution=class_distribution,
        target_column=target_column,
    )
    return results
