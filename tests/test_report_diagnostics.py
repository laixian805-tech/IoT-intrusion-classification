from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_module(module_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_metrics(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_distribution(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_report(path: Path, brute_force_recall: float, web_recall: float, recon_f1: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "precision": [0.70, 0.60, 0.71, 0.58, 0.80, 0.70],
            "recall": [0.82, brute_force_recall, 0.73, web_recall, 0.80, 0.68],
            "f1-score": [0.75, 0.42, recon_f1, 0.57, 0.80, 0.66],
            "support": [1000.0, 200.0, 900.0, 500.0, 0.80, 2600.0],
        },
        index=["Benign", "Brute Force", "Recon", "Web-based", "accuracy", "macro avg"],
    )
    frame.to_csv(path)


def _write_confusion(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            [800, 20, 120, 60],
            [40, 90, 50, 20],
            [140, 15, 650, 95],
            [110, 10, 180, 200],
        ],
        index=["Benign", "Brute Force", "Recon", "Web-based"],
        columns=["Benign", "Brute Force", "Recon", "Web-based"],
    )
    frame.to_csv(path)


def test_build_report_diagnostics_creates_expected_outputs(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_report_diagnostics.py"
    module = _load_module(script_path, "build_report_diagnostics")

    robust_15000 = tmp_path / "outputs_blackwell_robust_15000_v4"
    robust_50000 = tmp_path / "outputs_blackwell_robust_50000_v2"
    followup = tmp_path / "outputs_blackwell_followup_mlp_15000_v2"

    _write_metrics(
        robust_15000 / "report_suite_summary" / "robust_final_summary.csv",
        [
            {"experiment_group": "optuna_xgboost", "model_variant": "xgboost_baseline", "macro_f1": 0.7547, "accuracy": 0.8074},
            {"experiment_group": "optuna_xgboost", "model_variant": "xgboost_optuna", "macro_f1": 0.7531, "accuracy": 0.8068},
            {"experiment_group": "optuna_lightgbm", "model_variant": "lightgbm_optuna", "macro_f1": 0.7503, "accuracy": 0.8027},
            {"experiment_group": "full_volume_validation", "model_variant": "xgboost_full", "macro_f1": 0.7107, "accuracy": 0.8479},
            {"experiment_group": "full_volume_validation", "model_variant": "random_forest_full", "macro_f1": 0.6775, "accuracy": 0.7721},
            {"experiment_group": "full_volume_validation", "model_variant": "pytorch_mlp_full_log1p", "macro_f1": 0.6197, "accuracy": 0.8334},
        ],
    )
    _write_metrics(
        robust_50000 / "report_suite_summary" / "robust_final_summary.csv",
        [
            {"experiment_group": "optuna_xgboost", "model_variant": "xgboost_baseline", "macro_f1": 0.7319, "accuracy": 0.8324},
            {"experiment_group": "optuna_xgboost", "model_variant": "xgboost_optuna", "macro_f1": 0.7299, "accuracy": 0.8320},
            {"experiment_group": "optuna_lightgbm", "model_variant": "lightgbm_optuna", "macro_f1": 0.7293, "accuracy": 0.8269},
            {"experiment_group": "full_volume_validation", "model_variant": "xgboost_full", "macro_f1": 0.7107, "accuracy": 0.8479},
        ],
    )
    _write_metrics(
        followup / "report_suite_summary" / "improvement_summary.csv",
        [
            {"model_variant": "pytorch_mlp_ce_log1p", "macro_f1": 0.7014, "accuracy": 0.7662},
            {"model_variant": "pytorch_mlp_focal_log1p", "macro_f1": 0.6942, "accuracy": 0.7611},
        ],
    )

    _write_distribution(
        robust_15000 / "baseline_robust" / "class_distribution.csv",
        [
            {"class_name": "Benign", "sample_count": 14988},
            {"class_name": "Brute Force", "sample_count": 1307},
            {"class_name": "Recon", "sample_count": 14981},
            {"class_name": "Web-based", "sample_count": 7501},
        ],
    )
    _write_distribution(
        robust_50000 / "baseline_robust" / "class_distribution.csv",
        [
            {"class_name": "Benign", "sample_count": 49931},
            {"class_name": "Brute Force", "sample_count": 1307},
            {"class_name": "Recon", "sample_count": 49864},
            {"class_name": "Web-based", "sample_count": 7501},
        ],
    )

    report_specs = [
        (robust_15000 / "baseline_robust" / "random_forest_classification_report.csv", 0.41, 0.60, 0.70),
        (robust_15000 / "baseline_robust" / "xgboost_classification_report.csv", 0.33, 0.55, 0.72),
        (robust_15000 / "baseline_robust" / "lightgbm_classification_report.csv", 0.50, 0.67, 0.70),
        (robust_15000 / "baseline_robust" / "pytorch_mlp_log1p_classification_report.csv", 0.25, 0.46, 0.69),
        (robust_15000 / "improvement_optuna_xgboost" / "xgboost_optuna_classification_report.csv", 0.34, 0.55, 0.721),
        (robust_15000 / "improvement_optuna_lightgbm" / "lightgbm_optuna_classification_report.csv", 0.42, 0.65, 0.707),
        (robust_15000 / "validation_full_volume" / "random_forest_full_classification_report.csv", 0.33, 0.52, 0.723),
        (robust_15000 / "validation_full_volume" / "xgboost_full_classification_report.csv", 0.23, 0.25, 0.760),
        (robust_15000 / "validation_full_volume" / "pytorch_mlp_full_log1p_classification_report.csv", 0.24, 0.00, 0.685),
    ]
    for report_path, brute_force_recall, web_recall, recon_f1 in report_specs:
        _write_report(report_path, brute_force_recall, web_recall, recon_f1)

    confusion_paths = [
        robust_15000 / "baseline_robust" / "random_forest_confusion_matrix.csv",
        robust_15000 / "baseline_robust" / "xgboost_confusion_matrix.csv",
        robust_15000 / "baseline_robust" / "lightgbm_confusion_matrix.csv",
        robust_15000 / "baseline_robust" / "pytorch_mlp_log1p_confusion_matrix.csv",
        robust_15000 / "improvement_optuna_xgboost" / "xgboost_optuna_confusion_matrix.csv",
        robust_15000 / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv",
        robust_15000 / "validation_full_volume" / "random_forest_full_confusion_matrix.csv",
        robust_15000 / "validation_full_volume" / "xgboost_full_confusion_matrix.csv",
        robust_15000 / "validation_full_volume" / "pytorch_mlp_full_log1p_confusion_matrix.csv",
    ]
    for confusion_path in confusion_paths:
        _write_confusion(confusion_path)

    generated = module.build_report_diagnostics(
        robust_15000_dir=robust_15000,
        robust_50000_dir=robust_50000,
        followup_dir=followup,
    )

    expected_names = {
        "minority_class_diagnostics.csv",
        "confusion_error_analysis.csv",
        "blackwell_robust_experiment_decision.md",
        "scale_comparison_15000_vs_50000.md",
    }
    assert expected_names == {path.name for path in generated}

    minority_frame = pd.read_csv(robust_15000 / "report_suite_summary" / "minority_class_diagnostics.csv")
    assert {"Brute Force", "Web-based", "Recon"} == set(minority_frame["class"])

    confusion_frame = pd.read_csv(robust_15000 / "report_suite_summary" / "confusion_error_analysis.csv")
    assert {"true_class", "predicted_as", "share_of_true_class"}.issubset(confusion_frame.columns)

    decision_text = (robust_15000 / "report_suite_summary" / "blackwell_robust_experiment_decision.md").read_text(
        encoding="utf-8"
    )
    assert "pytorch_mlp_ce_log1p" in decision_text
    assert "xgboost_baseline" in decision_text

    scale_text = (robust_50000 / "report_suite_summary" / "scale_comparison_15000_vs_50000.md").read_text(
        encoding="utf-8"
    )
    assert "15000/class" in scale_text
    assert "50000/class" in scale_text
    assert "xgboost_full" not in scale_text
