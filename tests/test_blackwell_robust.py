from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from iot_multiclass.models import build_model, model_display_name
from iot_multiclass.report_suite import _suite_per_class_limit, _suite_specs, run_report_suite


def _build_dataset(path: Path) -> Path:
    rows = []
    labels = [
        ("Benign", 6, 1.0, 20),
        ("DoS", 17, 10.0, 20),
        ("Recon", 1, 20.0, 20),
        ("Brute Force", 6, 30.0, 20),
    ]
    for label, protocol, base, count in labels:
        for i in range(count):
            rows.append(
                {
                    "Header_Length": base + i,
                    "Protocol Type": protocol,
                    "Time_To_Live": 32 + i,
                    "Rate": base * 100 + i,
                    "HTTP": float(i % 2),
                    "Tot size": base * 50 + i,
                    "Tot sum": base * 75 + i,
                    "IAT": 0.01 * (i + 1),
                    "Number": 5 + i,
                    "Variance": base * 5 + i,
                    "AVG": base * 20 + i,
                    "Max": base * 25 + i,
                    "Min": base * 10 + i,
                    "Std": base * 3 + i,
                    "fine_label": f"{label}_fine",
                    "coarse_label": label,
                }
            )
    frame = pd.DataFrame(rows)
    dataset_path = path / "toy_dataset.csv"
    frame.to_csv(dataset_path, index=False)
    return dataset_path


def test_build_model_supports_robust_estimators() -> None:
    lightgbm = build_model("lightgbm", random_state=42)
    optuna_xgboost = build_model("optuna_xgboost", random_state=42, overrides={"n_trials": 2})
    optuna_lightgbm = build_model("optuna_lightgbm", random_state=42, overrides={"n_trials": 2})

    for estimator in [lightgbm, optuna_xgboost, optuna_lightgbm]:
        assert hasattr(estimator, "fit")
        assert hasattr(estimator, "predict")
        assert hasattr(estimator, "predict_proba")

    if importlib.util.find_spec("lightgbm") is None:
        assert model_display_name("lightgbm") == "hist_gradient_boosting_fallback"


def test_blackwell_robust_adds_equalized_tier_before_main_experiments() -> None:
    suite_specs = _suite_specs("blackwell_robust")

    assert list(suite_specs)[:2] == ["baseline_equalized", "baseline_robust"]
    assert _suite_per_class_limit("blackwell_robust", "baseline_equalized", 15000) == 1300
    assert _suite_per_class_limit("blackwell_robust", "baseline_robust", 15000) == 15000
    assert _suite_per_class_limit("blackwell_robust", "validation_full_volume", 15000) is None


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("xgboost") is None
    or importlib.util.find_spec("lightgbm") is None
    or importlib.util.find_spec("optuna") is None,
    reason="robust smoke tests require torch, xgboost, lightgbm, and optuna",
)
def test_run_report_suite_blackwell_robust_creates_outputs(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_root = tmp_path / "outputs_blackwell_robust"

    run_report_suite(
        dataset_path=dataset_path,
        output_root=output_root,
        group_name="周一7-8节第四组",
        test_size=0.25,
        random_state=42,
        per_class_limit=8,
        suite_profile="blackwell_robust",
    )

    expected_dirs = [
        output_root / "baseline_equalized",
        output_root / "baseline_robust",
        output_root / "improvement_optuna_xgboost",
        output_root / "improvement_optuna_lightgbm",
        output_root / "validation_full_volume",
        output_root / "report_suite_summary",
    ]
    for directory in expected_dirs:
        assert directory.exists()

    equalized_snapshot = pd.read_csv(output_root / "baseline_equalized" / "loaded_dataset_snapshot.csv")
    assert equalized_snapshot["coarse_label"].value_counts().to_dict() == {
        "Benign": 20,
        "DoS": 20,
        "Recon": 20,
        "Brute Force": 20,
    }

    baseline_snapshot = pd.read_csv(output_root / "baseline_robust" / "loaded_dataset_snapshot.csv")
    assert baseline_snapshot["coarse_label"].value_counts().to_dict() == {
        "Benign": 8,
        "DoS": 8,
        "Recon": 8,
        "Brute Force": 8,
    }

    validation_snapshot = pd.read_csv(output_root / "validation_full_volume" / "loaded_dataset_snapshot.csv")
    assert validation_snapshot["coarse_label"].value_counts().to_dict() == {
        "Benign": 20,
        "DoS": 20,
        "Recon": 20,
        "Brute Force": 20,
    }

    summary = pd.read_csv(output_root / "report_suite_summary" / "improvement_summary.csv")
    assert {"optuna_xgboost", "optuna_lightgbm", "full_volume_validation"}.issubset(
        set(summary["experiment_group"])
    )
    assert (output_root / "improvement_optuna_xgboost" / "xgboost_optuna_predictions.csv").exists()
    assert (output_root / "improvement_optuna_lightgbm" / "lightgbm_optuna_predictions.csv").exists()
