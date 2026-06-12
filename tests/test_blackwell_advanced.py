from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iot_multiclass.experiment_design import apply_feature_transform
from iot_multiclass.models import build_model
from iot_multiclass.report_suite import run_report_suite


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


def test_apply_feature_transform_log1p_selected_tracks_columns() -> None:
    X_train = pd.DataFrame(
        {
            "Tot sum": [9.0, 99.0],
            "Rate": [4.0, 24.0],
            "HTTP": [0.0, 1.0],
            "Protocol Type": [6.0, 17.0],
        }
    )
    X_test = pd.DataFrame(
        {
            "Tot sum": [49.0],
            "Rate": [14.0],
            "HTTP": [1.0],
            "Protocol Type": [6.0],
        }
    )
    y_train = np.array([0, 1])

    train_out, test_out, feature_names, metadata = apply_feature_transform(
        X_train,
        X_test,
        y_train,
        feature_transform={"name": "log1p_selected"},
        random_state=42,
    )

    assert feature_names == ["Tot sum", "Rate", "HTTP", "Protocol Type"]
    np.testing.assert_allclose(train_out["Tot sum"].to_numpy(), np.log1p([9.0, 99.0]))
    np.testing.assert_allclose(train_out["Rate"].to_numpy(), np.log1p([4.0, 24.0]))
    np.testing.assert_allclose(test_out["Tot sum"].to_numpy(), np.log1p([49.0]))
    np.testing.assert_allclose(test_out["Rate"].to_numpy(), np.log1p([14.0]))
    assert train_out["HTTP"].tolist() == [0.0, 1.0]
    assert train_out["Protocol Type"].tolist() == [6.0, 17.0]
    assert metadata["feature_transform"]["name"] == "log1p_selected"
    assert metadata["feature_transform"]["transformed_feature_names"] == ["Tot sum", "Rate"]


def test_build_model_supports_blackwell_estimators() -> None:
    pytorch_mlp = build_model(
        "pytorch_mlp",
        random_state=42,
        overrides={"max_epochs": 2, "batch_size": 8, "device": "cpu"},
    )
    stacking = build_model("stacking", random_state=42)

    for estimator in [pytorch_mlp, stacking]:
        assert hasattr(estimator, "fit")
        assert hasattr(estimator, "predict")
        assert hasattr(estimator, "predict_proba")

    if importlib.util.find_spec("pytorch_tabular") is not None:
        ft_transformer = build_model(
            "ft_transformer",
            random_state=42,
            overrides={"max_epochs": 1, "batch_size": 8, "device": "cpu"},
        )
        assert hasattr(ft_transformer, "fit")
        assert hasattr(ft_transformer, "predict")
        assert hasattr(ft_transformer, "predict_proba")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("xgboost") is None
    or importlib.util.find_spec("pytorch_tabular") is None,
    reason="blackwell smoke tests require torch, xgboost, and pytorch_tabular",
)
def test_run_report_suite_blackwell_creates_outputs(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_root = tmp_path / "outputs_blackwell"

    run_report_suite(
        dataset_path=dataset_path,
        output_root=output_root,
        group_name="周一7-8节第四组",
        test_size=0.25,
        random_state=42,
        per_class_limit=8,
        suite_profile="blackwell_advanced",
    )

    expected_dirs = [
        output_root / "baseline_blackwell",
        output_root / "improvement_log_transform",
        output_root / "improvement_pytorch_focal",
        output_root / "improvement_ft_transformer",
        output_root / "improvement_stacking",
        output_root / "report_suite_summary",
    ]
    for directory in expected_dirs:
        assert directory.exists()

    improvement_summary = pd.read_csv(output_root / "report_suite_summary" / "improvement_summary.csv")
    assert {"log_transform", "pytorch_focal", "ft_transformer", "stacking"}.issubset(
        set(improvement_summary["experiment_group"])
    )

    loaded_snapshot = pd.read_csv(output_root / "baseline_blackwell" / "loaded_dataset_snapshot.csv")
    assert loaded_snapshot["coarse_label"].value_counts().to_dict() == {
        "Benign": 8,
        "DoS": 8,
        "Recon": 8,
        "Brute Force": 8,
    }
    assert (output_root / "improvement_pytorch_focal" / "pytorch_mlp_ce_log1p_loss_curve.csv").exists()
    assert (output_root / "improvement_stacking" / "stacking_rf_xgb_pytorch_predictions.csv").exists()
