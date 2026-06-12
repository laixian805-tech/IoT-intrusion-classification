from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from iot_multiclass.advanced_models import OptunaLightGBMClassifier
from iot_multiclass.models import build_model
from iot_multiclass.report_suite import run_report_suite


def _build_dataset(path: Path) -> Path:
    rows = []
    labels = [
        ("Benign", 6, 1.0, 24),
        ("DoS", 17, 10.0, 24),
        ("Recon", 1, 20.0, 24),
        ("Brute Force", 6, 30.0, 18),
    ]
    for label, protocol, base, count in labels:
        for i in range(count):
            rows.append(
                {
                    "Header_Length": base + i,
                    "Protocol Type": protocol,
                    "Rate": base * 100 + i,
                    "Tot size": base * 50 + i,
                    "Tot sum": base * 75 + i,
                    "IAT": 0.01 * (i + 1),
                    "Number": 5 + i,
                    "Variance": base * 5 + i,
                    "fine_label": f"{label}_fine",
                    "coarse_label": label,
                }
            )

    frame = pd.DataFrame(rows)
    dataset_path = path / "toy_dataset.csv"
    frame.to_csv(dataset_path, index=False)
    return dataset_path


def test_build_model_supports_fixed_overrides() -> None:
    logistic = build_model(
        "logistic_regression",
        random_state=42,
        overrides={"use_scaler": False, "class_weight": None},
    )
    assert not isinstance(logistic, Pipeline)
    assert logistic.class_weight is None

    forest = build_model(
        "random_forest",
        random_state=42,
        overrides={"class_weight": None, "max_depth": 12},
    )
    assert forest.class_weight is None
    assert forest.max_depth == 12


def test_run_report_suite_creates_ablation_outputs(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "suite_outputs"

    run_report_suite(
        dataset_path=dataset_path,
        output_root=output_dir,
        group_name="周一7-8节第四组",
        test_size=0.25,
        random_state=42,
    )

    expected_dirs = [
        output_dir / "baseline_report",
        output_dir / "ablation_scaling",
        output_dir / "ablation_imbalance",
        output_dir / "ablation_tree_params",
        output_dir / "improvement_feature_sampling",
        output_dir / "improvement_model_comparison",
        output_dir / "improvement_neural_network",
        output_dir / "report_suite_summary",
    ]
    for directory in expected_dirs:
        assert directory.exists()

    summary_path = output_dir / "report_suite_summary" / "ablation_summary.csv"
    summary = pd.read_csv(summary_path)
    assert {
        "experiment_group",
        "model_variant",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "train_seconds",
        "predict_seconds",
    }.issubset(summary.columns)

    assert {"scaling", "imbalance", "tree_params"}.issubset(set(summary["experiment_group"]))

    improvement_summary = pd.read_csv(output_dir / "report_suite_summary" / "improvement_summary.csv")
    assert {
        "experiment_group",
        "model_variant",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    }.issubset(improvement_summary.columns)
    assert {"feature_sampling", "model_comparison", "neural_network"}.issubset(
        set(improvement_summary["experiment_group"])
    )

    improved_log_path = output_dir / "improvement_neural_network" / "mlp_improved_training_log.txt"
    improved_first_line = improved_log_path.read_text(encoding="utf-8").splitlines()[0]
    assert improved_first_line.startswith("周一7-8节第四组：epoch 1, loss=")
    assert improved_first_line.endswith(", model=MLP")

    log_path = output_dir / "baseline_report" / "mlp_training_log.txt"
    first_line = log_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("周一7-8节第四组：epoch 1, loss=")
    assert first_line.endswith(", model=MLP")


def test_run_report_suite_supports_include_suites(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "subset_suite_outputs"

    run_report_suite(
        dataset_path=dataset_path,
        output_root=output_dir,
        group_name="周一7-8节第四组",
        test_size=0.25,
        random_state=42,
        include_suites=["ablation_scaling"],
    )

    assert (output_dir / "ablation_scaling").exists()
    assert not (output_dir / "ablation_imbalance").exists()
    assert not (output_dir / "baseline_report").exists()

    ablation_summary = pd.read_csv(output_dir / "report_suite_summary" / "ablation_summary.csv")
    assert set(ablation_summary["experiment_group"]) == {"scaling"}

    improvement_summary = pd.read_csv(output_dir / "report_suite_summary" / "improvement_summary.csv")
    assert improvement_summary.empty


def test_run_report_suite_rejects_unknown_include_suite(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "invalid_suite_outputs"

    with pytest.raises(ValueError, match="Unknown suites"):
        run_report_suite(
            dataset_path=dataset_path,
            output_root=output_dir,
            group_name="周一7-8节第四组",
            test_size=0.25,
            random_state=42,
            include_suites=["missing_suite"],
        )


def test_optuna_lightgbm_continues_after_failed_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("optuna")

    frame = pd.DataFrame(
        {
            "f1": [0.1, 0.2, 1.1, 1.2, 2.1, 2.2, 3.1, 3.2],
            "f2": [1.0, 1.1, 2.0, 2.1, 3.0, 3.1, 4.0, 4.1],
        }
    )
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)
    classifier = OptunaLightGBMClassifier(n_trials=2, validation_fraction=0.25, random_state=42)

    call_counter = {"count": 0}

    class _DummyEstimator:
        def __init__(self, *, should_fail: bool):
            self.should_fail = should_fail
            self.feature_importances_ = np.array([0.5, 0.5], dtype=float)

        def fit(self, X, y):
            if self.should_fail:
                raise RuntimeError("simulated lightgbm trial failure")
            self.classes_ = np.unique(np.asarray(y, dtype=np.int64))
            return self

        def predict(self, X):
            row_count = len(X)
            return np.resize(np.array([0, 1], dtype=np.int64), row_count)

        def predict_proba(self, X):
            row_count = len(X)
            probs = np.tile(np.array([[0.55, 0.45], [0.35, 0.65]], dtype=float), (max(1, row_count // 2 + 1), 1))
            return probs[:row_count]

    def _fake_build_estimator(self, trial_params):
        call_counter["count"] += 1
        return _DummyEstimator(should_fail=call_counter["count"] == 1)

    monkeypatch.setattr(OptunaLightGBMClassifier, "_build_estimator", _fake_build_estimator)

    classifier.fit(frame, labels)

    assert classifier.metadata_["n_trials"] == 2
    assert classifier.metadata_["n_completed_trials"] == 1
    assert classifier.best_params_ == {}
    assert np.array_equal(classifier.feature_importances_, np.array([0.5, 0.5]))
