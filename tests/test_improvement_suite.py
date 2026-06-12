import json
from pathlib import Path

import pandas as pd

from iot_multiclass.pipeline import run_experiment


def _build_dataset(path: Path) -> Path:
    rows = []
    labels = [
        ("Benign", 6, 1.0, 40),
        ("DoS", 17, 10.0, 40),
        ("Recon", 1, 20.0, 36),
        ("Brute Force", 6, 30.0, 24),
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
                    "Magnitude": base * 4 + i,
                    "Radius": base * 3 + i,
                    "Covariance": base * 2 + i,
                    "fine_label": f"{label}_fine",
                    "coarse_label": label,
                }
            )

    frame = pd.DataFrame(rows)
    dataset_path = path / "toy_dataset.csv"
    frame.to_csv(dataset_path, index=False)
    return dataset_path


def test_run_experiment_supports_feature_selection_and_resampling(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "improvement_outputs"

    result = run_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_specs=[
            {
                "name": "random_forest",
                "variant": "rf_tree_top_k_smote",
                "feature_transform": {"name": "tree_top_k", "k": 5},
                "sampler": {"name": "smote"},
            }
        ],
        target_column="coarse_label",
        test_size=0.25,
        random_state=13,
    )

    assert "rf_tree_top_k_smote" in result

    selected_features = pd.read_csv(output_dir / "rf_tree_top_k_smote_selected_feature_names.csv")
    assert list(selected_features.columns) == ["feature_name"]
    assert len(selected_features) == 5

    transform_metadata = json.loads(
        (output_dir / "rf_tree_top_k_smote_transform_metadata.json").read_text(encoding="utf-8")
    )
    assert transform_metadata["feature_transform"]["name"] == "tree_top_k"
    assert transform_metadata["feature_transform"]["k"] == 5

    resampling_metadata = json.loads(
        (output_dir / "rf_tree_top_k_smote_resampling_summary.json").read_text(encoding="utf-8")
    )
    assert resampling_metadata["sampler"]["name"] == "smote"
    assert resampling_metadata["after_counts"]["Brute Force"] >= resampling_metadata["before_counts"]["Brute Force"]


def test_run_experiment_saves_pca_component_names(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "pca_outputs"

    run_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_specs=[
            {
                "name": "random_forest",
                "variant": "rf_pca_ros",
                "feature_transform": {"name": "pca", "n_components": 4},
                "sampler": {"name": "random_over_sampler"},
            }
        ],
        target_column="coarse_label",
        test_size=0.25,
        random_state=7,
    )

    selected_features = pd.read_csv(output_dir / "rf_pca_ros_selected_feature_names.csv")
    assert selected_features["feature_name"].tolist() == ["PC1", "PC2", "PC3", "PC4"]

    transform_metadata = json.loads(
        (output_dir / "rf_pca_ros_transform_metadata.json").read_text(encoding="utf-8")
    )
    assert transform_metadata["feature_transform"]["name"] == "pca"
    assert transform_metadata["feature_transform"]["n_components"] == 4


def test_run_experiment_supports_select_k_best_and_random_under_sampler(tmp_path: Path) -> None:
    dataset_path = _build_dataset(tmp_path)
    output_dir = tmp_path / "select_k_best_outputs"

    result = run_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        model_specs=[
            {
                "name": "random_forest",
                "variant": "rf_select_k_best_rus",
                "feature_transform": {"name": "select_k_best", "k": 6},
                "sampler": {"name": "random_under_sampler"},
            }
        ],
        target_column="coarse_label",
        test_size=0.25,
        random_state=11,
    )

    assert "rf_select_k_best_rus" in result

    selected_features = pd.read_csv(output_dir / "rf_select_k_best_rus_selected_feature_names.csv")
    assert len(selected_features) == 6

    transform_metadata = json.loads(
        (output_dir / "rf_select_k_best_rus_transform_metadata.json").read_text(encoding="utf-8")
    )
    assert transform_metadata["feature_transform"]["name"] == "select_k_best"
    assert transform_metadata["feature_transform"]["k"] == 6

    resampling_metadata = json.loads(
        (output_dir / "rf_select_k_best_rus_resampling_summary.json").read_text(encoding="utf-8")
    )
    assert resampling_metadata["sampler"]["name"] == "random_under_sampler"
    before_counts = resampling_metadata["before_counts"]
    after_counts = resampling_metadata["after_counts"]
    assert len(set(after_counts.values())) == 1
    assert max(after_counts.values()) <= min(before_counts.values())
