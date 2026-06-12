from pathlib import Path
import subprocess
import sys

import pandas as pd

from iot_multiclass.pipeline import run_experiment


def test_run_experiment_creates_metrics_and_confusion_matrix(tmp_path: Path) -> None:
    rows = []
    for label, protocol, base in [
        ("Benign", 6, 1.0),
        ("DoS", 17, 10.0),
        ("Recon", 1, 20.0),
    ]:
        for i in range(12):
            rows.append(
                {
                    "Header_Length": base + i,
                    "Protocol Type": protocol,
                    "Rate": base * 100 + i,
                    "Tot size": base * 50 + i,
                    "IAT": 0.01 * (i + 1),
                    "Variance": base * 5 + i,
                    "fine_label": f"{label}_fine",
                    "coarse_label": label,
                }
            )

    frame = pd.DataFrame(rows)
    dataset_path = tmp_path / "toy_dataset.csv"
    frame.to_csv(dataset_path, index=False)

    output_dir = tmp_path / "outputs"
    result = run_experiment(
        dataset_path=dataset_path,
        output_dir=output_dir,
        models_to_run=["logistic_regression", "random_forest"],
        target_column="coarse_label",
        test_size=0.25,
        random_state=13,
    )

    assert set(result.keys()) == {"logistic_regression", "random_forest"}
    metrics_file = output_dir / "metrics_summary.csv"
    predictions_file = output_dir / "random_forest_predictions.csv"
    confusion_matrix = output_dir / "random_forest_confusion_matrix.csv"
    summary_file = output_dir / "results_summary.md"

    assert metrics_file.exists()
    assert predictions_file.exists()
    assert confusion_matrix.exists()
    assert summary_file.exists()

    metrics = pd.read_csv(metrics_file)
    assert {"model", "accuracy", "macro_f1", "train_seconds", "predict_seconds"}.issubset(
        metrics.columns
    )
    assert "最佳模型" in summary_file.read_text(encoding="utf-8")


def test_cli_help_entrypoint_runs() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/run_experiment.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--dataset-path" in completed.stdout
