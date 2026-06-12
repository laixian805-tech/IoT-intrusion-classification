from pathlib import Path

import pandas as pd

from iot_multiclass.data import load_dataset, prepare_features


def _write_csv(path: Path, coarse_label: str, rows: int) -> None:
    frame = pd.DataFrame(
        {
            "Header_Length": [10.0 + i for i in range(rows)],
            "Protocol Type": [6] * rows,
            "Rate": [100.0 + i for i in range(rows)],
            "Tot size": [500 + i for i in range(rows)],
            "IAT": [0.01 * (i + 1) for i in range(rows)],
            "fine_label": [f"{coarse_label}_fine"] * rows,
            "coarse_label": [coarse_label] * rows,
        }
    )
    frame.to_csv(path, index=False)


def test_load_dataset_honors_per_class_limit(tmp_path: Path) -> None:
    benign_dir = tmp_path / "Benign"
    dos_dir = tmp_path / "DoS"
    benign_dir.mkdir()
    dos_dir.mkdir()
    _write_csv(benign_dir / "benign.csv", "Benign", 5)
    _write_csv(dos_dir / "dos.csv", "DoS", 4)

    frame = load_dataset(tmp_path, per_class_limit=3, random_state=7)

    assert set(frame["coarse_label"]) == {"Benign", "DoS"}
    assert frame["coarse_label"].value_counts().to_dict() == {"Benign": 3, "DoS": 3}
    assert "fine_label" in frame.columns


def test_prepare_features_replaces_infinite_values_with_numeric_medians() -> None:
    frame = pd.DataFrame(
        {
            "Rate": [1.0, float("inf"), 3.0],
            "Tot sum": [10.0, 20.0, float("-inf")],
            "fine_label": ["a", "b", "c"],
            "coarse_label": ["Benign", "DoS", "Recon"],
        }
    )

    X, y = prepare_features(frame, target_column="coarse_label")

    assert y.tolist() == ["Benign", "DoS", "Recon"]
    assert X.isna().sum().sum() == 0
    assert not X.isin([float("inf"), float("-inf")]).any().any()
    assert all(dtype.kind in {"f", "i"} for dtype in X.dtypes)
