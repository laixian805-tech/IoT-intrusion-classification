from __future__ import annotations

from pathlib import Path

import pandas as pd


LABEL_COLUMNS = {"fine_label", "coarse_label"}


def _collect_csv_paths(dataset_path: Path) -> list[Path]:
    if dataset_path.is_file():
        return [dataset_path]

    csv_paths = sorted(path for path in dataset_path.rglob("*.csv") if path.name != "sampling_report.csv")
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {dataset_path}")
    return csv_paths


def _infer_coarse_label(csv_path: Path) -> str:
    probe = pd.read_csv(csv_path, usecols=["coarse_label"], nrows=1)
    if probe.empty:
        raise ValueError(f"Could not infer coarse_label from empty file: {csv_path}")
    return str(probe.iloc[0]["coarse_label"])


def _sample_per_class(frame: pd.DataFrame, per_class_limit: int, random_state: int) -> pd.DataFrame:
    sampled_frames = []
    for _, group in frame.groupby("coarse_label", sort=True):
        if len(group) <= per_class_limit:
            sampled_frames.append(group)
            continue
        sampled_frames.append(group.sample(n=per_class_limit, random_state=random_state))
    return pd.concat(sampled_frames, ignore_index=True)


def _load_directory_with_class_batches(
    csv_paths: list[Path],
    *,
    per_class_limit: int | None,
    random_state: int,
) -> pd.DataFrame:
    paths_by_label: dict[str, list[Path]] = {}
    for csv_path in csv_paths:
        label = _infer_coarse_label(csv_path)
        paths_by_label.setdefault(label, []).append(csv_path)

    frames = []
    for label_paths in paths_by_label.values():
        label_frame = pd.concat([pd.read_csv(path) for path in label_paths], ignore_index=True)
        if per_class_limit is not None and len(label_frame) > per_class_limit:
            label_frame = label_frame.sample(n=per_class_limit, random_state=random_state)
        frames.append(label_frame)

    return pd.concat(frames, ignore_index=True)


def load_dataset(
    dataset_path: str | Path,
    *,
    per_class_limit: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load one CSV file or recursively load all CSV files in a dataset folder."""

    base_path = Path(dataset_path)
    csv_paths = _collect_csv_paths(base_path)
    if base_path.is_dir():
        frame = _load_directory_with_class_batches(
            csv_paths,
            per_class_limit=per_class_limit,
            random_state=random_state,
        )
    else:
        frames = [pd.read_csv(path) for path in csv_paths]
        frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates().reset_index(drop=True)

    if "coarse_label" not in frame.columns:
        raise ValueError("Expected a coarse_label column in the dataset")

    if per_class_limit is not None and base_path.is_file():
        frame = _sample_per_class(frame, per_class_limit, random_state)

    return frame.reset_index(drop=True)


def prepare_features(
    frame: pd.DataFrame,
    *,
    target_column: str = "coarse_label",
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the dataset into numeric features and a target vector."""

    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing")

    working = frame.copy()
    y = working[target_column].astype(str)

    feature_columns = [column for column in working.columns if column not in LABEL_COLUMNS and column != target_column]
    X = working[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], float("nan"))
    X = X.fillna(X.median(numeric_only=True))
    X = X.astype(float)

    return X, y
