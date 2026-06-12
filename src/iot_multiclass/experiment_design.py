from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

LOG1P_SELECTED_COLUMNS = [
    "Tot sum",
    "Tot size",
    "AVG",
    "Max",
    "Min",
    "Std",
    "IAT",
    "Rate",
    "Variance",
    "Time_To_Live",
]


def _as_frame(values, feature_names: list[str], index) -> pd.DataFrame:
    return pd.DataFrame(values, columns=feature_names, index=index)


def _count_labels(y_values, class_names: list[str]) -> dict[str, int]:
    counts = Counter(int(value) for value in y_values)
    return {class_names[index]: int(count) for index, count in sorted(counts.items())}


def apply_feature_transform(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train,
    *,
    feature_transform: dict[str, Any] | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    spec = {"name": "none"} | (feature_transform or {})
    name = str(spec["name"])

    if name == "none":
        feature_names = list(X_train.columns)
        metadata = {
            "feature_transform": {
                "name": "none",
                "input_feature_count": len(feature_names),
                "output_feature_count": len(feature_names),
            }
        }
        return X_train.copy(), X_test.copy(), feature_names, metadata

    if name == "log1p_selected":
        feature_names = list(X_train.columns)
        transform_columns = [column for column in LOG1P_SELECTED_COLUMNS if column in X_train.columns]
        X_train_transformed = X_train.copy()
        X_test_transformed = X_test.copy()
        if transform_columns:
            X_train_transformed = X_train_transformed.astype(
                {column: float for column in transform_columns},
                copy=False,
            )
            X_test_transformed = X_test_transformed.astype(
                {column: float for column in transform_columns},
                copy=False,
            )
            X_train_transformed.loc[:, transform_columns] = np.log1p(X_train_transformed[transform_columns])
            X_test_transformed.loc[:, transform_columns] = np.log1p(X_test_transformed[transform_columns])
        metadata = {
            "feature_transform": {
                "name": "log1p_selected",
                "input_feature_count": len(feature_names),
                "output_feature_count": len(feature_names),
                "transformed_feature_names": transform_columns,
            }
        }
        return X_train_transformed, X_test_transformed, feature_names, metadata

    if name == "select_k_best":
        k = min(int(spec.get("k", 20)), X_train.shape[1])
        selector = SelectKBest(score_func=f_classif, k=k)
        train_values = selector.fit_transform(X_train, y_train)
        test_values = selector.transform(X_test)
        feature_names = list(X_train.columns[selector.get_support()])
        metadata = {
            "feature_transform": {
                "name": "select_k_best",
                "k": k,
                "input_feature_count": X_train.shape[1],
                "output_feature_count": len(feature_names),
            }
        }
        return (
            _as_frame(train_values, feature_names, X_train.index),
            _as_frame(test_values, feature_names, X_test.index),
            feature_names,
            metadata,
        )

    if name == "tree_top_k":
        k = min(int(spec.get("k", 20)), X_train.shape[1])
        selector = RandomForestClassifier(
            n_estimators=int(spec.get("n_estimators", 200)),
            class_weight=spec.get("class_weight", "balanced_subsample"),
            n_jobs=-1,
            random_state=random_state,
        )
        selector.fit(X_train, y_train)
        importance = pd.Series(selector.feature_importances_, index=X_train.columns).sort_values(ascending=False)
        feature_names = list(importance.head(k).index)
        metadata = {
            "feature_transform": {
                "name": "tree_top_k",
                "k": k,
                "input_feature_count": X_train.shape[1],
                "output_feature_count": len(feature_names),
            }
        }
        return X_train[feature_names].copy(), X_test[feature_names].copy(), feature_names, metadata

    if name == "pca":
        n_components = min(int(spec.get("n_components", 8)), X_train.shape[1])
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(X_train)
        test_scaled = scaler.transform(X_test)
        pca = PCA(n_components=n_components, random_state=random_state)
        train_values = pca.fit_transform(train_scaled)
        test_values = pca.transform(test_scaled)
        feature_names = [f"PC{i}" for i in range(1, n_components + 1)]
        metadata = {
            "feature_transform": {
                "name": "pca",
                "n_components": n_components,
                "input_feature_count": X_train.shape[1],
                "output_feature_count": len(feature_names),
                "explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
                "explained_variance_total": float(pca.explained_variance_ratio_.sum()),
            }
        }
        return (
            _as_frame(train_values, feature_names, X_train.index),
            _as_frame(test_values, feature_names, X_test.index),
            feature_names,
            metadata,
        )

    raise ValueError(f"Unsupported feature transform: {name}")


def apply_sampler(
    X_train: pd.DataFrame,
    y_train,
    *,
    sampler: dict[str, Any] | None,
    random_state: int,
    class_names: list[str],
) -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    spec = {"name": "none"} | (sampler or {})
    name = str(spec["name"])
    before_counts = _count_labels(y_train, class_names)

    if name == "none":
        metadata = {
            "sampler": {"name": "none"},
            "before_counts": before_counts,
            "after_counts": before_counts,
        }
        return X_train.copy(), y_train, metadata

    if name == "random_over_sampler":
        sampler_obj = RandomOverSampler(random_state=random_state)
    elif name == "random_under_sampler":
        sampler_obj = RandomUnderSampler(random_state=random_state)
    elif name == "smote":
        minority_count = min(Counter(int(value) for value in y_train).values())
        k_neighbors = max(1, min(int(spec.get("k_neighbors", 5)), minority_count - 1))
        sampler_obj = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        spec = spec | {"k_neighbors": k_neighbors}
    else:
        raise ValueError(f"Unsupported sampler: {name}")

    resampled_values, y_resampled = sampler_obj.fit_resample(X_train, y_train)
    X_resampled = _as_frame(resampled_values, list(X_train.columns), range(len(resampled_values)))
    after_counts = _count_labels(y_resampled, class_names)
    metadata = {
        "sampler": spec,
        "before_counts": before_counts,
        "after_counts": after_counts,
    }
    return X_resampled, y_resampled, metadata
