from __future__ import annotations

from importlib.util import find_spec
from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier
from sklearn.tree import DecisionTreeClassifier

from .advanced_models import (
    FTTransformerClassifier,
    OptunaLightGBMClassifier,
    OptunaXGBoostClassifier,
    PyTorchMLPClassifier,
    resolve_lightgbm_runtime_params,
    resolve_xgboost_runtime_params,
)


def available_model_names() -> list[str]:
    return [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
        "mlp",
    ]


def model_display_name(name: str) -> str:
    if name == "xgboost" and find_spec("xgboost") is None:
        return "hist_gradient_boosting_fallback"
    if name == "lightgbm" and find_spec("lightgbm") is None:
        return "hist_gradient_boosting_fallback"
    return name


def _build_stacking_model(*, random_state: int, overrides: dict[str, Any]):
    base_model_names = overrides.get("base_model_names", ["random_forest", "xgboost", "pytorch_mlp"])
    base_overrides = overrides.get("base_overrides", {})
    estimators = []
    for base_model_name in base_model_names:
        nested_overrides = base_overrides.get(base_model_name, {})
        estimators.append(
            (
                base_model_name,
                build_model(base_model_name, random_state=random_state, overrides=nested_overrides),
            )
        )

    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
        stack_method="predict_proba",
        cv=int(overrides.get("cv", 5)),
        passthrough=False,
        n_jobs=overrides.get("n_jobs"),
    )


def build_model(name: str, *, random_state: int, overrides: dict[str, Any] | None = None):
    overrides = overrides or {}

    if name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=1000,
            class_weight=overrides.get("class_weight", "balanced"),
            random_state=random_state,
        )
        if not overrides.get("use_scaler", True):
            return estimator

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )

    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=overrides.get("max_depth", 12),
            min_samples_leaf=overrides.get("min_samples_leaf", 5),
            class_weight=overrides.get("class_weight", "balanced"),
            random_state=random_state,
        )

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=overrides.get("n_estimators", 200),
            max_depth=overrides.get("max_depth", 18),
            min_samples_leaf=overrides.get("min_samples_leaf", 2),
            class_weight=overrides.get("class_weight", "balanced_subsample"),
            n_jobs=-1,
            random_state=random_state,
        )

    if name == "xgboost":
        if find_spec("xgboost") is not None:
            from xgboost import XGBClassifier

            estimator_kwargs = {
                "n_estimators": overrides.get("n_estimators", 250),
                "max_depth": overrides.get("max_depth", 8),
                "learning_rate": overrides.get("learning_rate", 0.08),
                "subsample": overrides.get("subsample", 0.9),
                "colsample_bytree": overrides.get("colsample_bytree", 0.9),
                "objective": overrides.get("objective", "multi:softprob"),
                "eval_metric": overrides.get("eval_metric", "mlogloss"),
                "random_state": random_state,
                "n_jobs": overrides.get("n_jobs", -1),
            }
            estimator_kwargs.update(
                resolve_xgboost_runtime_params(
                    requested_device=overrides.get("device"),
                    requested_tree_method=overrides.get("tree_method"),
                )
            )
            return XGBClassifier(**estimator_kwargs)

        return HistGradientBoostingClassifier(
            max_depth=overrides.get("max_depth", 10),
            learning_rate=overrides.get("learning_rate", 0.08),
            max_iter=overrides.get("max_iter", overrides.get("n_estimators", 250)),
            random_state=random_state,
        )

    if name == "lightgbm":
        if find_spec("lightgbm") is not None:
            from lightgbm import LGBMClassifier

            estimator_kwargs = {
                "n_estimators": overrides.get("n_estimators", 250),
                "max_depth": overrides.get("max_depth", -1),
                "num_leaves": overrides.get("num_leaves", 31),
                "learning_rate": overrides.get("learning_rate", 0.08),
                "subsample": overrides.get("subsample", 0.9),
                "colsample_bytree": overrides.get("colsample_bytree", 0.9),
                "class_weight": overrides.get("class_weight", "balanced"),
                "reg_alpha": overrides.get("reg_alpha", 0.0),
                "reg_lambda": overrides.get("reg_lambda", 0.0),
                "objective": overrides.get("objective", "multiclass"),
                "n_jobs": overrides.get("n_jobs", -1),
                "random_state": random_state,
                "verbosity": overrides.get("verbosity", -1),
            }
            estimator_kwargs.update(
                resolve_lightgbm_runtime_params(
                    requested_device_type=overrides.get("device_type"),
                )
            )
            return LGBMClassifier(**estimator_kwargs)

        return HistGradientBoostingClassifier(
            max_depth=overrides.get("max_depth", 10),
            learning_rate=overrides.get("learning_rate", 0.08),
            max_iter=overrides.get("max_iter", overrides.get("n_estimators", 250)),
            random_state=random_state,
        )

    if name == "optuna_xgboost":
        return OptunaXGBoostClassifier(
            n_trials=int(overrides.get("n_trials", 15)),
            validation_fraction=float(overrides.get("validation_fraction", 0.2)),
            timeout=overrides.get("timeout"),
            random_state=random_state,
            n_jobs=int(overrides.get("n_jobs", -1)),
            base_n_estimators=int(overrides.get("base_n_estimators", 250)),
            tree_method=str(overrides.get("tree_method", "hist")),
            device=overrides.get("device"),
        )

    if name == "optuna_lightgbm":
        return OptunaLightGBMClassifier(
            n_trials=int(overrides.get("n_trials", 15)),
            validation_fraction=float(overrides.get("validation_fraction", 0.2)),
            timeout=overrides.get("timeout"),
            random_state=random_state,
            n_jobs=int(overrides.get("n_jobs", -1)),
            base_n_estimators=int(overrides.get("base_n_estimators", 250)),
            class_weight=overrides.get("class_weight", "balanced"),
            device_type=overrides.get("device_type"),
        )

    if name == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=overrides.get("hidden_layer_sizes", (128, 64)),
            activation=overrides.get("activation", "relu"),
            learning_rate_init=overrides.get("learning_rate_init", 0.001),
            alpha=overrides.get("alpha", 0.0001),
            batch_size=overrides.get("batch_size", "auto"),
            max_iter=overrides.get("max_iter", 50),
            early_stopping=overrides.get("early_stopping", True),
            validation_fraction=overrides.get("validation_fraction", 0.1),
            n_iter_no_change=overrides.get("n_iter_no_change", 10),
            random_state=random_state,
        )
        if not overrides.get("use_scaler", True):
            return estimator

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ]
        )

    if name == "pytorch_mlp":
        return PyTorchMLPClassifier(
            hidden_layer_sizes=tuple(overrides.get("hidden_layer_sizes", (256, 128, 64))),
            dropout=float(overrides.get("dropout", 0.2)),
            learning_rate=float(overrides.get("learning_rate", 0.001)),
            batch_size=int(overrides.get("batch_size", 128)),
            max_epochs=int(overrides.get("max_epochs", 20)),
            validation_fraction=float(overrides.get("validation_fraction", 0.15)),
            patience=int(overrides.get("patience", 5)),
            weight_decay=float(overrides.get("weight_decay", 0.0005)),
            loss_name=str(overrides.get("loss_name", "cross_entropy")),
            focal_gamma=float(overrides.get("focal_gamma", 2.0)),
            device=str(overrides.get("device", "auto")),
            use_scaler=bool(overrides.get("use_scaler", True)),
            random_state=random_state,
        )

    if name == "ft_transformer":
        return FTTransformerClassifier(
            max_epochs=int(overrides.get("max_epochs", 5)),
            batch_size=int(overrides.get("batch_size", 128)),
            learning_rate=float(overrides.get("learning_rate", 0.001)),
            validation_fraction=float(overrides.get("validation_fraction", 0.15)),
            device=str(overrides.get("device", "auto")),
            input_embed_dim=int(overrides.get("input_embed_dim", 32)),
            num_attn_blocks=int(overrides.get("num_attn_blocks", 4)),
            num_heads=int(overrides.get("num_heads", 8)),
            random_state=random_state,
        )

    if name == "stacking":
        return _build_stacking_model(random_state=random_state, overrides=overrides)

    raise ValueError(f"Unsupported model name: {name}")
