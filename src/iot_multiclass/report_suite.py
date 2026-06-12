from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .pipeline import run_experiment
from .reporting import ensure_output_dir

BLACKWELL_EQUALIZED_PER_CLASS_LIMIT = 1300


def _default_suite_specs() -> dict[str, list[dict[str, object]]]:
    return {
        "baseline_report": [
            {"name": "logistic_regression"},
            {"name": "decision_tree"},
            {"name": "random_forest"},
            {"name": "xgboost"},
            {"name": "mlp"},
        ],
        "ablation_scaling": [
            {
                "name": "logistic_regression",
                "variant": "logistic_regression_scaled",
                "overrides": {"use_scaler": True},
            },
            {
                "name": "logistic_regression",
                "variant": "logistic_regression_no_scaler",
                "overrides": {"use_scaler": False},
            },
            {
                "name": "mlp",
                "variant": "mlp_scaled",
                "overrides": {"use_scaler": True},
            },
            {
                "name": "mlp",
                "variant": "mlp_no_scaler",
                "overrides": {"use_scaler": False},
            },
        ],
        "ablation_imbalance": [
            {
                "name": "logistic_regression",
                "variant": "logistic_regression_balanced",
                "overrides": {"class_weight": "balanced"},
            },
            {
                "name": "logistic_regression",
                "variant": "logistic_regression_unweighted",
                "overrides": {"class_weight": None},
            },
            {
                "name": "random_forest",
                "variant": "random_forest_balanced",
                "overrides": {"class_weight": "balanced_subsample"},
            },
            {
                "name": "random_forest",
                "variant": "random_forest_unweighted",
                "overrides": {"class_weight": None},
            },
        ],
        "ablation_tree_params": [
            {
                "name": "decision_tree",
                "variant": "decision_tree_depth_8",
                "overrides": {"max_depth": 8},
            },
            {
                "name": "decision_tree",
                "variant": "decision_tree_depth_12",
                "overrides": {"max_depth": 12},
            },
            {
                "name": "decision_tree",
                "variant": "decision_tree_depth_16",
                "overrides": {"max_depth": 16},
            },
            {
                "name": "random_forest",
                "variant": "random_forest_depth_12",
                "overrides": {"max_depth": 12, "n_estimators": 200},
            },
            {
                "name": "random_forest",
                "variant": "random_forest_depth_18",
                "overrides": {"max_depth": 18, "n_estimators": 200},
            },
        ],
        "improvement_feature_sampling": [
            {
                "name": "random_forest",
                "variant": "rf_raw_none",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
            },
            {
                "name": "random_forest",
                "variant": "rf_raw_random_over_sampler",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "sampler": {"name": "random_over_sampler"},
            },
            {
                "name": "random_forest",
                "variant": "rf_raw_smote",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "sampler": {"name": "smote"},
            },
            {
                "name": "random_forest",
                "variant": "rf_raw_random_under_sampler",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "sampler": {"name": "random_under_sampler"},
            },
            {
                "name": "random_forest",
                "variant": "rf_tree_top_k_none",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "tree_top_k", "k": 20},
            },
            {
                "name": "random_forest",
                "variant": "rf_select_k_best_none",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "select_k_best", "k": 20},
            },
            {
                "name": "random_forest",
                "variant": "rf_select_k_best_random_under_sampler",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "select_k_best", "k": 20},
                "sampler": {"name": "random_under_sampler"},
            },
            {
                "name": "random_forest",
                "variant": "rf_tree_top_k_random_over_sampler",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "tree_top_k", "k": 20},
                "sampler": {"name": "random_over_sampler"},
            },
            {
                "name": "random_forest",
                "variant": "rf_tree_top_k_smote",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "tree_top_k", "k": 20},
                "sampler": {"name": "smote"},
            },
            {
                "name": "random_forest",
                "variant": "rf_pca_none",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "pca", "n_components": 8},
            },
            {
                "name": "random_forest",
                "variant": "rf_pca_smote",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "pca", "n_components": 8},
                "sampler": {"name": "smote"},
            },
        ],
        "improvement_model_comparison": [
            {
                "name": "random_forest",
                "variant": "rf_raw_none",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
            },
            {
                "name": "random_forest",
                "variant": "rf_tree_top_k_smote",
                "overrides": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                "feature_transform": {"name": "tree_top_k", "k": 20},
                "sampler": {"name": "smote"},
            },
            {
                "name": "xgboost",
                "variant": "xgboost_raw_none",
            },
            {
                "name": "xgboost",
                "variant": "xgboost_tree_top_k_smote",
                "feature_transform": {"name": "tree_top_k", "k": 20},
                "sampler": {"name": "smote"},
            },
        ],
        "improvement_neural_network": [
            {
                "name": "mlp",
                "variant": "mlp_baseline",
                "overrides": {
                    "hidden_layer_sizes": (128, 64),
                    "learning_rate_init": 0.001,
                    "alpha": 0.0001,
                    "max_iter": 50,
                    "early_stopping": True,
                },
            },
            {
                "name": "mlp",
                "variant": "mlp_improved",
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "learning_rate_init": 0.0008,
                    "alpha": 0.0005,
                    "batch_size": 128,
                    "max_iter": 80,
                    "validation_fraction": 0.15,
                    "n_iter_no_change": 12,
                    "early_stopping": True,
                },
            },
            {
                "name": "mlp",
                "variant": "mlp_improved_smote",
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "learning_rate_init": 0.0008,
                    "alpha": 0.0005,
                    "batch_size": 128,
                    "max_iter": 80,
                    "validation_fraction": 0.15,
                    "n_iter_no_change": 12,
                    "early_stopping": True,
                },
                "sampler": {"name": "smote"},
            },
        ],
    }


def _blackwell_suite_specs() -> dict[str, list[dict[str, object]]]:
    return {
        "baseline_blackwell": [
            {"name": "logistic_regression"},
            {"name": "decision_tree"},
            {"name": "random_forest"},
            {"name": "xgboost"},
            {"name": "mlp"},
        ],
        "improvement_log_transform": [
            {
                "name": "mlp",
                "variant": "mlp_baseline",
                "overrides": {
                    "hidden_layer_sizes": (128, 64),
                    "learning_rate_init": 0.001,
                    "alpha": 0.0001,
                    "max_iter": 50,
                    "early_stopping": True,
                },
            },
            {
                "name": "mlp",
                "variant": "mlp_log1p_baseline",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "hidden_layer_sizes": (128, 64),
                    "learning_rate_init": 0.001,
                    "alpha": 0.0001,
                    "max_iter": 50,
                    "early_stopping": True,
                },
            },
            {
                "name": "mlp",
                "variant": "mlp_improved",
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "learning_rate_init": 0.0008,
                    "alpha": 0.0005,
                    "batch_size": 128,
                    "max_iter": 80,
                    "validation_fraction": 0.15,
                    "n_iter_no_change": 12,
                    "early_stopping": True,
                },
            },
            {
                "name": "mlp",
                "variant": "mlp_log1p_improved",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "learning_rate_init": 0.0008,
                    "alpha": 0.0005,
                    "batch_size": 128,
                    "max_iter": 80,
                    "validation_fraction": 0.15,
                    "n_iter_no_change": 12,
                    "early_stopping": True,
                },
            },
            {
                "name": "xgboost",
                "variant": "xgboost_raw_none",
            },
            {
                "name": "xgboost",
                "variant": "xgboost_log1p",
                "feature_transform": {"name": "log1p_selected"},
            },
        ],
        "improvement_pytorch_focal": [
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_ce",
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 128,
                    "max_epochs": 6,
                    "validation_fraction": 0.15,
                    "patience": 3,
                    "loss_name": "cross_entropy",
                    "device": "auto",
                },
            },
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_ce_log1p",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 128,
                    "max_epochs": 6,
                    "validation_fraction": 0.15,
                    "patience": 3,
                    "loss_name": "cross_entropy",
                    "device": "auto",
                },
            },
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_focal",
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 128,
                    "max_epochs": 6,
                    "validation_fraction": 0.15,
                    "patience": 3,
                    "loss_name": "focal",
                    "focal_gamma": 2.0,
                    "device": "auto",
                },
            },
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_focal_log1p",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 128,
                    "max_epochs": 6,
                    "validation_fraction": 0.15,
                    "patience": 3,
                    "loss_name": "focal",
                    "focal_gamma": 2.0,
                    "device": "auto",
                },
            },
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_focal_log1p_smote",
                "feature_transform": {"name": "log1p_selected"},
                "sampler": {"name": "smote"},
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 128,
                    "max_epochs": 6,
                    "validation_fraction": 0.15,
                    "patience": 3,
                    "loss_name": "focal",
                    "focal_gamma": 2.0,
                    "device": "auto",
                },
            },
        ],
        "improvement_ft_transformer": [
            {
                "name": "ft_transformer",
                "variant": "ft_transformer_raw",
                "overrides": {
                    "max_epochs": 3,
                    "batch_size": 128,
                    "validation_fraction": 0.15,
                    "device": "auto",
                },
            },
            {
                "name": "ft_transformer",
                "variant": "ft_transformer_log1p",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "max_epochs": 3,
                    "batch_size": 128,
                    "validation_fraction": 0.15,
                    "device": "auto",
                },
            },
            {
                "name": "ft_transformer",
                "variant": "ft_transformer_log1p_smote",
                "feature_transform": {"name": "log1p_selected"},
                "sampler": {"name": "smote"},
                "overrides": {
                    "max_epochs": 3,
                    "batch_size": 128,
                    "validation_fraction": 0.15,
                    "device": "auto",
                },
            },
        ],
        "improvement_stacking": [
            {
                "name": "stacking",
                "variant": "stacking_rf_xgb_pytorch",
                "overrides": {
                    "base_model_names": ["random_forest", "xgboost", "pytorch_mlp"],
                    "base_overrides": {
                        "random_forest": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                        "xgboost": {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.08},
                        "pytorch_mlp": {
                            "hidden_layer_sizes": (256, 128, 64),
                            "batch_size": 128,
                            "max_epochs": 4,
                            "validation_fraction": 0.15,
                            "patience": 2,
                            "loss_name": "focal",
                            "focal_gamma": 2.0,
                            "device": "auto",
                        },
                    },
                    "cv": 5,
                },
                "feature_transform": {"name": "log1p_selected"},
            },
            {
                "name": "stacking",
                "variant": "stacking_rf_xgb_ft",
                "overrides": {
                    "base_model_names": ["random_forest", "xgboost", "ft_transformer"],
                    "base_overrides": {
                        "random_forest": {"class_weight": None, "max_depth": 18, "n_estimators": 200},
                        "xgboost": {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.08},
                        "ft_transformer": {
                            "max_epochs": 2,
                            "batch_size": 128,
                            "validation_fraction": 0.15,
                            "device": "auto",
                        },
                    },
                    "cv": 5,
                },
                "feature_transform": {"name": "log1p_selected"},
            },
        ],
    }


def _blackwell_robust_suite_specs() -> dict[str, list[dict[str, object]]]:
    baseline_model_specs = [
        {
            "name": "random_forest",
            "variant": "random_forest",
            "overrides": {"n_estimators": 200, "max_depth": 18},
        },
        {
            "name": "xgboost",
            "variant": "xgboost",
            "overrides": {
                "n_estimators": 250,
                "max_depth": 8,
                "learning_rate": 0.08,
                "tree_method": "hist",
                "device": "auto",
            },
        },
        {
            "name": "lightgbm",
            "variant": "lightgbm",
            "overrides": {
                "n_estimators": 250,
                "learning_rate": 0.08,
                "class_weight": "balanced",
                "device_type": "auto",
            },
        },
        {
            "name": "pytorch_mlp",
            "variant": "pytorch_mlp_log1p",
            "feature_transform": {"name": "log1p_selected"},
            "overrides": {
                "hidden_layer_sizes": (256, 128, 64),
                "batch_size": 256,
                "max_epochs": 12,
                "validation_fraction": 0.15,
                "patience": 4,
                "loss_name": "cross_entropy",
                "device": "auto",
            },
        },
    ]
    return {
        "baseline_equalized": baseline_model_specs,
        "baseline_robust": baseline_model_specs,
        "improvement_optuna_xgboost": [
            {
                "name": "xgboost",
                "variant": "xgboost_baseline",
                "overrides": {
                    "n_estimators": 250,
                    "max_depth": 8,
                    "learning_rate": 0.08,
                    "tree_method": "hist",
                    "device": "auto",
                },
            },
            {
                "name": "optuna_xgboost",
                "variant": "xgboost_optuna",
                "overrides": {
                    "n_trials": 15,
                    "validation_fraction": 0.2,
                    "base_n_estimators": 250,
                    "tree_method": "hist",
                    "device": "auto",
                },
            },
        ],
        "improvement_optuna_lightgbm": [
            {
                "name": "lightgbm",
                "variant": "lightgbm_log1p_baseline",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "n_estimators": 250,
                    "learning_rate": 0.08,
                    "class_weight": "balanced",
                    "device_type": "auto",
                },
            },
            {
                "name": "optuna_lightgbm",
                "variant": "lightgbm_optuna",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "n_trials": 15,
                    "validation_fraction": 0.2,
                    "base_n_estimators": 250,
                    "class_weight": "balanced",
                    "device_type": "auto",
                },
            },
        ],
        "validation_full_volume": [
            {
                "name": "random_forest",
                "variant": "random_forest_full",
                "overrides": {"n_estimators": 200, "max_depth": 18},
            },
            {
                "name": "xgboost",
                "variant": "xgboost_full",
                "overrides": {
                    "n_estimators": 250,
                    "max_depth": 8,
                    "learning_rate": 0.08,
                    "tree_method": "hist",
                    "device": "auto",
                },
            },
            {
                "name": "pytorch_mlp",
                "variant": "pytorch_mlp_full_log1p",
                "feature_transform": {"name": "log1p_selected"},
                "overrides": {
                    "hidden_layer_sizes": (256, 128, 64),
                    "batch_size": 256,
                    "max_epochs": 10,
                    "validation_fraction": 0.15,
                    "patience": 4,
                    "loss_name": "cross_entropy",
                    "device": "auto",
                },
            },
        ],
    }


def _suite_specs(profile: str) -> dict[str, list[dict[str, object]]]:
    if profile == "default":
        return _default_suite_specs()
    if profile == "blackwell_advanced":
        return _blackwell_suite_specs()
    if profile == "blackwell_robust":
        return _blackwell_robust_suite_specs()
    raise ValueError(f"Unsupported suite profile: {profile}")


def _suite_per_class_limit(profile: str, suite_name: str, per_class_limit: int | None) -> int | None:
    if profile == "blackwell_robust" and suite_name == "baseline_equalized":
        return BLACKWELL_EQUALIZED_PER_CLASS_LIMIT
    if profile == "blackwell_robust" and suite_name == "validation_full_volume":
        return None
    return per_class_limit


def _write_robust_final_summary(summary_dir: Path, improvement_summary: pd.DataFrame) -> None:
    if improvement_summary.empty:
        return

    final_groups = {"optuna_xgboost", "optuna_lightgbm", "full_volume_validation"}
    final_summary = improvement_summary[improvement_summary["experiment_group"].isin(final_groups)].copy()
    if final_summary.empty:
        return

    final_summary = final_summary.sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    final_summary.to_csv(summary_dir / "robust_final_summary.csv", index=False)


def run_report_suite(
    *,
    dataset_path: str | Path,
    output_root: str | Path,
    group_name: str,
    test_size: float = 0.2,
    random_state: int = 42,
    per_class_limit: int | None = None,
    suite_profile: str = "default",
    include_suites: list[str] | None = None,
) -> Path:
    output_root = ensure_output_dir(Path(output_root))
    summary_dir = ensure_output_dir(output_root / "report_suite_summary")
    ablation_frames: list[pd.DataFrame] = []
    improvement_frames: list[pd.DataFrame] = []
    suite_specs = _suite_specs(suite_profile)

    if include_suites is not None:
        requested_suites = set(include_suites)
        unknown_suites = requested_suites.difference(suite_specs)
        if unknown_suites:
            unknown = ", ".join(sorted(unknown_suites))
            raise ValueError(f"Unknown suites for profile '{suite_profile}': {unknown}")
        suite_items = [(name, specs) for name, specs in suite_specs.items() if name in requested_suites]
    else:
        suite_items = list(suite_specs.items())

    for suite_name, model_specs in suite_items:
        suite_output_dir = output_root / suite_name
        run_experiment(
            dataset_path=dataset_path,
            output_dir=suite_output_dir,
            model_specs=model_specs,
            test_size=test_size,
            random_state=random_state,
            per_class_limit=_suite_per_class_limit(suite_profile, suite_name, per_class_limit),
            group_name=group_name,
        )

        if suite_name in {"baseline_report", "baseline_blackwell", "baseline_equalized", "baseline_robust"}:
            continue

        metrics_frame = pd.read_csv(suite_output_dir / "metrics_summary.csv")
        metrics_frame = metrics_frame.rename(columns={"model": "model_variant"})
        if suite_name.startswith("ablation_"):
            metrics_frame.insert(0, "experiment_group", suite_name.removeprefix("ablation_"))
            ablation_frames.append(metrics_frame)
            continue

        if suite_name.startswith("improvement_"):
            metrics_frame.insert(0, "experiment_group", suite_name.removeprefix("improvement_"))
            improvement_frames.append(metrics_frame)
            continue

        if suite_name.startswith("validation_"):
            validation_group = suite_name.removeprefix("validation_")
            if suite_name == "validation_full_volume":
                validation_group = "full_volume_validation"
            metrics_frame.insert(0, "experiment_group", validation_group)
            improvement_frames.append(metrics_frame)

    ablation_summary = (
        pd.concat(ablation_frames, ignore_index=True)
        if ablation_frames
        else pd.DataFrame(
            columns=[
                "experiment_group",
                "model_variant",
                "base_model",
                "estimator_name",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "train_seconds",
                "predict_seconds",
            ]
        )
    )
    ablation_summary.to_csv(summary_dir / "ablation_summary.csv", index=False)
    improvement_summary = (
        pd.concat(improvement_frames, ignore_index=True)
        if improvement_frames
        else pd.DataFrame(
            columns=[
                "experiment_group",
                "model_variant",
                "base_model",
                "estimator_name",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "train_seconds",
                "predict_seconds",
            ]
        )
    )
    improvement_summary.to_csv(summary_dir / "improvement_summary.csv", index=False)
    if suite_profile == "blackwell_robust":
        _write_robust_final_summary(summary_dir, improvement_summary)
    return summary_dir / "ablation_summary.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the fixed IoT course report experiment suite.")
    parser.add_argument("--dataset-path", type=Path, required=True, help="CSV file or dataset directory.")
    parser.add_argument("--output-root", type=Path, required=True, help="Root directory for report suite outputs.")
    parser.add_argument("--group-name", default="周一7-8节第四组")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--per-class-limit", type=int, default=None)
    parser.add_argument("--include-suites", nargs="+", default=None)
    parser.add_argument(
        "--suite-profile",
        choices=["default", "blackwell_advanced", "blackwell_robust"],
        default="default",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_report_suite(
        dataset_path=args.dataset_path,
        output_root=args.output_root,
        group_name=args.group_name,
        test_size=args.test_size,
        random_state=args.random_state,
        per_class_limit=args.per_class_limit,
        suite_profile=args.suite_profile,
        include_suites=args.include_suites,
    )
