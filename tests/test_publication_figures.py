from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.image as mpimg
import pandas as pd


def _load_module(module_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_confusion(path: Path) -> None:
    frame = pd.DataFrame(
        [[18, 2], [3, 17]],
        index=["Benign", "Brute Force"],
        columns=["Benign", "Brute Force"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


def _write_metrics(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_build_publication_figures_creates_expected_outputs(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_publication_figures.py"
    module = _load_module(script_path, "build_publication_figures")

    robust_15000 = tmp_path / "outputs_blackwell_robust_15000_v4"
    robust_50000 = tmp_path / "outputs_blackwell_robust_50000_v2"
    followup = tmp_path / "outputs_blackwell_followup_mlp_15000_v2"
    output_dir = tmp_path / "docs" / "assets" / "report_figures"
    class_distribution_path = robust_15000 / "baseline_robust" / "class_distribution.csv"
    class_distribution_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "class_name": ["Benign", "Brute Force", "Web-based"],
            "sample_count": [14988, 1307, 7501],
        }
    ).to_csv(class_distribution_path, index=False)

    _write_metrics(
        robust_15000 / "report_suite_summary" / "robust_final_summary.csv",
        [
            {"model_variant": "xgboost_optuna", "macro_f1": 0.7558},
            {"model_variant": "lightgbm_optuna", "macro_f1": 0.7515},
        ],
    )
    _write_metrics(
        robust_15000 / "baseline_robust" / "metrics_summary.csv",
        [
            {"model_variant": "random_forest", "macro_f1": 0.7430},
            {"model_variant": "pytorch_mlp_log1p", "macro_f1": 0.7125},
        ],
    )
    _write_metrics(
        robust_15000 / "validation_full_volume" / "metrics_summary.csv",
        [
            {"model_variant": "xgboost_full", "macro_f1": 0.7100},
            {"model_variant": "random_forest_full", "macro_f1": 0.6776},
            {"model_variant": "pytorch_mlp_full_log1p", "macro_f1": 0.6197},
        ],
    )
    _write_metrics(
        robust_50000 / "report_suite_summary" / "robust_final_summary.csv",
        [
            {"model_variant": "xgboost_baseline", "macro_f1": 0.7319},
            {"model_variant": "lightgbm_optuna", "macro_f1": 0.7293},
        ],
    )
    _write_metrics(
        followup / "metrics_summary.csv",
        [
            {"model_variant": "pytorch_mlp_ce_log1p", "macro_f1": 0.7125},
            {"model_variant": "pytorch_mlp_focal_log1p", "macro_f1": 0.7076},
        ],
    )
    feature_importance_path = robust_15000 / "improvement_optuna_xgboost" / "xgboost_optuna_feature_importance.csv"
    feature_importance_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "feature": ["Protocol Type", "Number", "Tot size"],
            "importance": [0.214, 0.208, 0.088],
        }
    ).to_csv(feature_importance_path, index=False)
    _write_confusion(robust_15000 / "improvement_optuna_xgboost" / "xgboost_optuna_confusion_matrix.csv")
    _write_confusion(robust_15000 / "improvement_optuna_lightgbm" / "lightgbm_optuna_confusion_matrix.csv")

    pd.DataFrame({"epoch": [1, 2, 3], "loss": [0.85, 0.69, 0.66]}).to_csv(
        followup / "pytorch_mlp_ce_log1p_loss_curve.csv", index=False
    )
    pd.DataFrame({"epoch": [1, 2, 3], "loss": [0.88, 0.71, 0.69]}).to_csv(
        followup / "pytorch_mlp_focal_log1p_loss_curve.csv", index=False
    )
    (followup / "pytorch_mlp_ce_log1p_training_log.txt").write_text(
        "周一7-8节第四组：epoch 1, loss=0.850000, model=MLP\n"
        "周一7-8节第四组：epoch 2, loss=0.690000, model=MLP\n",
        encoding="utf-8",
    )
    (followup / "pytorch_mlp_focal_log1p_training_log.txt").write_text(
        "周一7-8节第四组：epoch 1, loss=0.880000, model=MLP\n"
        "周一7-8节第四组：epoch 2, loss=0.710000, model=MLP\n",
        encoding="utf-8",
    )

    generated = module.build_publication_figures(
        robust_15000_dir=robust_15000,
        robust_50000_dir=robust_50000,
        followup_dir=followup,
        output_dir=output_dir,
    )

    expected = {
        "figure1_class_distribution.png",
        "figure2_confusion_comparison.png",
        "figure3_scale_comparison.png",
        "figure4_xgboost_feature_importance.png",
        "figure5_mlp_loss_comparison.png",
        "appendix_mlp_training_log.png",
    }
    assert expected == {path.name for path in generated}
    assert (output_dir / "figure3_scale_comparison.csv").exists()
    assert (output_dir / "figure5_mlp_loss_comparison.csv").exists()

    scale_frame = pd.read_csv(output_dir / "figure3_scale_comparison.csv")
    mlp_15000 = scale_frame.loc[
        (scale_frame["路线"] == "PyTorch MLP") & (scale_frame["设置"] == "15000/类"),
        "Macro-F1",
    ].iloc[0]
    assert mlp_15000 == 0.7125

    confusion_image = mpimg.imread(output_dir / "figure2_confusion_comparison.png")
    assert confusion_image.shape[0] > confusion_image.shape[1]
