from __future__ import annotations

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from iot_multiclass.reporting import ensure_output_dir, save_text_image


def _read_lines(path: Path, start: int, end: int) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[start - 1 : end]


def _read_numbered_ranges(
    path: Path,
    ranges: list[tuple[int, int]],
    *,
    labels: list[str] | None = None,
) -> list[str]:
    all_lines = path.read_text(encoding="utf-8").splitlines()
    output: list[str] = []
    labels = labels or [""] * len(ranges)
    for index, ((start, end), label) in enumerate(zip(ranges, labels, strict=True)):
        if label:
            output.append(label)
        for line_no in range(start, end + 1):
            output.append(f"{line_no:>4}  {all_lines[line_no - 1]}")
        if index != len(ranges) - 1:
            output.append("...")
            output.append("")
    return output


def _build_ranked_summary_lines(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    lines = [f"[source] {csv_path.relative_to(ROOT)}", ""]
    for index, row in enumerate(rows, start=1):
        lines.append(f"{index}. {row['experiment_group']} / {row['model_variant']}")
        lines.append(
            "   "
            f"accuracy={float(row['accuracy']):.4f}  "
            f"macro_f1={float(row['macro_f1']):.4f}  "
            f"train_s={float(row['train_seconds']):.3f}"
        )
    return lines


def _build_plain_excerpt(path: Path, *, max_lines: int | None = None) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if max_lines is not None:
        lines = lines[:max_lines]
    return [f"[source] {path.relative_to(ROOT)}", ""] + lines


def main() -> None:
    output_dir = ensure_output_dir(ROOT / "docs" / "assets" / "report_assets")

    data_source = ROOT / "src" / "iot_multiclass" / "data.py"
    report_suite_source = ROOT / "src" / "iot_multiclass" / "report_suite.py"
    models_source = ROOT / "src" / "iot_multiclass" / "models.py"
    advanced_models_source = ROOT / "src" / "iot_multiclass" / "advanced_models.py"

    appendix_a1_lines = _read_lines(data_source, 38, 86)
    appendix_a1_numbered = [f"{38 + index:>4}  {line}" for index, line in enumerate(appendix_a1_lines)]
    save_text_image(
        appendix_a1_numbered,
        output_dir / "appendix_a1_data_loading.png",
        title="附录A.1 数据加载与按类抽样代码截图",
        figsize=(11.2, 8.2),
        style="code_card",
    )

    appendix_a2_lines = _read_numbered_ranges(
        report_suite_source,
        [(460, 462), (504, 526), (528, 552), (553, 583)],
        labels=[
            "[report_suite.py: 黑盒稳健实验总配置入口]",
            "[report_suite.py: XGBoost 基线与 Optuna 实验组]",
            "[report_suite.py: LightGBM 基线与 Optuna 实验组]",
            "[report_suite.py: 全量验证实验组]",
        ],
    )
    save_text_image(
        appendix_a2_lines,
        output_dir / "appendix_a2_suite_config.png",
        title="附录A.2 三层实验与候选模型配置代码截图",
        figsize=(11.4, 12.2),
        style="code_card",
    )

    appendix_a3_lines = (
        ["[models.py: XGBoost 基线构建]", ""]
        + _read_numbered_ranges(models_source, [(102, 123)])
        + ["", "[advanced_models.py: Optuna-XGBoost 参数搜索与重训练]", ""]
        + _read_numbered_ranges(
            advanced_models_source,
            [(463, 483), (495, 537)],
        )
    )
    save_text_image(
        appendix_a3_lines,
        output_dir / "appendix_a3_xgboost_core.png",
        title="附录A.3 XGBoost 基线与 Optuna 调参实现代码截图",
        figsize=(11.4, 12.0),
        style="code_card",
    )

    robust_15000_summary = ROOT / "outputs_blackwell_robust_15000_v4" / "report_suite_summary" / "robust_final_summary.csv"
    robust_50000_summary = ROOT / "outputs_blackwell_robust_50000_v2" / "report_suite_summary" / "robust_final_summary.csv"
    full_validation_summary = (
        ROOT / "outputs_blackwell_robust_15000_v4" / "validation_full_volume" / "results_summary.md"
    )

    save_text_image(
        _build_ranked_summary_lines(robust_15000_summary),
        output_dir / "appendix_b1_15000_summary.png",
        title="附录B.1 15000/类主实验最终汇总摘录",
        figsize=(11.2, 7.2),
        style="code_card",
    )
    save_text_image(
        _build_ranked_summary_lines(robust_50000_summary),
        output_dir / "appendix_b2_50000_summary.png",
        title="附录B.2 50000/类规模扩展实验最终汇总摘录",
        figsize=(11.2, 7.2),
        style="code_card",
    )
    save_text_image(
        _build_plain_excerpt(full_validation_summary, max_lines=17),
        output_dir / "appendix_b3_full_validation_summary.png",
        title="附录B.3 全量验证实验摘要摘录",
        figsize=(11.2, 7.0),
        style="code_card",
    )


if __name__ == "__main__":
    main()
