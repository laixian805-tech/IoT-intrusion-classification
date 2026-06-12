from __future__ import annotations

import re
from pathlib import Path


def test_report_final_uses_sequential_figure_numbers_and_required_captions() -> None:
    report_path = Path(__file__).resolve().parents[1] / "docs" / "report_final.md"
    content = report_path.read_text(encoding="utf-8")

    figure_numbers = re.findall(r"^图\s+(\d+)\s+", content, flags=re.MULTILINE)
    assert figure_numbers[:5] == ["1", "2", "3", "4", "5"]
    assert content.count('{custom-style="caption"}') >= 11

    assert "表 6 参数与策略影响对比" in content
    assert "表 7 PyTorch MLP 补充实验结果" in content


def test_report_final_includes_revised_summary_and_scale_analysis_wording() -> None:
    report_path = Path(__file__).resolve().parents[1] / "docs" / "report_final.md"
    content = report_path.read_text(encoding="utf-8")

    assert "三层实验表明" in content
    assert "在四组模型中排名末位" in content
