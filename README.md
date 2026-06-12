# 基于机器学习的物联网入侵检测多分类研究

本项目围绕 `sampled_iotdataset` 构建 8 类物联网流量多分类实验链路，并同步维护论文终稿、结果快照和论文图表。当前终稿对应的主实验环境为 `gpu_blackwell`。

## 当前终稿依据

当前文稿和图表统一基于以下目录：

- `outputs_blackwell_robust_15000_v4`
- `outputs_blackwell_robust_50000_v2`
- `outputs_blackwell_followup_mlp_15000_v2`
- `docs/report_final.md`
- `docs/report_results_snapshot.md`

当前正文主结果来源如下：

- `15000/类` 主实验：`outputs_blackwell_robust_15000_v4/report_suite_summary/robust_final_summary.csv`
- `50000/类` 规模扩展：`outputs_blackwell_robust_50000_v2/report_suite_summary/robust_final_summary.csv`
- 全量验证：`outputs_blackwell_robust_15000_v4/validation_full_volume/metrics_summary.csv`

## 环境要求

- Python `3.11+`
- 推荐系统：Windows
- 推荐环境：`gpu_blackwell`
- 主要依赖：`pandas`、`scikit-learn`、`imbalanced-learn`、`matplotlib`、`seaborn`、`pytest`
- 提升树依赖：`xgboost`、`lightgbm`

安装示例：

```bash
python -m pip install pandas scikit-learn imbalanced-learn matplotlib seaborn pytest
python -m pip install xgboost lightgbm
```

## 数据说明

课程数据目录位于：

```text
2026期末试题一\期末试卷-数据集\sampled_iotdataset
```

当前论文主线不再使用历史 `12000` 条子集作为最终依据。终稿统一采用以下三层实验：

- `15000/类` 主实验
- `50000/类` 规模扩展实验
- `2792319` 条全量验证

## 复现实验命令

### 1. 重跑 `15000/类` 主实验

```bash
conda activate gpu_blackwell
python scripts/run_report_suite.py ^
  --dataset-path "2026期末试题一\期末试卷-数据集\sampled_iotdataset" ^
  --output-root outputs_blackwell_robust_15000_v4 ^
  --suite-profile blackwell_robust ^
  --per-class-limit 15000 ^
  --group-name "周一7-8节第四组"
```

### 2. 重跑 `50000/类` 规模扩展实验

```bash
conda activate gpu_blackwell
python scripts/run_report_suite.py ^
  --dataset-path "2026期末试题一\期末试卷-数据集\sampled_iotdataset" ^
  --output-root outputs_blackwell_robust_50000_v2 ^
  --suite-profile blackwell_robust ^
  --per-class-limit 50000 ^
  --group-name "周一7-8节第四组"
```

### 3. 仅重跑 PyTorch MLP 补充实验

```bash
conda activate gpu_blackwell
python scripts/run_report_suite.py ^
  --dataset-path "2026期末试题一\期末试卷-数据集\sampled_iotdataset" ^
  --output-root outputs_blackwell_followup_mlp_15000_v2 ^
  --suite-profile blackwell_advanced ^
  --per-class-limit 15000 ^
  --include-suites improvement_pytorch_focal ^
  --group-name "周一7-8节第四组"
```

## 生成终稿诊断与图表

### 1. 生成诊断文件

```bash
python scripts/build_report_diagnostics.py ^
  --robust-15000-dir outputs_blackwell_robust_15000_v4 ^
  --robust-50000-dir outputs_blackwell_robust_50000_v2 ^
  --followup-dir outputs_blackwell_followup_mlp_15000_v2
```

### 2. 生成正文主图

```bash
python scripts/build_publication_figures.py ^
  --robust-15000-dir outputs_blackwell_robust_15000_v4 ^
  --robust-50000-dir outputs_blackwell_robust_50000_v2 ^
  --followup-dir outputs_blackwell_followup_mlp_15000_v2 ^
  --output-dir docs/assets/report_figures
```

### 3. 生成附录代码截图

```bash
python scripts/generate_report_assets.py
```

## 文档说明

- `docs/report_final.md`：当前终稿
- `docs/report_results_snapshot.md`：当前结果快照与重评测结论
- `docs/report_draft.md`：历史草稿说明，不再作为提交依据
- `docs/assets/report_figures/`：正文主图
- `docs/assets/report_assets/`：附录代码截图

## 验证命令

```bash
pytest tests/test_report_diagnostics.py tests/test_publication_figures.py tests/test_report_suite.py -q
```
