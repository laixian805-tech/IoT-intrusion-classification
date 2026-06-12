# Blackwell Robust 重评测结果快照

本文档记录当前终稿对应的实验快照。以下内容均以 rerun 后的新目录为准，不再引用旧版 `v3` 结果。

## 1 实验链路

当前终稿对应三组核心输出目录：

- `outputs_blackwell_robust_15000_v4`
- `outputs_blackwell_robust_50000_v2`
- `outputs_blackwell_followup_mlp_15000_v2`

实验环境为 `gpu_blackwell`。数据源为去重和清洗后的 `sampled_iotdataset`。三层实验的作用分别如下：`15000/类` 用于主比较，`50000/类` 用于规模扩展分析，2792319 条全量验证用于确认主实验结论在更强失衡分布下是否仍然成立。

`15000/类` 主实验集共 97386 条样本，类别分布如下：

| 类别 | 样本数 |
| --- | ---: |
| Benign | 14988 |
| Brute Force | 1307 |
| DDoS | 14687 |
| DoS | 14455 |
| Mirai | 14991 |
| Recon | 14981 |
| Spoofing | 14476 |
| Web-based | 7501 |

`50000/类` 规模扩展实验共 296684 条样本，类别分布如下：

| 类别 | 样本数 |
| --- | ---: |
| Benign | 49931 |
| Brute Force | 1307 |
| DDoS | 46750 |
| DoS | 45136 |
| Mirai | 49870 |
| Recon | 49864 |
| Spoofing | 46325 |
| Web-based | 7501 |

`15000/类` 与 `50000/类` 都不是严格的等样本均衡数据集，而是对多数类设置不同上限的比较方案。Brute Force 和 Web-based 在两组中都保留全部样本，因此两组差别主要来自多数类扩张幅度不同。两组设置的最大类与最小类样本比分别为 11.47 和 38.20，说明 `50000/类` 的类别失衡明显更强。

## 2 `15000/类` 主实验结果

来源：`outputs_blackwell_robust_15000_v4/baseline_robust/metrics_summary.csv`、`outputs_blackwell_robust_15000_v4/improvement_optuna_xgboost/metrics_summary.csv`、`outputs_blackwell_robust_15000_v4/improvement_optuna_lightgbm/metrics_summary.csv`

| 排名 | 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `xgboost_baseline` | 0.8074 | 0.7926 | 0.7394 | 0.7547 | 8.39 |
| 2 | `xgboost_optuna` | 0.8069 | 0.7937 | 0.7373 | 0.7531 | 105.66 |
| 3 | `lightgbm_optuna` | 0.8028 | 0.7534 | 0.7522 | 0.7503 | 834.48 |
| 4 | `random_forest` | 0.7992 | 0.7511 | 0.7429 | 0.7430 | 3.38 |
| 5 | `lightgbm` | 0.7967 | 0.7359 | 0.7544 | 0.7393 | 20.42 |
| 6 | `pytorch_mlp_log1p` | 0.7754 | 0.7812 | 0.6960 | 0.7125 | 24.93 |

这一轮重评测后，`15000/类` 的最优路线不再是旧稿中的 `Optuna-XGBoost`，而是 `xgboost_baseline`。不过前 3 名仍然全部来自提升树路线，主结论没有翻转。

## 3 `50000/类` 规模扩展结果

来源：`outputs_blackwell_robust_50000_v2/report_suite_summary/robust_final_summary.csv`

| 排名 | 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `xgboost_optuna` | 0.8339 | 0.8054 | 0.7079 | 0.7320 | 196.77 |
| 2 | `xgboost_baseline` | 0.8316 | 0.8141 | 0.7030 | 0.7283 | 9.15 |
| 3 | `lightgbm_log1p_baseline` | 0.8119 | 0.6987 | 0.7517 | 0.7048 | 25.54 |
| 4 | `lightgbm_optuna` | 0.7974 | 0.6881 | 0.7519 | 0.6849 | 351.31 |

与 `15000/类` 相比，最佳 Macro-F1 从 0.7547 下降到 0.7320，绝对降幅为 0.0227。下降最明显的是 `lightgbm_optuna`，其 Macro-F1 由 0.7503 下降到 0.6849。XGBoost 两条路线下降幅度较小，仍然保持前两名。

## 4 全量验证结果

来源：`outputs_blackwell_robust_15000_v4/validation_full_volume/metrics_summary.csv`

| 排名 | 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `xgboost_full` | 0.8479 | 0.8275 | 0.6720 | 0.7107 | 25.79 |
| 2 | `random_forest_full` | 0.7721 | 0.6669 | 0.7251 | 0.6776 | 251.94 |
| 3 | `pytorch_mlp_full_log1p` | 0.8334 | 0.6753 | 0.6024 | 0.6197 | 413.21 |

全量验证保持了与主实验一致的总体排序：XGBoost 仍然最优，Random Forest 次之，PyTorch MLP 最低。由此可以判断，主实验得到的模型家族结论在更接近原始分布的设置下仍然成立。

## 5 两组实验对比结论

来源：`outputs_blackwell_robust_50000_v2/report_suite_summary/scale_comparison_15000_vs_50000.md`

两组实验对比后，可以得到三点结论。第一，`15000/类` 更适合作为正文主比较设置，因为它在保留少数类难度的同时，将多数类规模控制在相对可比的范围内。第二，`50000/类` 更适合作为规模扩展验证，因为它明显加剧了类别失衡，更接近原始数据分布。第三，主结论没有翻盘，仍然是提升树路线整体优于 MLP，但局部排序已经变化，因此正文不能只换图而不改字。

两组实验并不是“谁更真实就用谁替代谁”的关系。`15000/类` 主要回答“在更可比的训练条件下，哪条模型路线整体更好”，`50000/类` 主要回答“当多数类继续扩张后，模型性能和误判模式会怎样变化”。这也是两组设置需要同时保留并分别说明的原因。

需要同步到正文的关键变化有两处。其一，`15000/类` 的最优模型已经变为 `xgboost_baseline`。其二，`50000/类` 的最优模型是 `xgboost_optuna`，而 `lightgbm_optuna` 在该设置下分数下降更明显。除这两处外，关于“类别失衡扩大导致少数类更易混淆”“XGBoost 在全量验证中仍保持最优”的主判断可以保留。

## 6 少数类与混淆观察

来源：`outputs_blackwell_robust_15000_v4/report_suite_summary/minority_class_diagnostics.csv`、`outputs_blackwell_robust_15000_v4/report_suite_summary/confusion_error_analysis.csv`

`15000/类` 主实验中，Brute Force、Web-based 和 Recon 仍然是最需要关注的三类。Brute Force 的最佳召回出现在 `lightgbm`，Web-based 的最佳召回同样出现在 `lightgbm`，而 Recon 的最佳 F1 出现在 `xgboost`。这说明 LightGBM 更倾向于提高少数类召回，但 XGBoost 在精度与召回之间保持了更稳定的平衡。

稳定出现的误判路径主要有三条：`Brute Force -> Recon / Benign / Web-based`、`Web-based -> Recon / Benign`、`Recon -> Benign / Web-based`。到了 `50000/类` 设置下，`xgboost_baseline` 的 `Web-based -> Recon` 由 385 增加到 662，`Brute Force -> Recon` 由 80 增加到 118，表明类别失衡扩大后，少数类更容易被压向相邻类别。

## 7 PyTorch MLP 补充实验

来源：`outputs_blackwell_followup_mlp_15000_v2/report_suite_summary/improvement_summary.csv`

| 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| `pytorch_mlp_ce_log1p` | 0.7662 | 0.7675 | 0.6845 | 0.7014 |
| `pytorch_mlp_focal_log1p` | 0.7611 | 0.7615 | 0.6783 | 0.6942 |
| `pytorch_mlp_ce` | 0.7419 | 0.7429 | 0.6587 | 0.6734 |
| `pytorch_mlp_focal_log1p_smote` | 0.7358 | 0.6814 | 0.7072 | 0.6722 |
| `pytorch_mlp_focal` | 0.7376 | 0.7386 | 0.6558 | 0.6706 |

补充实验的结论比较明确：在当前设置下，Focal Loss 没有带来 Macro-F1 提升。正文中保留 MLP 作为深度学习基线是必要的，但不需要把它写成主要竞争路线。

## 8 当前终稿引用文件

正文和图表当前应统一引用以下产物：

- `outputs_blackwell_robust_15000_v4/report_suite_summary/robust_final_summary.csv`
- `outputs_blackwell_robust_50000_v2/report_suite_summary/robust_final_summary.csv`
- `outputs_blackwell_robust_15000_v4/validation_full_volume/metrics_summary.csv`
- `outputs_blackwell_robust_15000_v4/report_suite_summary/minority_class_diagnostics.csv`
- `outputs_blackwell_robust_15000_v4/report_suite_summary/confusion_error_analysis.csv`
- `outputs_blackwell_robust_50000_v2/report_suite_summary/scale_comparison_15000_vs_50000.md`
- `docs/assets/report_figures/figure1_class_distribution.png`
- `docs/assets/report_figures/figure2_confusion_comparison.png`
- `docs/assets/report_figures/figure3_scale_comparison.png`
- `docs/assets/report_figures/figure4_xgboost_feature_importance.png`
- `docs/assets/report_figures/figure5_mlp_loss_comparison.png`
