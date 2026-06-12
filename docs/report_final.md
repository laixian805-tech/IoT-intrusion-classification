# 基于机器学习的物联网入侵检测多分类研究

**组别：** 周一7-8节第四组

## 摘要

随着物联网设备在家庭、校园、工业和城市基础设施中的广泛部署，网络攻击面持续扩大，如何从大规模网络流量中识别异常行为已成为网络安全研究中的重要问题。本文以 CIC IoT Dataset 2023 抽样数据为基础，构建面向 8 类物联网流量的多分类实验流程，并分析类别不平衡、数据规模变化与模型选择对分类结果的影响。实验在 `gpu_blackwell` 环境下开展。首先基于去重后的 `sampled_iotdataset` 构建 `15000/类` 主实验集，共 97386 条样本，用于比较 Random Forest、XGBoost、LightGBM 和 PyTorch MLP；随后构建 `50000/类` 规模扩展实验集，共 296684 条样本，用于观察分布进一步失衡后的性能变化；最后在 2792319 条去重全量数据上进行验证。结果显示，在 `15000/类` 设置下，`xgboost_baseline` 取得最高 Macro-F1（0.7547），`xgboost_optuna` 和 `lightgbm_optuna` 分别达到 0.7531 和 0.7503；当数据扩展到 `50000/类` 时，最佳 Macro-F1 降至 0.7320，少数类误判进一步增加；在 2792319 条全量验证中，XGBoost 仍保持最高 Macro-F1（0.7107）。整体结果表明，提升树模型在结构化流量特征上的表现更稳定；随着类别失衡加剧，Brute Force 与 Web-based 更容易与 Recon 和 Benign 发生混淆。三层实验表明，提升树模型在 `15000/类` 主实验、`50000/类` 规模扩展实验和全量验证中整体均优于 MLP；当类别失衡进一步加剧时，性能下降主要集中在 Brute Force 与 Web-based 等少数类上。

**关键词：** 物联网安全；入侵检测；多分类；类别不平衡；XGBoost；Macro-F1

## 1 引言

物联网环境由大量异构设备、传感器和边缘节点组成，这些设备通常长期在线、资源受限、更新频率较低，因此容易成为攻击者的目标。常见的拒绝服务攻击、欺骗攻击、僵尸网络攻击和扫描攻击不仅会造成设备性能下降，还可能影响整个网络系统的稳定运行。在这种背景下，基于网络流量的入侵检测方法成为保障物联网安全的重要技术路径[1,7]。

传统基于规则或签名匹配的检测方法虽然在已知攻击场景下具有较高准确率，但在面对复杂、多变且规模庞大的 IoT 流量时，往往难以及时适应新的攻击模式。相比之下，机器学习方法能够从流量统计特征中自动学习不同攻击类型之间的差异，在多类别攻击识别任务中具有较强潜力[5]。然而，IoT 入侵检测仍面临三个突出问题。其一，任务并非简单的二分类，而是正常流量与多种攻击流量并存的多分类问题；其二，各类别样本分布明显不均衡，少数类容易被多数类掩盖；其三，不同攻击之间可能共享相似的统计行为模式，导致类间混淆明显。

基于上述问题，本文围绕 `coarse_label` 的 8 类分类任务构建实验流程，重点考察三个方面。第一，在相对可比的主实验设置下，不同模型的综合性能差异如何。第二，当训练数据规模扩大且分布更接近原始失衡状态时，模型排序是否保持稳定。第三，Brute Force、Web-based 与 Recon 等类别的误判主要表现为何，误判是否会随类别失衡扩大而进一步加重。

本文主要完成了以下工作。首先，基于去重后的 CIC IoT Dataset 2023 抽样数据构建面向 `coarse_label` 的 8 类多分类任务，并设置 `15000/类` 主实验、`50000/类` 规模扩展实验和 2792319 条全量验证三层实验。其次，比较 Random Forest、XGBoost、LightGBM 和 PyTorch MLP 等代表性模型，并对 XGBoost 与 LightGBM 进一步引入 Optuna 超参数搜索，同时补充标准化、类别权重、树深、SMOTE 和 PCA 等设置的对比。最后，结合分类报告、混淆矩阵和特征重要性结果，对少数类误判和模型可解释性进行分析。

## 2 相关工作

物联网入侵检测研究通常可以分为基于规则的方法、传统机器学习方法和深度学习方法三类。基于规则的方法依赖人工定义攻击特征，对已知威胁识别较快，但扩展性有限。传统机器学习方法通常使用随机森林、支持向量机、逻辑回归、决策树和提升树等模型，对结构化网络流量特征具有较好的适应性，且训练和部署成本相对可控，因此在工程场景中应用较多[2,3,8]。深度学习方法进一步利用多层网络挖掘复杂特征模式，在大规模数据集上可能获得更强性能，但其训练成本、调参难度和可解释性问题也更突出[5]。

近年来，随着 IoT 流量数据集规模增加，研究者越来越重视类别不平衡和模型可解释性问题。多项研究指出，在攻击检测任务中若仅报告 Accuracy，往往会高估模型对少数类的真实识别能力，因此需要结合 Macro-F1、每类 Recall 和混淆矩阵进行更全面评估[6]。与此同时，特征重要性分析和 SHAP 分析等解释方法也被广泛用于说明模型决策依据，以增强检测系统的可信度[4]。

现有研究已经证明机器学习方法在 IoT 入侵检测中的有效性，但在不平衡多分类条件下，不同模型与不同训练设置之间的适用性差异仍需要通过结构化对比实验加以说明。本文的分析围绕这一问题展开。

## 3 数据集与任务定义

本文使用的数据集来源于 `sampled_iotdataset`，其原始来源为 CIC IoT Dataset 2023[1]。该数据集覆盖真实物联网环境中的正常流量与多种攻击流量，包含丰富的统计型网络特征，适合用于多分类入侵检测研究。数据目录已经对原始大规模数据进行了预抽样，并按攻击类型存放为多个 CSV 文件。

本研究以 `coarse_label` 为分类目标，将所有样本归纳为 8 个粗粒度类别：Benign、DDoS、DoS、Recon、Web-based、Brute Force、Spoofing 和 Mirai。其中，Benign 表示正常通信；DDoS 和 DoS 分别表示分布式拒绝服务和拒绝服务攻击；Recon 表示扫描与侦察类攻击；Web-based 包含 SQL 注入、XSS、命令注入等 Web 类攻击；Brute Force 表示暴力破解；Spoofing 表示欺骗类攻击；Mirai 表示典型僵尸网络攻击。

实验数据在去重和异常值清理后共包含 2792319 条样本，类别分布高度不均衡，其中 DDoS 占比最高，Brute Force 和 Web-based 明显偏少。基于这一分布，本文设置了三层实验。第一层为 `15000/类` 主实验：对大类进行上限裁剪，对样本本身不足上限的类别保留全部样本，最终得到 97386 条样本，其中 Benign 为 14988 条、DDoS 为 14687 条、DoS 为 14455 条、Mirai 为 14991 条、Recon 为 14981 条、Spoofing 为 14476 条、Web-based 为 7501 条、Brute Force 为 1307 条。第二层为 `50000/类` 规模扩展实验：在同一数据源上将多数类扩展到约 4.5 万至 5 万条，而 Brute Force 与 Web-based 仍分别受限于 1307 条和 7501 条，总量增至 296684 条。第三层为 2792319 条全量验证：保留 Random Forest、XGBoost 与 PyTorch MLP 三个代表模型，用于考察主实验中的模型排序在更强失衡分布下是否保持一致。

`15000/类` 与 `50000/类` 都不是严格的等样本均衡数据集，而是对多数类设置不同上限的比较方案。对于样本数本就低于上限的类别，如 Brute Force 和 Web-based，两组实验均保留全部样本。因此，两组设置的差别不在于是否完全平衡，而在于多数类被放开到什么程度。`15000/类` 用于减弱多数类对模型比较的主导效应，使不同路线的横向比较更稳定；`50000/类` 则在不直接进入全量训练的前提下，恢复更多原始分布特征，用于观察类别失衡加剧后的性能变化。

在这三层设置中，`15000/类` 适合承担主比较任务；`50000/类` 和全量验证逐步恢复原始分布，用于观察类别失衡加剧后的性能变化。图1给出了 `15000/类` 主实验集的类别分布。经上限裁剪后，Brute Force 与 Web-based 仍明显少于其他类别，因此本文仍以 Macro-F1 与每类 Recall 作为主要评价指标。

![](assets/report_figures/figure1_class_distribution.png)

::: {custom-style="caption"}
图 1 数据集类别分布
:::

## 4 数据预处理

数据预处理是保证模型性能和实验公平性的基础步骤。首先，本文将多个 CSV 文件合并为统一数据表，并删除重复样本，避免模型在训练阶段受到重复记录干扰。其次，在特征处理阶段，先将所有特征列转为数值型；对于无法直接转换的值，统一置为缺失；随后将 `inf` 与 `-inf` 转换为缺失值，并使用各列中位数进行填补。本文并未引入额外的复杂异常点检测算法，因此异常值处理主要对应数值化转换、异常无穷值转为缺失值以及中位数填补三个步骤。

在标签处理方面，本文保留 `fine_label` 用于说明原始细粒度攻击类型，但所有监督学习任务均以 `coarse_label` 作为最终目标标签，并通过标签编码转换为模型可接受的整数标签。

在特征缩放方面，本文采取差异化策略。对于 Logistic Regression 和 MLP 等对特征尺度较为敏感的模型，在模型管道中加入标准化步骤；对于 Decision Tree、Random Forest 和梯度提升树等树模型，则不强制使用标准化，因为树模型主要依赖阈值分裂，受特征量纲影响较小。

在数据划分方面，本文统一采用测试集比例 0.2、随机种子 42 和分层抽样方式划分训练集与测试集，以保证各类别在训练集和测试集中的比例基本一致，避免少数类在测试阶段样本不足导致评估偏差。

## 5 模型与实验设置

为了比较不同类型模型在 IoT 多分类任务中的适用性，本文在 `gpu_blackwell` 环境中选择了四类代表性模型作为核心比较对象：Random Forest、XGBoost、LightGBM 和 PyTorch MLP。其中，Random Forest 代表经典集成树模型；XGBoost 与 LightGBM 代表两种主流提升树框架；PyTorch MLP 代表结构化表格数据上的基础深度学习路线。

实验流程分为三层。第一层是 `15000/类` 主实验，对四类模型进行统一比较，并进一步对 XGBoost 与 LightGBM 引入 Optuna 搜索。这一层的目的不是构造完全均衡的数据，而是在保留少数类识别难度的同时，控制多数类规模，使不同模型处于更可比的训练条件下。第二层是 `50000/类` 规模扩展实验，用于分析当多数类显著增大、分布更接近原始失衡状态时，模型排序和少数类性能是否稳定。第三层是 2792319 条全量验证，仅保留 Random Forest、XGBoost 与 PyTorch MLP 三个代表模型，以确认主实验结论在更接近真实分布的设置下是否仍然成立。

在特征处理上，树模型直接使用清洗后的原始统计特征；PyTorch MLP 则结合 `log1p_selected` 长尾变换，对 `Tot sum`、`Tot size`、`AVG`、`Max`、`Min`、`Std`、`IAT`、`Rate`、`Variance` 和 `Time_To_Live` 等长尾连续特征进行对数压缩，以减弱量纲跨度对优化过程的干扰。所有实验统一采用分层训练/测试划分，测试集比例为 0.2，随机种子为 42，并输出 Accuracy、Macro-Precision、Macro-Recall、Macro-F1、分类报告、混淆矩阵和预测文件。考虑到任务存在显著类别不平衡，本文始终将 Macro-F1 作为主指标，并将 Brute Force、Web-based 与 Recon 的分类结果作为重点分析对象。

### 5.1 Optuna 搜索空间

为保证调参过程可复现，本文对 XGBoost 与 LightGBM 采用相同的 TPE 搜索器，并限制为 15 次试验。下表列出关键搜索空间及 `15000/类` 重评测中的最优参数。

::: {custom-style="caption"}
表 1 XGBoost Optuna 搜索空间与最优参数
:::

| XGBoost 参数 | 搜索范围 | 最优值 |
| --- | --- | ---: |
| `n_estimators` | `[150, 350]` | 151 |
| `max_depth` | `[4, 10]` | 9 |
| `learning_rate` | `[0.03, 0.20]` | 0.1147 |
| `subsample` | `[0.7, 1.0]` | 0.9187 |
| `colsample_bytree` | `[0.7, 1.0]` | 0.9314 |
| `min_child_weight` | `[1.0, 8.0]` | 1.5183 |
| `reg_alpha` | `[1e-4, 1.0]` | 0.0027 |
| `reg_lambda` | `[0.5, 5.0]` | 0.6529 |

::: {custom-style="caption"}
表 2 LightGBM Optuna 搜索空间与最优参数
:::

| LightGBM 参数 | 搜索范围 | 最优值 |
| --- | --- | ---: |
| `n_estimators` | `[150, 400]` | 400 |
| `learning_rate` | `[0.02, 0.15]` | 0.0564 |
| `max_depth` | `[4, 12]` | 12 |
| `num_leaves` | `[16, 96]` | 96 |
| `min_child_samples` | `[10, 80]` | 50 |
| `subsample` | `[0.7, 1.0]` | 0.9308 |
| `colsample_bytree` | `[0.7, 1.0]` | 0.7725 |
| `reg_alpha` | `[1e-4, 1.0]` | 0.0134 |
| `reg_lambda` | `[0.5, 5.0]` | 2.4674 |

## 6 主实验结果

`15000/类` 主实验的核心结果见表 3。按 Macro-F1 排序，`xgboost_baseline` 取得最高值 0.7547，`xgboost_optuna` 为 0.7531，`lightgbm_optuna` 为 0.7503。Random Forest 的 Macro-F1 为 0.7430，`lightgbm_log1p_baseline` 为 0.7407，PyTorch MLP 为 0.7125。

::: {custom-style="caption"}
表 3 `15000/类` 主实验结果
:::

| 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| xgboost_baseline | 0.8074 | 0.7926 | 0.7394 | 0.7547 | 8.39 |
| xgboost_optuna | 0.8069 | 0.7937 | 0.7373 | 0.7531 | 105.66 |
| lightgbm_optuna | 0.8028 | 0.7534 | 0.7522 | 0.7503 | 834.48 |
| random_forest | 0.7992 | 0.7511 | 0.7429 | 0.7430 | 3.38 |
| lightgbm_log1p_baseline | 0.7982 | 0.7372 | 0.7558 | 0.7407 | 20.71 |
| pytorch_mlp_log1p | 0.7754 | 0.7812 | 0.6960 | 0.7125 | 24.93 |

在 `15000/类` 设置下，提升树模型整体优于 MLP。XGBoost 在 Accuracy 与 Macro-F1 两项指标上均处于前列，其中基线版本达到本轮主实验最高分。LightGBM 的 Macro-Recall 高于 XGBoost，反映出它在少数类召回上更积极，但 Precision 下降也更明显。Random Forest 的综合指标略低于两类提升树，但训练时间最短。相比之下，PyTorch MLP 在当前结构化流量特征条件下未达到树模型的整体水平。

## 7 参数与策略影响分析

本节给出前期轻量子集上的参数与策略对比结果，用于比较标准化、类别权重、树深、特征压缩和重采样等设置对分类性能的影响，并为后续主实验中的预处理与建模选择提供依据。

::: {custom-style="caption"}
表 6 参数与策略影响对比
:::

| 试验组 | 代表性对比 | Macro-F1 | 主要结论 |
| --- | --- | ---: | --- |
| 标准化 | `logistic_regression_scaled` vs `logistic_regression_no_scaler` | 0.6287 vs 0.3064 | 标准化对线性模型是必要条件 |
| 标准化 | `mlp_scaled` vs `mlp_no_scaler` | 0.6778 vs 0.3954 | 标准化对 MLP 同样关键 |
| 类别权重 | `random_forest_balanced` vs `random_forest_unweighted` | 0.7455 vs 0.7490 | 类别权重可改善少数类召回，但未必提升总分 |
| 树深设置 | `decision_tree_depth_8/12/16` | 0.6500 / 0.6802 / 0.6870 | 深度增加可提升单树表达能力 |
| 重采样 | `rf_raw_none` / `rf_raw_smote` / `rf_pca_none` | 0.7490 / 0.7470 / 0.6750 | SMOTE 有助于少数类，PCA 会削弱树模型边界 |

从这些对比中可以得到三点结论。第一，标准化对 Logistic Regression 和 MLP 均有明显影响，未标准化时两者的 Macro-F1 均显著下降，说明这类模型对输入尺度较为敏感。第二，类别权重与 SMOTE 可以改善部分少数类的召回，但并不稳定对应更高的总体 Macro-F1，更接近于召回导向的调节手段。第三，树深与特征压缩会直接影响树模型的分类边界；例如，早期快速实验中 `xgboost_raw_none` 的 Macro-F1 为 0.7458，而 `xgboost_tree_top_k_smote` 下降到 0.7258，表明树模型并不一定从特征压缩和重采样中获益。基于这些观察，后续主实验保留了原始统计特征与树提升路线，并将标准化主要用于对尺度敏感的模型。

## 8 规模扩展与全量验证

为观察主实验结果在更失衡分布下的变化，本文进一步运行了 `50000/类` 规模扩展实验和 2792319 条全量验证。`50000/类` 并不是对 `15000/类` 的简单替代，而是在少数类样本上限不变的情况下继续放开多数类，用来考察分布变化对结果的影响。`50000/类` 的主要结果见表 4。与 `15000/类` 不同，`50000/类` 的最大类已扩张到约 5 万条，但 Brute Force 仍只有 1307 条，Web-based 仍只有 7501 条，因此该设置更接近原始失衡分布。

::: {custom-style="caption"}
表 4 `50000/类` 规模扩展实验结果
:::

| 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| xgboost_optuna | 0.8339 | 0.8054 | 0.7079 | 0.7320 | 196.77 |
| xgboost_baseline | 0.8316 | 0.8141 | 0.7030 | 0.7283 | 9.15 |
| lightgbm_log1p_baseline | 0.8119 | 0.6987 | 0.7517 | 0.7048 | 25.54 |
| lightgbm_optuna | 0.7974 | 0.6881 | 0.7519 | 0.6849 | 351.31 |

从 `15000/类` 扩展到 `50000/类` 后，最佳 Macro-F1 由 0.7547 下降到 0.7320。两种设置间同时发生的变化是类别失衡进一步扩大：在 `15000/类` 下，最大类与最小类的样本比约为 11.47；在 `50000/类` 下，这一比值扩大到 38.20，而 Brute Force 与 Web-based 的支持样本并未同步增加。结合 `xgboost_baseline` 的混淆结果可以看到，`Web-based -> Recon` 的误判数由 385 增加到 662，`Brute Force -> Recon` 的误判数由 80 增加到 118，说明多数类扩张后，少数类更容易被推向相邻类别。模型内部排序也出现了变化：`lightgbm_optuna` 在 `15000/类` 中排名第 3（Macro-F1=0.7503），在 `50000/类` 中 Macro-F1 降至 0.6849，在四组模型中排名末位。由此可见，`50000/类` 不仅放大了类别失衡，也更清楚地反映了不同模型对分布变化的敏感程度。图2汇总了主要模型家族在不同数据规模下的 Macro-F1 变化。

![](assets/report_figures/figure3_scale_comparison.png)

::: {custom-style="caption"}
图 2 不同数据规模下的 Macro-F1 变化
:::

全量验证结果见表 5。尽管整体分布更加失衡，XGBoost 仍保持最高 Macro-F1（0.7107），Random Forest 为 0.6776，PyTorch MLP 为 0.6197。与主实验相比，少数类相关指标继续下降，但模型排序保持基本一致。

::: {custom-style="caption"}
表 5 全量验证结果
:::

| 模型变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | 训练时间/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| xgboost_full | 0.8479 | 0.8275 | 0.6720 | 0.7107 | 25.79 |
| random_forest_full | 0.7721 | 0.6669 | 0.7251 | 0.6776 | 251.94 |
| pytorch_mlp_full_log1p | 0.8334 | 0.6753 | 0.6024 | 0.6197 | 413.21 |

综上，`15000/类` 更适合作为模型主比较依据，因为它在保留少数类识别难度的同时减弱了多数类规模差异；`50000/类` 更适合用于观察更强失衡分布下的性能变化，不宜直接替代 `15000/类` 作为主结果；全量验证则用于确认主实验结论在更接近真实分布的条件下是否仍能保持。

## 9 混淆矩阵与误分类原因分析

在多分类任务中，单独给出 Accuracy 容易掩盖不同类别之间的识别差异，因此下文结合分类报告和混淆矩阵分析误分类模式。图3给出了两条提升树路线的归一化混淆矩阵。相较于 XGBoost，LightGBM 在 Brute Force 和 Web-based 上更倾向于给出正类预测，因此召回率更高，但同时引入了更多来自 Benign、Recon 和 Spoofing 的误报。

![](../outputs_blackwell_robust_15000_v4/improvement_optuna_xgboost/xgboost_optuna_confusion_matrix.png)

![](../outputs_blackwell_robust_15000_v4/improvement_optuna_lightgbm/lightgbm_optuna_confusion_matrix.png)

::: {custom-style="caption"}
图 3 主实验混淆矩阵比较（按行归一化）
:::

结合分类报告可以看到三种稳定模式。第一，Brute Force 最容易被错分为 Recon、Benign 和 Web-based。在 `15000/类` 设置下，`xgboost_optuna` 的 Brute Force Recall 为 0.3359，而 `lightgbm_optuna` 为 0.4275；到了 `50000/类`，`lightgbm_optuna` 的 Brute Force Recall 进一步升至 0.5573，但 Precision 仅剩 0.0890。第二，Web-based 主要被错分为 Recon 与 Benign。`15000/类` 下 `lightgbm_optuna` 的 Web-based Recall 为 0.6740，高于 `xgboost_optuna` 的 0.5480；但在 `50000/类` 下，LightGBM 的 Precision 下降更加明显。第三，Recon 会与 Benign 和 Web-based 形成双向混淆，这反映出统计特征在扫描行为、轻量交互行为和正常流量之间仍存在边界重叠。

这些现象表明，类别失衡与类别相似性共同影响了少数类的识别效果。随着多数类进一步扩张，少数类更容易被错分到 Recon 与 Benign，因此 `50000/类` 设置下的分数下降与这一分布变化相一致。

## 10 特征重要性与可解释性分析

为了进一步理解提升树模型的决策依据，本文对 `xgboost_optuna` 的特征重要性进行了分析。结果显示，排名靠前的特征包括 `Number`、`Protocol Type`、`Tot size`、`AVG`、`Tot sum`、`syn_count`、`Min`、`fin_count`、`SSH`、`HTTPS`、`fin_flag_number` 和 `Max`。

![](assets/report_figures/figure4_xgboost_feature_importance.png)

::: {custom-style="caption"}
图 4 Optuna-XGBoost 特征重要性（Top 12）
:::

这些特征具有较明确的网络语义。`Protocol Type`、`SSH` 和 `HTTPS` 等协议相关特征反映了连接类型与上层通信习惯，是区分正常通信与特定攻击流量的重要依据；`Number`、`Tot size`、`Tot sum`、`AVG`、`Min` 和 `Max` 等统计量反映了流量总量、数据包规模和包分布特征，对识别 DDoS、DoS 和部分 Mirai 行为较为关键；`fin_count`、`syn_count` 与 `fin_flag_number` 等连接标志统计则有助于刻画连接建立和结束模式，对侦察、暴力破解和部分 Web 攻击具有补充作用。

这些结果表明，协议类型、包数量、总流量和连接标志等特征共同构成了区分类别的重要统计依据。这一特征重要性结果与树模型在本实验中的较好综合性能相一致。

## 11 深度学习基线补充结果

为比较深度学习基线，本文保留了 `15000/类` 主实验中的 `pytorch_mlp_log1p`，并进一步补充了交叉熵损失与 Focal Loss 的对照实验。主实验中的 `pytorch_mlp_log1p` Macro-F1 为 0.7125。补充实验固定三层全连接结构和 `log1p_selected` 变换，并将训练轮数控制为 6 个 epoch；在该设置下，`pytorch_mlp_ce_log1p` 的 Macro-F1 为 0.7014，`pytorch_mlp_focal_log1p` 为 0.6942。全量验证中，PyTorch MLP 的 Macro-F1 进一步下降到 0.6197。

::: {custom-style="caption"}
表 7 PyTorch MLP 补充实验结果
:::

| 变体 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| pytorch_mlp_log1p | 0.7754 | 0.7812 | 0.6960 | 0.7125 |
| pytorch_mlp_ce_log1p | 0.7662 | 0.7675 | 0.6845 | 0.7014 |
| pytorch_mlp_focal_log1p | 0.7611 | 0.7615 | 0.6783 | 0.6942 |
| pytorch_mlp_full_log1p | 0.8334 | 0.6753 | 0.6024 | 0.6197 |

结果显示，长尾特征变换有助于 MLP 获得可用的基线表现，但在本实验设置下，Focal Loss 并未带来 Macro-F1 提升。从当前结果看，单独替换损失函数对 Brute Force、Web-based 与 Recon 之间的混淆改善有限。图5给出了交叉熵损失与 Focal Loss 的训练损失对比，两条曲线都在前几个 epoch 内快速下降，随后趋于平稳。

![](assets/report_figures/figure5_mlp_loss_comparison.png)

::: {custom-style="caption"}
图 5 PyTorch MLP 训练损失对比
:::

## 12 结论与展望

本文基于 CICIoT2023 抽样数据构建了 8 类物联网流量多分类任务，并围绕类别不平衡、模型比较、规模扩展验证和模型可解释性开展了实验研究。在 `15000/类` 主实验中，XGBoost 路线取得了最高的整体分数，其中 `xgboost_baseline` 的 Macro-F1 为 0.7547，`xgboost_optuna` 与 `lightgbm_optuna` 分别为 0.7531 和 0.7503。Random Forest 指标较为稳定且训练成本最低，PyTorch MLP 作为深度学习基线低于几种树模型。

当设置从 `15000/类` 扩展到 `50000/类` 后，最佳 Macro-F1 下降到 0.7320。这一变化与类别失衡同步扩大同时出现：多数类样本显著增加，而 Brute Force 与 Web-based 的样本上限没有变化。混淆分析表明，Web-based 和 Brute Force 向 Recon、Benign 的误判在更失衡设置下进一步增加，LightGBM 路线的下降也更明显。全量验证中，XGBoost 仍保持最高 Macro-F1（0.7107），说明主实验中的模型排序在更接近原始分布的条件下基本保持稳定。

本文也存在一定局限。首先，训练数据仍来自预抽样目录，而未对原始完整数据进行完全重建。其次，当前工作主要聚焦于传统树模型与基础深度学习模型，尚未进一步引入 Stacking、FT-Transformer 或更复杂的类平衡训练策略。后续工作可以从两个方向继续展开：一是针对 Brute Force 与 Web-based 等少数类引入更细粒度的代价敏感学习或类别平衡损失；二是继续探索模型融合与更高阶的表格深度学习结构。

## 13 参考文献

[1] Neto E C P, Dadkhah S, Ferreira R, Zohourian A, Lu R, Ghorbani A A. CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment[J]. Sensors, 2023, 23(13): 5941. DOI: 10.3390/s23135941.

[2] Breiman L. Random Forests[J]. Machine Learning, 2001, 45(1): 5-32.

[3] Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. San Francisco, CA, USA, 2016: 785-794. DOI: 10.1145/2939672.2939785.

[4] Lundberg S M, Lee S-I. A Unified Approach to Interpreting Model Predictions[C]//Advances in Neural Information Processing Systems 30. Long Beach, CA, USA, 2017.

[5] Becerra-Suarez F L, Tuesta-Monteza V A, Mejia-Cabrera H I, Arcila-Diaz J. Performance Evaluation of Deep Learning Models for Classifying Cybersecurity Attacks in IoT Networks[J]. Informatics, 2024, 11(2): 32. DOI: 10.3390/informatics11020032.

[6] Polak P B, Prusa J D, Khoshgoftaar T M. Low-shot Learning and Class Imbalance: A Survey[J]. Journal of Big Data, 2024, 11: 1. DOI: 10.1186/s40537-023-00851-z.

[7] Ring M, Wunderlich S, Scheuring D, Landes D, Hotho A. A Survey of Network-based Intrusion Detection Data Sets[J]. Computers & Security, 2019, 86: 147-167. DOI: 10.1016/j.cose.2019.06.005.

[8] Quinlan J R. C4.5: Programs for Machine Learning[M]. San Mateo: Morgan Kaufmann, 1993.

## 附录A：核心代码说明

### A.1 数据加载与按类抽样

![附录A.1 数据加载与按类抽样代码截图](assets/微信图片_2026-06-09_193134_520.png)

这段代码负责加载单个 CSV 文件或递归加载整个数据集目录，并在目录模式下支持按类别限额抽样。`15000/类` 主实验、`50000/类` 规模扩展实验以及全量验证均复用了这一数据加载链路，因此不同规模实验共享相同的数据清洗与抽样逻辑。

### A.2 三层实验与候选模型配置

![附录A.2 三层实验与候选模型配置代码截图（上半部分）](assets/微信图片_2026-06-09_193123_112.png)

![附录A.2 三层实验与候选模型配置代码截图（下半部分）](assets/微信图片_2026-06-09_193110_069.png)

这段代码对应本文三层实验的总控配置。代码中分别定义了 `baseline_robust`、`improvement_optuna_xgboost`、`improvement_optuna_lightgbm` 和 `validation_full_volume` 四组实验规格，用于组织 `15000/类` 主实验、`50000/类` 规模扩展实验以及全量验证。不同模型路线在这一层被统一纳入相同的数据划分与输出流程，因此该部分代码比单独的特征变换更能反映正文主结果的实验设计基础。

### A.3 XGBoost 基线与 Optuna 调参实现

![附录A.3 XGBoost 基线实现代码截图](assets/微信图片_2026-06-09_193057_980.png)

![附录A.3 Optuna-XGBoost 调参实现代码截图](assets/微信图片_2026-06-09_192839_542.png)

这部分代码直接对应本文得分最高的模型路线。其一，`models.py` 中的 XGBoost 基线构造逻辑定义了 `xgboost_baseline` 使用的主要参数，包括树深、学习率、子采样率和运行设备选项；其二，`advanced_models.py` 中的 `OptunaXGBoostClassifier` 实现了验证集划分、TPE 搜索、以 Macro-F1 为目标的参数评估，以及最优参数回填后的全量重训练。正文中关于 `xgboost_baseline` 与 `xgboost_optuna` 的结果比较，主要依赖这一组实现。

## 附录B：三层实验关键输出摘录

考虑到 Random Forest、XGBoost 和 LightGBM 等树模型并不产生逐 epoch 文本训练日志，附录B不再仅保留单个 PyTorch MLP 的训练过程，而是统一摘录 `15000/类` 主实验、`50000/类` 规模扩展实验和全量验证三组实验的关键输出摘要，以便与正文中的主结果一一对应。

### B.1 `15000/类` 主实验最终汇总

![](assets/微信图片_2026-06-09_193218_336.png)

::: {custom-style="caption"}
附图 B.1 `15000/类` 主实验最终汇总摘录
:::

该摘录来自 `robust_final_summary.csv`，记录了 `15000/类` 设置下各最终候选路线的 Accuracy、Macro-F1 和训练时间等信息。可以看到 `xgboost_baseline`、`xgboost_optuna` 和 `lightgbm_optuna` 位列前三，这与正文表 3 中的模型排序保持一致。

### B.2 `50000/类` 规模扩展实验最终汇总

![](assets/微信图片_2026-06-09_193207_885.png)

::: {custom-style="caption"}
附图 B.2 `50000/类` 规模扩展实验最终汇总摘录
:::

该摘录来自 `50000/类` 设置下的 `robust_final_summary.csv`。与 `15000/类` 相比，`xgboost_optuna` 在这一设置中升至首位，而 LightGBM 路线的 Macro-F1 下降更明显。这一输出结果为正文中“类别失衡加剧后模型内部排序发生变化”的判断提供了直接依据。

### B.3 全量验证实验摘要

![](assets/微信图片_2026-06-09_200401_153.png)

::: {custom-style="caption"}
附图 B.3 全量验证实验摘要摘录
:::

该摘录来自 `validation_full_volume/metrics_summary.csv`，直接展示了 `xgboost_full`、`random_forest_full` 和 `pytorch_mlp_full_log1p` 三条代表路线的 Accuracy、Macro-Precision、Macro-Recall、Macro-F1 以及训练时间信息。结果显示 `xgboost_full` 仍保持最高 Macro-F1，而 Random Forest 与 PyTorch MLP 的得分依次下降，说明主实验中的模型排序在更接近原始分布的条件下基本保持稳定。
