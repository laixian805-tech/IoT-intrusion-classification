# Feature Selection And Resampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a high-scoring improved-method experiment path that combines feature engineering and class-imbalance resampling, then update the paper with real comparative results.

**Architecture:** Keep the existing baseline pipeline intact and add a configurable train-only preprocessing layer before model fitting. Support fixed feature strategies (`none`, `select_k_best`, `tree_top_k`, `pca`) and fixed samplers (`none`, `random_over_sampler`, `smote`, `random_under_sampler`) inside `run_experiment()`, then orchestrate a dedicated improvement suite with reproducible output folders and summary tables.

**Tech Stack:** Python 3.13, pandas, scikit-learn, imbalanced-learn, pytest, matplotlib, seaborn

---

### Task 1: Add failing tests for feature engineering and resampling support

**Files:**
- Create: `tests/test_improvement_suite.py`
- Modify: `tests/test_report_suite.py`
- Reference: `src/iot_multiclass/pipeline.py`

- [ ] **Step 1: Write failing tests for transformed experiment specs**

Add tests that expect:
- `run_experiment()` to accept model specs with `feature_transform` and `sampler`
- transformed outputs to include `selected_feature_names.csv`
- PCA variants to emit component-style feature names
- resampling variants to complete and write metrics

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `pytest tests/test_improvement_suite.py -v`
Expected: FAIL because feature transform / sampler handling does not exist yet.

- [ ] **Step 3: Extend report suite tests with improvement outputs**

Add assertions for:
- new improvement output directories
- new combined summary CSV
- expected experiment group names for improvement methods

- [ ] **Step 4: Run the suite-specific tests to verify they fail**

Run: `pytest tests/test_report_suite.py -v`
Expected: FAIL because the new suite and files are not generated yet.

### Task 2: Implement reusable feature transforms and samplers

**Files:**
- Create: `src/iot_multiclass/experiment_design.py`
- Modify: `src/iot_multiclass/pipeline.py`
- Modify: `src/iot_multiclass/models.py`

- [ ] **Step 1: Implement train-only feature transform helpers**

Support fixed strategies:
- `none`
- `select_k_best`
- `tree_top_k`
- `pca`

Each strategy should return:
- transformed `X_train`
- transformed `X_test`
- transformed feature names
- optional metadata to save for reporting

- [ ] **Step 2: Implement sampler helpers**

Support fixed strategies:
- `none`
- `random_over_sampler`
- `smote`
- `random_under_sampler`

Sampling must be applied only to the training split.

- [ ] **Step 3: Wire the new helpers into `run_experiment()`**

For each model spec:
- read `feature_transform` and `sampler`
- transform train/test before fit
- resample training data only
- keep predictions and metrics output behavior unchanged

- [ ] **Step 4: Save additional reporting artifacts**

Write per-variant artifacts such as:
- `selected_feature_names.csv`
- `transform_metadata.json`
- `resampling_summary.json`

- [ ] **Step 5: Run targeted tests to verify they pass**

Run: `pytest tests/test_improvement_suite.py tests/test_report_suite.py -v`
Expected: PASS

### Task 3: Add a fixed improved-method experiment suite

**Files:**
- Modify: `src/iot_multiclass/report_suite.py`
- Modify: `scripts/run_report_suite.py`
- Modify: `README.md`
- Modify: `pyproject.toml`

- [ ] **Step 1: Define the improvement suite matrix**

Add a fixed experiment group covering:
- raw features + no sampler + random forest
- raw features + random over-sampling + random forest
- raw features + SMOTE + random forest
- select-k-best + no sampler + random forest
- select-k-best + random over-sampling + random forest
- select-k-best + SMOTE + random forest
- PCA + no sampler + random forest
- PCA + SMOTE + random forest
- best improved random forest variant + boosting comparison

- [ ] **Step 2: Add output directories and summary export**

Generate directories such as:
- `outputs/improvement_feature_sampling`
- `outputs/improvement_model_comparison`
- `outputs/report_suite_summary/improvement_summary.csv`

- [ ] **Step 3: Update reproducibility docs**

Document:
- the new experiment suite purpose
- new outputs
- `imbalanced-learn` dependency
- commands to rerun the improved-method suite

- [ ] **Step 4: Run suite-specific tests to verify they pass**

Run: `pytest tests/test_report_suite.py -v`
Expected: PASS

### Task 4: Run verification and generate real experiment outputs

**Files:**
- Modify: `outputs/...` generated artifacts only

- [ ] **Step 1: Run the full test suite**

Run: `pytest -v`
Expected: PASS

- [ ] **Step 2: Run the updated report suite on the real 12000-row input**

Run: `python scripts/run_report_suite.py --dataset-path outputs/report_input.csv --output-root outputs --group-name "周二9-10节第二组"`
Expected: PASS and new improvement directories/files generated.

- [ ] **Step 3: Inspect improvement summary outputs**

Verify:
- improvement CSV files exist
- best variants are identifiable
- minority-class metrics can support paper analysis

### Task 5: Rewrite the paper around the improved method

**Files:**
- Modify: `docs/report_final.md`
- Reference: `outputs/report_suite_summary/improvement_summary.csv`
- Reference: `outputs/improvement_feature_sampling/*.csv`

- [ ] **Step 1: Add the improved-method framing**

Revise the abstract, introduction, methods, results, and conclusion to present:
- the original baseline comparison
- the proposed feature-selection plus resampling improvement path
- the final recommended model based on new experiments

- [ ] **Step 2: Add new tables and analysis**

Include:
- improvement experiment summary table
- comparison of raw vs selected features
- comparison of no sampler vs ROS vs SMOTE
- minority-class error analysis using confusion matrices

- [ ] **Step 3: Re-check tone and evidence consistency**

Confirm:
- all numbers come from generated CSV files
- no draft-style wording remains
- the “model design with novelty” requirement is explicitly satisfied

- [ ] **Step 4: Perform final verification**

Run:
- `pytest -v`
- `python scripts/run_report_suite.py --dataset-path outputs/report_input.csv --output-root outputs --group-name "周二9-10节第二组"`

Expected: PASS with fresh evidence before claiming completion.
