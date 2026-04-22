# Wasana Churn Project

This project builds and evaluates a hybrid telecom churn prediction workflow that combines:

- structured customer churn data from the IBM Telco churn dataset
- synthetic call analytics outputs that simulate transcript and LLM-enriched contact center signals

The main goal is to compare a `structured-only` churn model against a `hybrid` model that includes call-output features such as sentiment, escalation, resolution status, and churn signal strength.

## Project Flow

1. Source the structured churn dataset from the telecom customer Excel files in `dataset/`.
2. Use the supplementary interaction dataset in `dataset/telco_llm_transcript_outputs.csv` to represent call-level contact center behavior.
3. Aggregate the call-level interaction data to the customer level inside the notebook.
4. Build two modeling frames:
   - `Structured Only (No Call Output)`
   - `Hybrid + Call Output`
5. Train and compare multiple models including Logistic Regression, SGD, Random Forest, HistGradientBoosting, and XGBoost.
6. Export evaluation metrics, feature importance outputs, and merged modeling frames into `outputs/`.
7. Generate report-ready visualizations and Word report documents from the saved outputs.

## Visual Overview

### Workflow

![Project workflow](outputs/report_figures/figure_1_workflow.png)

### Model Accuracy Comparison

![Accuracy comparison](outputs/report_figures/figure_2_accuracy_comparison.png)

### Call Signal Rates by Churn Outcome

![Signal rates](outputs/report_figures/figure_3_signal_rates.png)

### Top Hybrid Feature Importances

![Feature importance](outputs/report_figures/figure_4_feature_importance.png)

### Structured-Only SHAP Drivers

![Structured SHAP](outputs/report_figures/figure_5_structured_shap.png)

### Hybrid SHAP Drivers

![Hybrid SHAP](outputs/report_figures/figure_6_hybrid_shap.png)

## Main Assets

### Datasets

- `dataset/Telco_customer_churn.xlsx`
  Main structured churn dataset used for modeling.

- `dataset/telco_llm_transcript_outputs.csv`
  Supplementary synthetic call analytics dataset used for the hybrid experiment.

- `dataset/Telco_customer_churn_demographics.xlsx`
- `dataset/Telco_customer_churn_location.xlsx`
- `dataset/Telco_customer_churn_population.xlsx`
- `dataset/Telco_customer_churn_services.xlsx`
- `dataset/Telco_customer_churn_status.xlsx`
  Supporting segmented workbook files related to the main telco dataset.

### Notebook

- `notebooks/hybrid_churn_modeling.ipynb`
  Main analysis notebook.

- `notebooks/hybrid_churn_modeling.executed.ipynb`
  Executed version of the notebook with outputs.

### Outputs

- `outputs/model_metrics_by_experiment.csv`
  Main comparison file for structured-only vs hybrid experiments.

- `outputs/model_metrics.csv`
  Hybrid-only metrics export for compatibility/reference.

- `outputs/structured_customer_modeling_frame.csv`
  Final structured-only modeling frame.

- `outputs/hybrid_customer_modeling_frame.csv`
  Final hybrid modeling frame after merging structured and aggregated call-output features.

- `outputs/logistic_feature_weights_by_experiment.csv`
  Logistic coefficient output by experiment.

- `outputs/random_forest_feature_importance_by_experiment.csv`
  Random forest feature importances by experiment.

- `outputs/shap_feature_importance_by_experiment.csv`
  Grouped SHAP feature importances for the structured-only and hybrid explainability passes.

### Report Assets

- `outputs/Hybrid_Churn_Project_Full_Report.docx`
  Full Word report draft.

- `outputs/Hybrid_Churn_Project_Report_Draft.docx`
  Earlier shorter report draft.

- `outputs/report_figures/figure_1_workflow.png`
  Workflow diagram for the hybrid project.

- `outputs/report_figures/figure_2_accuracy_comparison.png`
  Accuracy comparison across experiments and models.

- `outputs/report_figures/figure_3_signal_rates.png`
  Call-signal rate comparison by churn outcome.

- `outputs/report_figures/figure_4_feature_importance.png`
  Top hybrid feature importance chart.

- `outputs/report_figures/figure_5_structured_shap.png`
  SHAP-based explainability chart for the structured-only model.

- `outputs/report_figures/figure_6_hybrid_shap.png`
  SHAP-based explainability chart for the hybrid model.

### Scripts

- `scripts/build_hybrid_churn_notebook.py`
  Script that builds the notebook structure.

- `scripts/generate_report_figures.py`
  Creates the report-ready charts in `outputs/report_figures/`.

- `scripts/generate_report_doc.py`
  Builds the Word report from project outputs.

### Documentation

- `project_instructions.txt`
  Report/dissertation structure guidance used to shape the report.

- `resources/supplementary_transcript_dataset_guide.md`
  Explains the purpose and design of the synthetic call-output dataset.

## Current Verified Result

From `outputs/model_metrics_by_experiment.csv`:

- Best structured-only model: `HistGradientBoosting` with about `80.20%` accuracy
- Best hybrid model: `XGBoost` with about `92.12%` accuracy

This supports the project claim that adding call-output features improves churn prediction meaningfully over the structured-only baseline.

## Environment

The project uses a local `uv` environment and is tracked through:

- `pyproject.toml`
- `uv.lock`
- `.venv/`

## Quick Start

Run the notebook:

```powershell
.venv\Scripts\python.exe -m jupyter notebook
```

Regenerate figures:

```powershell
.venv\Scripts\python.exe scripts\generate_report_figures.py
```

Regenerate the Word report:

```powershell
.venv\Scripts\python.exe scripts\generate_report_doc.py
```
