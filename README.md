# Payment Fraud Detection (IEEE-CIS)

A fraud detection model for card-not-present e-commerce payments, built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset (Vesta, about 590k labelled transactions, 3.5% fraud).

The repo shows the path as well as the final model: each phase does the naive thing first, measures what went wrong, and fixes it. Every pitfall is logged in [`LEARNINGS.md`](LEARNINGS.md) as symptom → diagnosis → fix → result.

## Phases

| # | Notebook | Topic | Status |
|---|---|---|---|
| 1 | [`01_load_and_eda`](notebooks/01_load_and_eda.ipynb) | Loading, joins, time structure, missing values, categorical columns, safe memory reduction | ✅ |
| 2 | [`02_baseline_and_validation`](notebooks/02_baseline_and_validation.ipynb) | Baseline, metrics for imbalanced data, random vs time-based validation against the Kaggle LB, seed noise | ✅ |
| 3 | [`03_drift_adversarial_validation`](notebooks/03_drift_adversarial_validation.ipynb) | Adversarial validation, drift diagnosis, why dropping drifting features hurt, the D-column normalisation trap | ✅ |
| 4 | [`04_class_imbalance`](notebooks/04_class_imbalance.ipynb) | Class weights, undersampling, oversampling, SMOTE, leakage from resampling before splitting, calibration and prior correction, bagging | ✅ |
| 5 | [`05_feature_engineering`](notebooks/05_feature_engineering.ipynb) | Account-level labels, user IDs, frequency features, target-encoding pitfalls, global vs point-in-time aggregates, uid post-processing | ✅ |
| 6 | [`06_modeling_and_tuning`](notebooks/06_modeling_and_tuning.ipynb) | Early-stopping bias, three-way time split, hyperparameter search and the winner's curse, XGBoost vs LightGBM, final model | ✅ |
| 7 | | Turning scores into decisions: thresholds, cost, recall at fixed FPR | ⏳ |
| 8 | | Explainability with SHAP | ⏳ |
| 9 | | Production concerns: label delay, feedback loops, drift | ⏳ |

## Setup

```bash
uv sync
# Accept the competition rules on Kaggle first, then:
mkdir -p data/raw && cd data/raw
kaggle competitions download -c ieee-fraud-detection && unzip ieee-fraud-detection.zip && rm ieee-fraud-detection.zip
```

Run notebooks with the project environment (`.venv`). The data isn't included in this repo; the Kaggle competition rules don't allow redistributing it.
