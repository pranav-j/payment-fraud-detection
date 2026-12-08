# Payment Fraud Detection (IEEE-CIS)

A fraud detection model for card-not-present e-commerce payments, built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset (Vesta, about 590k labelled transactions, 3.5% fraud).

The repo shows the path as well as the final model: each phase does the naive thing first, measures what went wrong, and fixes it. Every pitfall is logged in [`LEARNINGS.md`](LEARNINGS.md) as symptom → diagnosis → fix → result, along with a scoreboard of every experiment.

## Results

| Milestone | Validation | Kaggle private LB |
|---|---|---|
| LightGBM defaults, raw features (Phase 2) | 0.897 (time split) | 0.9031 |
| Undersampling 1:5 + bagging, default model (Phase 4) | 0.910 | 0.9074 |
| Stronger fixed config + user-ID aggregates (Phase 5) | 0.935 | 0.9186 |
| Number of trees chosen on a separate window (Phase 6) | 0.937 (holdout) | 0.9212 |
| **High-cardinality categoricals as integer codes (Phase 8)** | **0.9375** (holdout) | **0.9217** |

For a cost model (missed fraud = amount + $15, false decline = $10), the amount-aware decision rule saved **$272k over 3 weeks** of holdout data, compared with $123k for a 0.5 threshold.

## Phases

| # | Notebook | Topic | Status |
|---|---|---|---|
| 1 | [`01_load_and_eda`](notebooks/01_load_and_eda.ipynb) | Loading, joins, time structure, missing values, categorical columns, safe memory reduction | ✅ |
| 2 | [`02_baseline_and_validation`](notebooks/02_baseline_and_validation.ipynb) | Baseline, metrics for imbalanced data, random vs time-based validation against the Kaggle LB, seed noise | ✅ |
| 3 | [`03_drift_adversarial_validation`](notebooks/03_drift_adversarial_validation.ipynb) | Adversarial validation, drift diagnosis, why dropping drifting features hurt, the D-column normalisation trap | ✅ |
| 4 | [`04_class_imbalance`](notebooks/04_class_imbalance.ipynb) | Class weights, undersampling, oversampling, SMOTE, leakage from resampling before splitting, calibration and prior correction, bagging | ✅ |
| 5 | [`05_feature_engineering`](notebooks/05_feature_engineering.ipynb) | Account-level labels, user IDs, frequency features, target-encoding pitfalls, global vs point-in-time aggregates, uid post-processing | ✅ |
| 6 | [`06_modeling_and_tuning`](notebooks/06_modeling_and_tuning.ipynb) | Early-stopping bias, three-way time split, hyperparameter search and the winner's curse, XGBoost vs LightGBM, final model | ✅ |
| 7 | [`07_thresholds_and_costs`](notebooks/07_thresholds_and_costs.ipynb) | Calibration, cost-based thresholds, amount-aware decision rule, review capacity, weekly stability | ✅ |
| 8 | [`08_explainability`](notebooks/08_explainability.ipynb) | Importance pitfalls (noise test), SHAP global and local views, reason codes, correlated features, fixing categorical overfitting | ✅ |
| 9 | [`09_production_simulation`](notebooks/09_production_simulation.ipynb) | Model decay and retraining, label delay, unlabelled drift monitoring (PSI), the feedback loop from declined transactions, production cheat-sheet | ✅ |

## Key lessons

1. **Validate the way the data is split.** A random split overestimated ROC-AUC by 0.03; a time split matched the leaderboard within 0.005 (Phase 2).
2. **Fraud is labelled per account.** After an account's first fraud, 45% of its transactions are fraud (vs 0% before). User-level features dominate, and random folds leak account labels (Phase 5).
3. **Kaggle features aren't production features.** Half the gain from user aggregates came from the account's *future* transactions; point-in-time versions gained nothing (Phase 5).
4. **Adversarial validation diagnoses drift, but it shouldn't pick features.** Dropping drifting features hurt on both the time split and the LB (Phase 3).
5. **Class imbalance:** weights and resampling don't improve ranking for gradient boosting, they inflate probabilities, and resampling before the split leaks (Phase 4).
6. **Tuning bought nothing measurable; features bought +0.012.** The winner of a noisy search doesn't stay the winner (Phase 6).
7. **Thresholds come from costs, not 0.5 or F1** (Phase 7).
8. **A random categorical ranked #1 in feature importance,** and that sanity check exposed real overfitting in the model (Phase 8).
9. **Production:** about 0.01 AUC decay per month, about 0.02 lost to label delay, flat score PSI during real decay, and the feedback loop from declined transactions (Phase 9).
10. **Silent library changes:** pandas 3 broke a widely copied memory-reduction function and turned 12.5% of user IDs into NaN (Phases 1 and 5).

## Setup

```bash
uv sync
# Accept the competition rules on Kaggle first, then:
mkdir -p data/raw && cd data/raw
kaggle competitions download -c ieee-fraud-detection && unzip ieee-fraud-detection.zip && rm ieee-fraud-detection.zip
```

Run the notebooks in order with the project environment (`.venv`). Later phases read files written by earlier ones (`data/processed/`, `models/`). Shared helpers live in [`notebooks/common.py`](notebooks/common.py). The data isn't included in this repo; the Kaggle competition rules don't allow redistributing it.
