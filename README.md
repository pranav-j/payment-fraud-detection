# Payment Fraud Detection (IEEE-CIS)

A fraud detection model for card-not-present e-commerce payments, built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset (Vesta, about 590k labelled transactions, 3.5% fraud).

**New to the terms (ROC-AUC, holdout, leaderboard, threshold...)? Start with [`GLOSSARY.md`](GLOSSARY.md):** every term used in the project, in plain words.

The repo shows the path as well as the final model: each phase does the naive thing first, measures what went wrong, and fixes it. Every pitfall is logged in [`LEARNINGS.md`](LEARNINGS.md) as symptom → diagnosis → fix → result, along with a scoreboard of every experiment.

## Results

The model gives each payment a score between 0 and 1 (higher = more likely fraud). All numbers below are **ROC-AUC**: pick one random fraud and one random legitimate payment, and ROC-AUC is the chance the model scores the fraud higher. 0.5 is a coin flip, 1.0 is perfect. So the final **0.9217** means that on Kaggle's private test data the model ranks a fraud above a legitimate payment about 92% of the time.

| Milestone | Validation | Kaggle private LB |
|---|---|---|
| LightGBM (a tree-based model) with default settings, raw features (Phase 2) | 0.901 (time split) | 0.9031 |
| Train on all frauds + 5 legitimate payments per fraud; average 5 such models (Phase 4) | 0.910 | 0.9074 |
| Stronger model settings + per-user summary features (Phase 5) | 0.935 | 0.9186 |
| Number of trees chosen on a separate time window (Phase 6) | 0.937 (holdout) | 0.9212 |
| **Text columns with many distinct values (e.g. device name) given as numbers (Phase 8)** | **0.9375** (holdout) | **0.9217** |

- **Validation** is my own score on labelled training data the model didn't train on: the last 20% of the timeline (days 141–182), with the model trained on the earlier days. In Phases 2–5 that window was also used to compare ideas (**time split**). From Phase 6 on, those days are a **holdout**: no choice was ever made on them, so the score is not flattered by picking whatever looked best there.
- **Kaggle private LB** (leaderboard) is Kaggle's score on the test set, whose labels only Kaggle has. The test set covers later months (after a 30-day gap); the private part is the furthest ~80% of it. It's the closest thing to real-world performance, and the number that matters most.
- Changing only the random seed moves a local score by about ±0.0015, so differences that small may be luck. The Phase 8 holdout number is an average of 3 single-model scores while Phase 6's is the score of 3 models' averaged predictions; measured the same way, the Phase 8 change gained about +0.003.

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

1. **Test the model the way it will be used.** Grading on randomly picked rows meant the model had trained on the same days and cards it was graded on, and overestimated ROC-AUC by 0.03. Training on earlier days and grading on later days matched the leaderboard within 0.005 (Phase 2).
2. **Fraud is labelled per account.** Once an account has its first fraud, 45% of its later payments are labelled fraud (vs 0% before). So features that describe the user matter most, and splitting rows at random puts the same compromised account on both sides of the split, so the model is partly graded on accounts it already knows (Phase 5).
3. **Kaggle features aren't production features.** Per-user summaries were the biggest gain, but half of it came from using each account's *future* payments. A live system only knows the past, and past-only versions gained nothing (Phase 5).
4. **Measure drift, but don't let it pick features.** A model trained to tell train data from test data showed which features changed most over time, but dropping those features hurt, because they also predict fraud (Phase 3).
5. **Rare fraud (3.5%) needed less special handling than expected.** Telling the model to weight frauds more didn't improve its ranking. Training on all frauds plus a sample of legitimate payments lost nothing and was 2.3× faster. Both made the scores too high to read as probabilities (fixable with a formula), and resampling *before* splitting the data leaked answers into the grading data (Phase 4).
6. **Features beat settings.** A search over 17 model settings found nothing better than a sensible default; the per-user features added +0.012 ROC-AUC. The setting that wins a noisy search is often lucky (Phase 6).
7. **The cut-off for blocking a payment comes from money, not habit.** The usual 0.5 cut-off saved $123k; choosing it from the cost of each kind of mistake saved $251k, and a rule that also looks at the amount saved $272k (Phase 7).
8. **A column of random noise ranked #1 in the built-in feature-importance chart.** That sanity check showed the model was overfitting (memorising training details) on text columns with many distinct values, and fixing it improved the model (Phase 8).
9. **Production:** the model loses about 0.01 ROC-AUC per month without retraining, waiting weeks for fraud labels costs about 0.02 more, the distribution of the model's scores stayed stable while its ROC-AUC decayed (so stable scores don't prove the model still works), and blocked payments must never be relabelled as "legitimate" when training the next model (Phase 9).
10. **Silent library changes:** a pandas 3 upgrade broke a widely copied memory-saving function and turned 12.5% of user IDs into missing values, without any error (Phases 1 and 5).

## Setup

```bash
uv sync
# Accept the competition rules on Kaggle first, then:
mkdir -p data/raw && cd data/raw
kaggle competitions download -c ieee-fraud-detection && unzip ieee-fraud-detection.zip && rm ieee-fraud-detection.zip
```

Run the notebooks in order with the project environment (`.venv`). Later phases read files written by earlier ones (`data/processed/`, `models/`). Shared helpers live in [`notebooks/common.py`](notebooks/common.py). The data isn't included in this repo; the Kaggle competition rules don't allow redistributing it.
