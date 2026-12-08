# Glossary: every term used in this project, in plain words

This file explains the vocabulary the notebooks use. Each notebook also explains a term the first time it appears; come back here when you meet a word again and want a reminder.

Every entry has a plain explanation, an example from this project where possible, and the phase where the idea first matters.

**Contents**
1. [The basic setup](#1-the-basic-setup)
2. [Scores, thresholds and decisions](#2-scores-thresholds-and-decisions)
3. [Metrics](#3-metrics)
4. [Validation: how to get an honest score](#4-validation-how-to-get-an-honest-score)
5. [The model: decision trees, gradient boosting, LightGBM](#5-the-model-decision-trees-gradient-boosting-lightgbm)
6. [Statistics you'll see in the notebooks](#6-statistics-youll-see-in-the-notebooks)
7. [Data and pandas](#7-data-and-pandas)
8. [Drift](#8-drift)
9. [Class imbalance](#9-class-imbalance)
10. [Features and encodings](#10-features-and-encodings)
11. [Explainability](#11-explainability)
12. [Production](#12-production)
13. [The fraud business](#13-the-fraud-business)

---

## 1. The basic setup

**Row / example / transaction.** One line of the table. Here, one row = one online card payment.

**Feature (column, input, variable).** A piece of information about a row that the model can look at: the amount (`TransactionAmt`), the card type (`card6`), the browser (`id_31`), and so on. The training data has about 430 raw features; Phase 5 adds more.

**Label / target.** The answer we want the model to predict. Here it's the column `isFraud`: `1` if the transaction was fraud, `0` if it was legitimate. The test set has no labels; Kaggle keeps them secret.

**Positive / negative class.** By convention the rare thing we're looking for is the *positive* class (fraud = 1) and everything else is *negative* (legitimate = 0). "Positive" doesn't mean "good".

**Supervised learning.** Learning from examples where the answer is known. We show the model about 590k transactions *with* their `isFraud` labels; it learns patterns that connect features to labels, and then predicts labels for transactions it hasn't seen. Everything in this project is supervised.

**Training / fitting.** The step where the model looks at labelled rows and adjusts itself to predict their labels. In code: `model.fit(X, y)`, where `X` is the table of features and `y` is the column of labels.

**Predicting / scoring.** Using a trained model on new rows to get a score for each one. In code: `model.predict_proba(X)[:, 1]`, which returns the model's fraud probability for each row (the `[:, 1]` picks the "fraud" column out of the two columns "not fraud" and "fraud").

**Model.** The thing that's trained. In this project it's almost always LightGBM, a library that builds many decision trees (see [section 5](#5-the-model-decision-trees-gradient-boosting-lightgbm)).

**Train set / test set.** Kaggle gives two files. *Train* (590,540 rows, days 1–183) has labels. *Test* (506,691 rows, days 213–396) has no labels. (Later notebooks print whole day numbers, rounded down: 1–182 and 213–395. Same data.) you submit predictions for it and Kaggle scores them.

**Validation set.** A part of the *train* data that we hide from the model during training and use to grade it, because we can't grade on test ourselves. "Validation score" = how well the model does on that hidden part. See [section 4](#4-validation-how-to-get-an-honest-score).

**Holdout.** Another word for a validation set that is kept aside and only used for the final grade, never for making choices. Phase 6 uses the last 20% of train as the holdout.

**Generalisation.** How well a model does on data it didn't train on. That's the only thing that matters: a model that's perfect on its training rows but bad on new rows is useless.

**Overfitting.** When a model learns details of its training rows that don't hold for new rows, like memorising the answers to last year's exam instead of learning the subject. Symptom: training score much higher than validation score. Example: in Phase 5, a badly built feature pushed the training AUC to 0.961 while the validation AUC *fell*.

**Underfitting / undertrained.** The opposite: the model is too simple or hasn't trained enough to pick up real patterns. The default LightGBM settings (100 trees) are slightly undertrained for this data.

**Leakage (data leakage, target leakage).** When information that wouldn't be available at prediction time sneaks into training or into the features, so the score looks better than it really is. Example: oversampling before splitting puts copies of the same fraud in both training and validation, and PR-AUC jumps from 0.67 to 0.86 for no real reason (Phase 4). Leakage is the most common reason a model looks great offline and fails in production.

**Baseline.** A simple reference result to compare against. "Did my change help?" always means "did it beat the baseline?". Phase 2's default LightGBM model is the project's first baseline.

**No-skill baseline.** Not a trained model at all: a column of made-up predictions that contain no information (every score 0, or random numbers). We grade it with the real labels to learn what score "knowing nothing" gets on each metric. That gives the floor: accuracy 96.5%, ROC-AUC 0.5, PR-AUC 0.035 (Phase 2).

**Experiment.** One run of "change one thing, train, measure, compare with the baseline".

**Ablation.** An experiment where you add (or remove) one group of features at a time to measure what each group contributes. Phase 5 does this.

**Pipeline.** The full chain of steps from raw data to a prediction: load → clean → build features → model → decision.

---

## 2. Scores, thresholds and decisions

This is the part most tutorials skip.

**Score / predicted probability.** The model doesn't output "fraud" or "not fraud". It outputs a number between 0 and 1 for each transaction, for example 0.03 or 0.91. Higher = the model thinks fraud is more likely. If the model is *calibrated* (see below), 0.03 means "about 3 in 100 transactions like this are fraud".

**Threshold (cut-off).** The number you choose to turn scores into yes/no decisions: **if score ≥ threshold, flag it as fraud; otherwise let it through.**

A tiny example with 6 transactions:

| Transaction | Model score | True label |
|---|---|---|
| A | 0.91 | fraud |
| B | 0.62 | legitimate |
| C | 0.40 | fraud |
| D | 0.08 | legitimate |
| E | 0.05 | fraud |
| F | 0.01 | legitimate |

- **Threshold 0.5** flags A and B. It catches 1 of the 3 frauds (A), and wrongly flags 1 legitimate customer (B).
- **Threshold 0.07** flags A, B, C and D. It catches 2 of 3 frauds, and wrongly flags 2 legitimate customers.
- **Threshold 0.0** flags everything: catches all fraud, annoys every customer.

So the threshold is a dial: **lower it to catch more fraud, at the price of more false alarms.** The model's scores don't change; only your decision rule does.

**Why 0.5 is a bad default here.** 0.5 is just the halfway point between 0 and 1. It only makes sense if a missed fraud and a false alarm cost the same *and* the classes are roughly balanced. Here only 3.5% of transactions are fraud, so very few transactions ever get a score above 0.5, and a threshold of 0.5 catches only about a third of fraud (Phase 2). Phase 7 chooses the threshold from money instead: the best threshold there turned out to be about 0.044.

**Confusion matrix.** A 2×2 table that counts what happened at one threshold:

| | Model says fraud | Model says legitimate |
|---|---|---|
| **Really fraud** | True positive (TP): caught | False negative (FN): missed fraud |
| **Really legitimate** | False positive (FP): false alarm, a good customer blocked | True negative (TN): correctly let through |

In the 6-transaction example at threshold 0.5: TP = 1 (A), FP = 1 (B), FN = 2 (C, E), TN = 2 (D, F).

**Operating point.** One specific threshold and what it gives you, said in business terms. Example from Phase 2: "reviewing the top 1% of transactions catches 25% of fraud, and 86% of what we review is really fraud".

**False decline.** A legitimate payment that the system blocks (a false positive). It costs a customer, a support call, maybe a lost sale.

**Decline rate.** The fraction of all transactions that get blocked at a given threshold. Phase 7's best policy declines about 9%.

**Cost-based threshold.** Choose the threshold that minimises total money lost: (cost of each missed fraud × number missed) + (cost of each false alarm × number of false alarms). Phase 7 assumes a missed fraud costs the amount + $15 and a false decline costs $10.

**Threshold sweep.** Try many candidate thresholds (e.g. 0.001, 0.002, … 0.99), compute the cost (or any metric) for each on a tuning window, and keep the best. That's how Phase 7's 0.044 was found.

**Expected loss.** The average loss you'd get if the same situation happened many times. A transaction with fraud probability 0.1 and a $100 loss if it's fraud has an expected loss of 0.1 × $100 = $10 if approved.

**Bayes decision rule (amount-aware rule).** Instead of one threshold for all transactions, decide each one by expected cost: block when `p × (amount + 15) > (1 − p) × 10`, where `p` is the fraud probability. Read it as "expected loss if I approve > expected loss if I decline". A $2,000 payment gets blocked at a lower probability than a $5 one, because missing it costs more.

**Review queue / capacity.** Instead of auto-blocking, send the highest-scored transactions to human analysts, as many as they can check per day ("top N per day"). The threshold is then set by staff capacity, not by a number you pick.

**Calibration.** Whether scores can be read as real probabilities. A calibrated model's transactions scored around 0.2 are fraud about 20% of the time. You need calibration when you multiply probability by money (the Bayes rule). You don't need it for ranking metrics like ROC-AUC.

**Reliability plot (calibration curve).** Groups transactions by score (e.g. all those scored 0.1–0.2) and plots the average score against the actual fraud rate in each group. A calibrated model sits on the diagonal line. Below the diagonal = the model overestimates risk.

**Isotonic calibration.** A fix for miscalibrated scores: learn a mapping "raw score → real fraud rate" from a later window of data. The mapping only ever goes up (it's *monotonic*, see [section 6](#6-statistics-youll-see-in-the-notebooks)), so the ranking barely changes; only the probabilities do. *Platt scaling* is a similar fix that fits a smooth S-shaped curve instead.

**Log-odds.** Another scale for probabilities: `log(p / (1 − p))`. A probability of 0.5 is 0 log-odds, 0.005 is about −5.3, 0.978 is about +3.79. Trees in LightGBM add up their outputs on this scale, which is why SHAP explanations (Phase 8) are in log-odds. Higher log-odds = higher probability.

---

## 3. Metrics

A *metric* is a number that grades predictions against the true labels.

**Accuracy.** The fraction of rows the model gets right at one threshold. Useless here: calling every transaction legitimate is right 96.5% of the time while catching zero fraud.

**Precision.** Of the transactions the model flagged, what fraction were really fraud? TP / (TP + FP). "When we block, how often are we right?" In the 6-row example at threshold 0.5: 1 / 2 = 50%.

**Recall (true positive rate, TPR, detection rate).** Of all real frauds, what fraction did the model catch? TP / (TP + FN). In the example at threshold 0.5: 1 / 3 = 33%.

**The precision–recall trade-off.** Lowering the threshold raises recall (catch more) and usually lowers precision (more false alarms in what you flag). You can't max both.

**False positive rate (FPR).** Of all legitimate transactions, what fraction got flagged? FP / (FP + TN). Note the difference from precision: FPR divides by *all legitimate transactions* (about 96.5% of the data), so even a small FPR can mean a huge *number* of false alarms.

**F1 score.** A single number that combines precision and recall (their harmonic mean). It treats a missed fraud and a false alarm as equally bad, which is rarely true in fraud. Formula: F1 = 2 × precision × recall / (precision + recall). Phase 7 shows an F1-chosen threshold leaves money on the table.

**ROC curve.** Plots recall (y-axis) against false positive rate (x-axis) for *every* possible threshold at once. A curve that hugs the top-left corner is good. The diagonal line is a no-skill model.

**ROC-AUC (AUC, area under the ROC curve).** The area under that curve, from 0 to 1. The plain-English meaning: **pick one random fraud and one random legitimate transaction; ROC-AUC is the probability that the model gives the fraud the higher score.** 0.5 = coin flip (no skill), 1.0 = every fraud scored above every legitimate transaction. It measures *ranking* only, and doesn't depend on any threshold. It's the Kaggle competition metric. This project goes from 0.90 to about 0.94 on its own validation, and 0.903 → 0.922 on the Kaggle private leaderboard.

**PR curve (precision–recall curve).** Plots precision against recall for every threshold. With rare positives it shows the false-alarm pain that the ROC curve hides.

**PR-AUC / average precision (AP).** The area under the PR curve (average precision is the standard way to compute it). The no-skill floor is the fraud rate (≈ 0.035), not 0.5. So a PR-AUC of 0.6 is about 17× better than random even though it sounds low. Always quote it with the base rate. It reacts strongly to the top-scored transactions, so it's noisier than ROC-AUC.

**Base rate (prevalence).** The fraction of positives in the data: the fraud rate, 3.5% overall.

**Brier score.** The average of (predicted probability − actual label)². Lower is better. It grades probabilities, so it rewards calibration as well as ranking. Reference point: predicting the fraud rate π for every row gives π(1 − π) ≈ 0.033 here.

**Lift / "top-k" metrics.** "If we only look at the highest-scored 1% of transactions, how much fraud is in there?" This is how review teams think. Phase 7's review-queue table is this kind of metric.

**Marginal value.** How much *extra* you get from one more unit, e.g. how much more fraud each additional daily review finds. When it falls below the cost of a review, stop adding reviewers.

**Recall at a fixed FPR.** Fix how many legitimate customers you're willing to bother (e.g. a 1% false positive rate), then report how much fraud you catch at that point: "at 1% FPR we catch 43% of fraud" (Phase 2). A business-friendly operating point.

**Dollar metrics.** Money saved compared with approving everything. The metric a business actually cares about (Phase 7).

---

## 4. Validation: how to get an honest score

**Why validate at all?** A model's score on its own training rows is meaningless (it has seen the answers). We need to grade it on rows it didn't see, *and those rows have to be like the future data it will face*.

**Train/validation split.** Divide the labelled data into a part to train on and a part to grade on. *How* you divide it is the most important decision in the project.

**Random split.** Shuffle rows and put a random 20% aside. Fine when rows are independent. Here it's misleading: a validation transaction from Tuesday has training transactions from the same card on Monday and Wednesday, so the model is partly graded on things it already saw. It overestimated ROC-AUC by 0.03 (Phase 2).

**Stratified split.** A random split that keeps the fraud rate the same in both parts. Still random, so it has the same problem. *Stratified K-fold* does the same for each fold.

**Time-based split (temporal split).** Train on earlier days, validate on later days. This copies reality: you always train on the past and predict the future. "Time 80/20" = train on the first 80% of the timeline, validate on the last 20%.

**Gap.** Leave out a stretch of days between the training part and the validation part. Kaggle's own split has a 30-day gap, because in real life fraud labels take weeks to arrive (they come from *chargebacks*: the cardholder disputes the payment with their bank, see [section 13](#13-the-fraud-business)), so the most recent month is never usable for training.

**Three-way split.** Phase 6 cuts the timeline into three windows: `fit` (first 60%, for training), `es` (60–80%, for making choices like the number of trees), and `holdout` (last 20%, only for the final grade). Keeping a window that no decision ever touched is what makes the final number honest.

**Fold.** One of the K equal parts the data is cut into for cross-validation or out-of-fold calculations.

**Cross-validation (K-fold).** Split the data into K parts ("folds"), train K times, each time holding out a different fold, and average the K scores. Gives a steadier estimate than one split. Random K-fold has the same leakage problem as a random split here.

**Out-of-fold (OOF).** A value for each row computed by a model (or a calculation) that did *not* see that row. Used to build features like target encoding without leaking a row's own label into itself.

**Seed (random seed, `random_state`).** A number that fixes the "random" choices inside a program so a run can be repeated exactly. Different seeds give slightly different models. In LightGBM even the default settings use randomness: it builds its value buckets (*histogram bins*, see section 5) from a random sample of 200,000 rows, and the seed picks that sample.

**Seed noise.** How much the score moves just from changing the seed, with nothing else changed. Here about ±0.0015 ROC-AUC and ±0.02 PR-AUC. Any "improvement" smaller than that may be luck. That's why experiments are run with 3–5 seeds and compared by their average.

**Multi-seed average.** Train with several seeds, report the mean score and the standard deviation (the spread). `multi_seed()` in `notebooks/common.py` does this.

**"About 2 standard deviations" rule.** A rough rule of thumb used in the notebooks: if a difference between two experiments is smaller than about twice the seed-to-seed standard deviation, treat it as noise. It's not a formal test, just a guard against fooling yourself.

**Kaggle leaderboard (LB).** Kaggle scores your test predictions. The **public LB** uses about the first 20% of test (by time) and is shown during the competition; the **private LB** uses the remaining 80% (further in the future) and decides the final ranking. The private score is the closest thing to "real-world performance" we have.

**Late submission.** The competition ended in 2019, but Kaggle still scores new submissions. They don't count for rankings; they just tell us our real test score.

**Model selection.** Choosing between options (feature sets, settings, models) by comparing validation scores. Every choice made on a window makes that window's score a bit optimistic, which is why the final grade comes from a window that wasn't used for choosing.

**Optimism (selection bias of a score).** How much better a reported score looks than what the same method gets on untouched data, because the score was also used to make a choice (number of trees, threshold, settings). Phase 6 measures +0.0012 for early stopping on the reported window; Phase 7 measures $6.2k for choosing the threshold on it.

**Winner's curse.** If you try many options and pick the one with the best score, part of its lead is luck. On new data its advantage shrinks or disappears. Phase 6 shows this with 17 settings.

---

## 5. The model: decision trees, gradient boosting, LightGBM

**Decision tree.** A flowchart of yes/no questions about features, learned from data. Example: "Is `C13` ≤ 2? If yes, is `card6` = credit? If yes → high fraud score." Each question is a **split**; each end point is a **leaf**, and each leaf holds a score.

**Split / split point.** One question in a tree, like `TransactionAmt < 75.5`. The tree learns which feature and which value give the cleanest separation of fraud from non-fraud.

**Leaf.** An end point of a tree. All rows that land in the same leaf get the same output from that tree.

**Gradient boosting (GBDT, gradient boosted decision trees).** Build many small trees one after another. Each new tree focuses on the mistakes the trees so far are still making, and its output is added to theirs. The final score is the sum of all trees' outputs (on the log-odds scale, then turned into a probability). It's the standard choice for tabular data like this.

**LightGBM.** A fast gradient boosting library from Microsoft, and our main model. `lgb.LGBMClassifier(...)` creates one.

**XGBoost.** Another gradient boosting library, compared with LightGBM in Phase 6.

**Hyperparameters (settings).** Choices you make *before* training, as opposed to what the model learns. The ones used here:

| Setting | Plain meaning | Default | Our "strong" config |
|---|---|---|---|
| `n_estimators` | Number of trees | 100 | 600 (later chosen by early stopping: 286 / 358) |
| `learning_rate` | How much each new tree is allowed to change the score. Smaller = more careful, needs more trees | 0.1 | 0.05 |
| `num_leaves` | Maximum leaves per tree, i.e. how complicated each tree can be | 31 | 127 |
| `min_child_samples` | A leaf must contain at least this many training rows (stops leaves that describe 3 rows) | 20 | 100 |
| `colsample_bytree` | Each tree only sees this random fraction of the features | 1.0 | 0.5 |
| `subsample` (+ `subsample_freq`) | Each tree only sees this random fraction of the rows. `subsample_freq` says how often (every k trees) the row sample is re-drawn; `subsample` does nothing unless it's above 0 | 1.0 (freq 0) | 0.8 (freq 1) |
| `reg_lambda` | A penalty that pulls each leaf's output toward 0, so no single leaf can make a big claim from few rows | 0 | 0 (the Phase 6 search tried 0, 1, 5 and 20) |
| `scale_pos_weight` | Count each fraud as this many legitimate rows during training (Phase 4) | 1 | not used |

The random fractions (`colsample_bytree`, `subsample`) make each tree a bit different, which reduces overfitting.

**Default parameters.** What you get if you set nothing: `lgb.LGBMClassifier()`.

**Hyperparameter tuning / search.** Trying many settings and keeping the one with the best validation score. Phase 6 tries 17 and finds none beats a sensible default. In a **random search**, each candidate's settings are drawn at random from a list of allowed values.

**Early stopping.** Train trees one at a time, check the validation score after each, and stop when it hasn't improved for N trees in a row (N = 200 in most experiments; 100 in Phase 6's search and XGBoost runs, to save time). The best tree count is kept. It answers "how many trees?" automatically, but the window used for stopping must not be the one you report (Phase 6).

**Best iteration.** The number of trees at which early stopping found the best validation score.

**Scaling the number of trees.** If early stopping found 215 trees best when training on 60% of the data, a model trained on 100% of the data gets proportionally more: 215 / 0.6 ≈ 358. A rule of thumb: more data supports more trees.

**Loss (loss function).** The number the model tries to make small during training: a measure of how wrong its predictions are on the training rows. LightGBM uses **log loss** for classification: the average of −log(score the model gave to the true answer). A fraud scored 0.9 costs −log(0.9) ≈ 0.1; a fraud scored 0.01 costs −log(0.01) ≈ 4.6, so confident wrong scores are punished hard.

**Gain.** How much a split reduces the loss. Used for split choice and for one kind of feature importance (Phase 8).

**Histogram bins.** To be fast, LightGBM doesn't test every possible split value. It first sorts each feature's values into up to 255 buckets ("bins") and only tests the bucket edges. It builds those buckets from a sample of rows (`bin_construct_sample_cnt = 200,000`), which is where seed randomness comes from even with default settings.

**Native categorical handling.** LightGBM can split a text-like column (e.g. browser) by grouping its values into two sets ("chrome, safari → left; others → right") instead of needing numbers. Powerful, but with many distinct values it can memorise noise (Phase 8). LightGBM's `cat_smooth` and `min_data_per_group` limit this (a category group must have enough rows, and its fraud rate is blended toward the average). XGBoost's `max_cat_to_onehot` sets when it switches from "one value vs the rest" splits to grouping values.

**Bagging (bootstrap aggregating, ensembling).** Train several models on different random samples of the data and average their predictions. Averages out each model's random quirks. Phase 4: averaging 5 models trained on different undersampled data gave the best score at that point.

**Blend / ensemble.** Average the predictions of different models (e.g. LightGBM + XGBoost). **Rank averaging** averages the models' rank positions instead of raw scores, so models with differently scaled scores mix fairly. Blending helps only if the models are both good *and* make different mistakes.

**Booster.** LightGBM's name for the trained trees themselves. `model.booster_` gives access to it, e.g. to compute SHAP values.

---

## 6. Statistics you'll see in the notebooks

**Mean, median.** Average; middle value when sorted.

**Standard deviation (std, ±).** How spread out a set of numbers is. "0.907 ± 0.001" means the runs averaged 0.907 and typically differed from that by about 0.001.

**Distribution.** The shape of a column's values: which values are common and which are rare. "The distribution shifted" means the mix of values changed.

**Quantile / percentile / decile.** The 0.8 quantile (80th percentile) is the value below which 80% of the data falls. Deciles cut the data into 10 equal-sized groups. `quantile(0.8)` of `TransactionDT` is the moment 80% of the way through the timeline.

**Monotonic.** Always moving in one direction. A monotonic transformation (like `log`, or isotonic calibration) keeps the order of values, so rank-based metrics like ROC-AUC don't change. "C13 has a monotonic effect" = higher C13 always means lower risk, never up-and-down.

**Correlation (ρ, "rho").** How strongly two columns move together, from −1 to +1. ρ = 0.97 for C8 and C10 means they're almost copies of each other. **Spearman ρ** is correlation of the ranks, so it measures "do the two orderings agree?". Phase 6 uses it to check whether two windows rank 17 settings the same way.

**Histogram.** A bar chart of how many values fall into each range (bin) of a column. Shows the shape of a distribution.

**Rolling mean (moving average).** The average over a sliding window, e.g. "fraud rate over the last 7 days", recomputed for each day. Smooths out day-to-day noise.

**Relative error.** How far a changed value is from the original, as a fraction of the original: |new − old| / |old|.

**argmax.** "The position of the largest value". `np.argmax(savings)` over a list of candidate thresholds returns which threshold saved the most.

**Heavy-tailed / skewed.** Most values are small but a few are huge. Transaction amounts: median $69, max $31,937.

**KS statistic (Kolmogorov–Smirnov).** Compares two distributions of one numeric column, from 0 (identical) to 1 (no overlap at all). Phase 3 uses it to check single features for drift: `id_13` had KS ≈ 0.48, the largest shift.

**PSI (Population Stability Index).** Another drift score for one column: bucket the reference period's values into 10 groups, then compare what fraction of the new period falls in each group. Rule of thumb: < 0.1 stable, 0.1–0.25 worth watching, > 0.25 investigate. Used for monitoring without labels (Phase 9).

**Closed-form.** Solvable with a direct formula, no training needed. The undersampling prior correction (Phase 4) is closed-form.

---

## 7. Data and pandas

**DataFrame.** A pandas table. `train` and `test` are DataFrames.

**dtype (data type).** What kind of value a column holds: `int64` (whole numbers), `float64` / `float32` / `float16` (decimals, using 8 / 4 / 2 bytes each), `str` (text), `category` (text stored as small integer codes plus a lookup list), `bool` (True/False).

**Precision of a float type.** How many significant digits it can store. `float64` ≈ 15–16 digits, `float32` ≈ 7, `float16` ≈ 3. Phase 1 shows `float16` quietly turning a $4,425.97 payment into $4,424.00.

**Downcasting.** Converting columns to smaller dtypes (e.g. `float64` → `float32`) to save memory. Safe only if no values change.

**NaN.** "Not a Number": pandas' marker for a missing value.

**Categorical column.** A column whose values are labels for groups (a bank, a browser, an email domain), not quantities. Even when stored as numbers, like `card1`, "9500" isn't bigger than "9499" in any meaningful way.

**Encoding.** Turning values into the form a model needs, usually text categories into numbers (category codes, one-hot, frequency, target encoding; see [section 10](#10-features-and-encodings)).

**Mask (boolean mask).** A True/False column with one value per row, used to select rows: `train[is_tr]` keeps the rows where `is_tr` is True. `~mask` flips it.

**Timedelta.** Time elapsed since a reference point, rather than a calendar date. `TransactionDT` is a timedelta in seconds from a date Vesta didn't reveal.

**Missingness.** Which values are missing, and how often. Here *whether* something is missing is itself informative (Phase 1).

**Imputation.** Filling missing values with a guess (mean, median, a constant). Trees don't need it, and it can erase the "this was missing" signal unless you also add an `is_missing` column.

**Join / merge.** Combining two tables using a shared key. A **left join** keeps every row of the left table even when the right table has no match (those get NaN). An **inner join** keeps only rows that have a match in both tables, so unmatched rows silently disappear. Phase 1 left-joins the transaction table with the identity table on `TransactionID`.

**Key.** The column(s) used to match rows in a join, e.g. `TransactionID`.

**Schema.** The list of column names and dtypes. "Assert schemas match" = check that train and test have the same columns.

**Parquet.** A file format that stores tables compactly and remembers dtypes. Faster and smaller than CSV.

**Pickle.** Python's built-in way to save any object to a file. Tied to library versions, and loading a pickle can run arbitrary code, so never load one you didn't create.

**Cardinality.** How many distinct values a column has. `card1` has 13,553 (*high cardinality*); `card6` has a handful (*low cardinality*).

**Vocabulary (for a categorical column).** The fixed list of allowed values and their codes. Train and test must use the same one, or "chrome 63.0" gets code 47 in one and 32 in the other (Phase 2).

**Unseen value.** A category in test that never appeared in train (e.g. a browser version released later). It gets NaN with our `to_category()` helper.

**`groupby` / aggregate.** Group rows by a key (e.g. user ID) and compute a summary per group (count, mean, std). Phase 5's user features are aggregates.

**`transform`.** Like an aggregate, but the result is copied back to every row of the group, so each transaction gets "its user's average amount".

---

## 8. Drift

**Drift.** The data changing over time.

**Feature drift (covariate shift, input drift).** The mix of input values changes. Example: the most common browsers in test are Chrome 70–71, versions that don't exist at all in train (where Chrome 62–63 are common), because browsers update every 6 weeks.

**Concept drift.** The *relationship* between inputs and fraud changes: fraudsters change tactics, so a pattern that meant fraud last month doesn't now. The model's score on new data falls even if the inputs look the same.

**Model decay.** The model's performance getting worse as time passes since training. Phase 9: −0.047 ROC-AUC over four months, about 0.01 per month.

**Adversarial validation.** A trick to measure drift: label train rows 0 and test rows 1, train a model to tell them apart, and look at its ROC-AUC. 0.5 = the sets look the same; 1.0 = perfectly distinguishable. Its feature importances show *which* features give the period away. It's a diagnostic, not a feature-selection rule (Phase 3).

**Recursive elimination.** Repeatedly remove the features that matter most for some model and re-run. Phase 3 does this to see if drift can be removed: it can't, without throwing away most of the data.

**D-normalisation (`D1n`).** `D1` is "days since the card was first seen". `D1n = transaction day − D1` is "the calendar day the card was first seen", which stays the same for all of a card's transactions. Phase 3 shows it's an identifier, not a drift fix.

---

## 9. Class imbalance

**Class imbalance.** One class is much rarer than the other: here about 27 legitimate transactions per fraud.

**Class weights (`scale_pos_weight`).** Tell the model that each fraud counts as `w` legitimate rows during training. "Balanced" weight = the ratio of legitimate to fraud ≈ 27.5.

**Undersampling.** Keep all frauds and only a random part of the legitimate rows. "1:5" = 5 legitimate rows kept per fraud, i.e. legitimate rows kept = 5 × the number of frauds. Makes training faster.

**Oversampling.** Duplicate frauds so they appear more often.

**SMOTE.** Creates *synthetic* (made-up) frauds by picking a fraud, picking a similar fraud (one of its *nearest neighbours* in feature space), and creating a new point somewhere on the line between them. Needs every value to be a number with no missing values.

**Interpolation.** Creating a new point between two existing ones: halfway between amounts $40 and $60 is $50. SMOTE does this across every feature at once.

**Nearest neighbours.** The rows most similar to a given row, measured by a distance over all features. With 400 features, "nearest" often isn't very near.

**Prior correction.** A formula that undoes the probability inflation caused by undersampling. If a fraction β of legitimate rows was kept (β = legitimate rows kept ÷ legitimate rows available; for 1:5 here that's about 83k ÷ 455k ≈ 0.18), the corrected probability is `β·p / (β·p − p + 1)`. It keeps the order, so ROC-AUC doesn't change.

---

## 10. Features and encodings

**Feature engineering.** Creating new columns from existing ones to make patterns easier for the model to find.

**One-hot encoding.** Turn a categorical column into one 0/1 column per value. Fine for 5 values, hopeless for 13,553.

**Frequency encoding (count encoding).** Replace each value with how often it appears. `card1_freq = 3,200` means that card ID appears 3,200 times. Rare values are often suspicious.

**Target encoding (TE).** Replace each category with its fraud rate from the training data. Powerful but leaks easily: if a row's own label goes into its own feature, the model is effectively told the answer. Phase 5 shows three ways to get it wrong.

**Smoothing (for target encoding).** Blend a category's own fraud rate with the overall fraud rate, `(frauds + overall_rate × M) / (count + M)`, so a card seen twice isn't judged on 2 rows. The bigger M, the more a rare category is pulled toward the overall rate (the *prior*).

**In-sample.** Computed on the same rows the model trains on (as opposed to out-of-fold). In-sample target encoding leaks each row's label into its feature.

**User ID (`uid`).** The data has no customer ID, so we build an approximate one: `card1 + addr1 + D1n` (card, billing region, card start day). It's the winning team's trick.

**User aggregates (uid aggregates).** Per-user summaries attached to each transaction: how many transactions this user has, their average amount, how many different emails they use, etc.

**Global aggregates.** Computed over *all* of a user's transactions, past and future. Allowed on Kaggle (all test data is available at once), impossible in a live system.

**Point-in-time (past-only) aggregates.** Computed only from transactions *before* the current one. That's all a live system can know when it has to decide.

**Transductive.** Using the unlabelled test data when building features (e.g. counting card IDs over train + test). Uses no labels, but does use future data.

**Velocity features.** "How many transactions / how much money from this card in the last 1 hour, 24 hours, 7 days?". The production version of user aggregates.

**Feature store.** A system that computes and serves features like velocity counts, with the same code for training and live scoring.

**Training–serving skew.** When the features the model was trained on are computed differently from the features it receives in production. The model then underperforms its offline score.

**Post-processing.** Changing predictions after the model makes them, e.g. replacing each prediction with its user's average (Phase 5 shows this hurt).

**Masked / anonymised features.** Columns whose meaning Vesta hid for privacy: `C1–C14` (counts), `D1–D15` (time deltas in days), `M1–M9` (match flags), `V1–V339` (Vesta's engineered features), `id_01–id_38` (identity/device info).

---

## 11. Explainability

**Feature importance.** A ranking of which features the model relies on. There are several kinds and they disagree:
- **Split importance:** how many times a feature is used in a split. Biased toward features with many distinct values.
- **Gain importance:** total loss reduction from a feature's splits. Can reward features the model *memorised*.
- **Permutation importance:** shuffle one column on held-out data and measure how much the score drops. If shuffling doesn't hurt, the model didn't really need it. Slow, but honest.

**Noise-feature test.** Add a column of pure random numbers and see where it ranks. Anything ranking below random noise isn't useful, and an importance method that ranks the noise highly is not trustworthy (Phase 8).

**SHAP values.** For one prediction, SHAP splits the score into a contribution from each feature: `prediction (log-odds) = base value + contribution of feature 1 + contribution of feature 2 + …`. Positive contributions push toward fraud, negative toward legitimate. **TreeSHAP** computes them exactly for tree models; LightGBM does it with `predict(..., pred_contrib=True)`.

**Base value.** Where every explanation starts: the model's average output *on the log-odds scale* (−5.34 here). Converted to a probability that's about 0.5%, well below the 3.5% fraud rate, because most transactions get very low scores and averaging log-odds is pulled down by them. Read it as a starting point, not as "the average probability".

**Global vs local explanation.** *Global*: what drives the model across all transactions (e.g. average |SHAP| per feature). *Local*: why *this one* transaction got its score.

**Dependence plot.** For one feature, plots its value (x) against its SHAP contribution (y) across many transactions, to show *how* it affects the score.

**Waterfall plot.** A chart of one transaction's explanation: starts at the base value and adds each feature's contribution as a bar until it reaches the final score.

**Reason codes.** The top contributors to one decision, translated into words for analysts or customers ("card linked to unusually many addresses").

**Adverse-action notice.** In regulated lending/payments, a customer who is declined may be entitled to the main reasons. Masked features make that hard.

**Integer codes vs native categoricals.** Two ways to give a text column to LightGBM. *Native*: LightGBM may group any values together in a split. *Integer codes*: each value becomes a number (alphabetical order) and the model can only split by "code < some number", which is much less flexible and so overfits less. Phase 8 switches high-cardinality columns to integer codes and gains +0.003.

---

## 12. Production

**Production / deployment.** The model running live, scoring real transactions as they happen.

**Real time.** The decision has to be made in milliseconds, while the customer waits at checkout.

**Label delay.** Chargebacks (the fraud labels) arrive 30–90 days after the transaction, so the newest data has no labels yet.

**Proxy labels.** Faster, less reliable signals of fraud used before chargebacks arrive: customer disputes, analyst decisions, "I don't recognise this payment" calls.

**Retraining / retraining cadence.** Training a fresh model on newer data, and how often you do it (monthly here).

**Static model.** A model trained once and never updated.

**Oracle.** A simulation of the impossible ideal (e.g. "retrain with labels that haven't arrived yet"), used to measure how much a real constraint costs.

**Monitoring.** Watching the live system: input drift (PSI), score drift, decline rate, queue volume, and (once labels arrive) AUC, precision, recall.

**Feedback loop.** The model changes the data it's later trained on. A blocked fraud never completes, so it never produces a chargeback; if you then label it "legitimate", the next model learns that the riskiest patterns are fine (Phase 9).

**Selection bias.** When the data you can observe isn't a fair sample of all data, because of a choice made earlier (here: which transactions were blocked).

**Exploration.** Letting a small random fraction of would-be-blocked transactions through, so their true outcome is observed.

**Propensity.** The chance that a row's outcome gets observed (or that it gets a certain treatment). For a would-be-declined transaction in the exploration group it's 5%.

**Inverse propensity weighting (IPW).** If only 5% of a group was let through, each of those transactions is weighted ×20 (= 1 / 0.05) in training so it stands in for the whole group.

**Shadow mode.** Run a new model on live traffic without acting on its decisions, and compare it with the current system.

**Champion / challenger.** Send a small share of live traffic to a new model (challenger) and compare it with the current one (champion) before switching.

**Step-up authentication (3-D Secure, OTP).** Instead of blocking, ask the customer to prove it's them (a code sent to their phone). A middle option between approve and decline.

---

## 13. The fraud business

**Card-not-present (CNP).** Online payments where the card isn't physically shown. This dataset is CNP e-commerce.

**Chargeback.** The cardholder tells their bank "I didn't make this payment"; the money is taken back from the merchant, plus a fee. Chargebacks are where the `isFraud` labels come from.

**Chargeback fee.** What the merchant pays on top of losing the amount. Phase 7 assumes $15.

**Friendly fraud.** The real cardholder disputes a purchase they actually made.

**Account takeover / compromised account.** A fraudster gains control of a real customer's card or account. In this data, once an account has a fraud, Vesta labels its later transactions fraud too (Phase 5).

**Fraud ring.** An organised group running many fraudulent accounts, often sharing devices, emails or addresses.

**Vesta.** The payments company that provided the dataset.

**IEEE-CIS.** The IEEE Computational Intelligence Society, which ran the Kaggle competition with Vesta in 2019.
