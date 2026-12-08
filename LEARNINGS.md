# Learnings Journal: IEEE-CIS Fraud Detection

One entry per pitfall. Write it the moment it happens, while the confusion is fresh.
This file is the interview script.

## Template

### [Phase N] Short title
- **What I did:** the naive approach
- **Symptom:** what looked off (with numbers)
- **Diagnosis:** why it happened
- **Fix:** what I changed
- **Result:** before → after (numbers)
- **Interview one-liner:** how I'd say it in 20 seconds

---

## Scoreboard

Track every meaningful experiment. Local CV vs Kaggle LB disagreements are the most valuable rows.

| # | Notebook | Change | Validation scheme | Local ROC-AUC | Local PR-AUC | Public LB | Private LB | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | 02 | LGBM defaults, all features | random 80/20 (5 seeds) | 0.9324 ± 0.0014 | 0.695 | – | – | Overestimates the private LB by 0.03 |
| 2 | 02 | LGBM defaults, all features | time 80/20 (5 seeds) | 0.8972 ± 0.0013 | 0.487 | 0.9207 | 0.9016 | Within 0.005 of the private LB |
| 3 | 02 | LGBM defaults, no DT/ID | random 80/20 (5 seeds) | 0.9326 ± 0.0009 | 0.693 | – | – | Random split can't see the improvement |
| 4 | 02 | LGBM defaults, no DT/ID | time 80/20 (5 seeds) | 0.9011 ± 0.0022 | 0.502 | 0.9202 | 0.9031 | **Current baseline** |
| 5 | 02 | LGBM defaults, all features | time 80/20 + 30-day gap | 0.8887 | 0.479 | – | – | The gap costs about 0.01 |
| 6 | 03 | id_31 → browser family | time 80/20 (3 seeds) | 0.9009 ± 0.0027 | 0.512 | 0.9232 | 0.9015 | Neutral (within noise) |
| 7 | 03 | Drop adversarial top 10 | time 80/20 (3 seeds) | 0.8977 ± 0.0016 | 0.506 | 0.9206 | 0.8986 | Hurts: drifting features are also predictive |
| 8 | 03 | Drop adversarial top 50 | time 80/20 (3 seeds) | 0.8936 ± 0.0022 | 0.500 | 0.9183 | 0.8982 | Hurts more |
| 9 | 03 | Add D1n | time 80/20 (3 seeds) | 0.9009 ± 0.0016 | 0.508 | 0.9231 | 0.9026 | Neutral as a raw feature; used for user IDs in Phase 5 |
| 10 | 04 | scale_pos_weight = 27.5 | time 80/20 (3 seeds) | 0.9003 ± 0.0002 | 0.497 | – | – | No ranking gain; mean prediction 22% vs 3.4% actual |
| 11 | 04 | Undersample 1:5 (5 draws) | time 80/20 | 0.9069 ± 0.0011 | 0.521 | 0.9238 | 0.9047 | 2.3× faster, slightly better |
| 12 | 04 | Median impute + SMOTE 1:5 | time 80/20 (3 seeds) | 0.8858 ± 0.0006 | 0.486 | – | – | −0.008 vs imputed without SMOTE |
| 13 | 04 | Full data, average of 5 seeds | time 80/20 | 0.9072 | 0.521 | 0.9259 | 0.9064 | Seed bagging helps the default model |
| 14 | 04 | Undersample 1:5, average of 5 draws | time 80/20 | 0.9100 | 0.529 | 0.9270 | 0.9074 | **Best so far** |
| 15 | 05 | Strong fixed config, raw features | time 80/20 (3 seeds) | 0.9203 ± 0.0009 | 0.596 | 0.9364 | 0.9087 | Better model alone: +0.006 private LB vs Phase 2 |
| 16 | 05 | + frequency + amount/time | time 80/20 (3 seeds) | 0.9231 ± 0.0015 | 0.599 | – | – | Small gains |
| 17 | 05 | + global uid aggregates | time 80/20 (3 seeds) | 0.9352 ± 0.0001 | 0.638 | 0.9490 | 0.9186 | **Biggest single gain; best so far** |
| 18 | 05 | + past-only uid aggregates | time 80/20 (3 seeds) | 0.9224 ± 0.0012 | 0.596 | 0.9371 | 0.9121 | Production-honest version: adds nothing |
| 19 | 05 | global uid + uid-averaging post-processing | time 80/20 | 0.9364 | 0.594 | 0.9448 | 0.9124 | Popular trick hurts |
| 20 | 06 | Final: trees chosen on es window (358 on full data), 3 seeds | 3-way time split (holdout) | 0.9369 | 0.630 | 0.9498 | 0.9212 | **Final model: best private LB** |
| 21 | 06 | XGBoost (same features) | 3-way time split (holdout) | 0.9309 | 0.598 | – | – | Weaker; 0.93 correlated with LGBM |
| 22 | 06 | LGBM + XGB rank blend 80/20 | 3-way time split (holdout) | 0.9367 | 0.625 | – | – | No gain |
| 23 | 06 | Undersample 1:5, 5 bags (strong model) | 3-way time split (holdout) | 0.9386 | 0.614 | – | – | ROC up, PR down |
| 24 | 08 | Final + high-cardinality categoricals as integer codes | 3-way time split (holdout, 3 seeds) | 0.9375 ± 0.0009 | 0.635 | 0.9530 | 0.9217 | **Best on both LBs**; found via the noise-importance test |

---

## Entries

### [Phase 1] Test identity columns are named differently from train
- **What I did:** planned to merge the identity tables and stack train and test for EDA.
- **Symptom:** the 38 identity columns appear "only in train" *and* 38 "only in test". `pd.concat([train_id, test_id])` gave 79 columns instead of 41, each 50% NaN.
- **Diagnosis:** test uses `id-01 … id-38` (hyphen), train uses `id_01 … id_38` (underscore). There's no error, because pandas just aligns by name.
- **Fix:** `test_id.rename(columns=lambda c: c.replace("id-", "id_"))`, then `assert list(test_id.columns) == list(train_id.columns)`.
- **Result:** schemas match. Without the fix, a model trained on `id_*` would have seen all-NaN identity features in test.
- **Interview one-liner:** "First thing I do is assert that train and test schemas match. In IEEE-CIS the test identity columns used hyphens instead of underscores. That would have silently fed the model NaNs at inference."

### [Phase 1] The copied `reduce_mem_usage` crashed, then silently corrupted the data
- **What I did:** used the downcasting function copied into nearly every 2019 notebook for this competition.
- **Symptom 1:** `UFuncTypeError` on pandas 3.
- **Diagnosis 1:** pandas 3 stores text as the new `str` dtype, not `object`, so the `!= object` guard no longer skips text columns.
- **Symptom 2:** after patching it to run only on numeric columns it ran fine, but checking the values showed **82 of 403 columns changed**. `TransactionAmt` was off by up to $1.97 in 45% of rows, and `V310` by up to 11.
- **Diagnosis 2:** it casts to `float16` whenever the *range* fits (< 65,504) but never checks *precision*. `float16` keeps only about 3 significant digits.
- **Fix:** integers → smallest exact int type; floats → `float32` at the smallest; keep `TransactionAmt` in `float64`; check the max error on every column after downcasting.
- **Result:** memory roughly halved (train 2.0 → 1.1 GB, test 1.7 → 0.9 GB), with a worst relative error of about 1e-16. Even that was surprising: values like `D9 = 0.33333299` show the source data was already `float32`.
- **Interview one-liner:** "A widely copied memory-reduction function quietly rounded transaction amounts by up to two dollars. It destroyed the cents feature, which signals currency conversion. Now I verify every lossy transform with a before/after comparison."

### [Phase 1] An inner join would have dropped 76% of the data and biased the fraud rate
- **What I did:** checked identity coverage before choosing the join type.
- **Symptom / fact:** only 24.4% of train transactions have an identity row, and those have a 7.8% fraud rate vs 2.1% without.
- **Fix:** left join with `validate="one_to_one"`, plus asserting the row count afterwards.
- **Interview one-liner:** "Whether identity data is present is itself a 3.7× fraud signal. An inner join would have thrown away three quarters of the data and inflated the fraud rate."

### [Phase 1] Train and test are split by time with a 30-day gap, so random K-fold is wrong
- **Fact:** train covers days 1–183 and test covers days 213–396 (`TransactionDT` is in seconds; there's a clear 24-hour cycle). The busiest day is around 22 December if day 0 is 2017-11-30.
- **Implication:** validation must be time-based, ideally with a gap. To be measured in Phase 2: how much a random split overestimates the score.


### [Phase 2] Random split overestimated ROC-AUC by 0.03
- **What I did:** stratified random 80/20 split, LightGBM defaults.
- **Symptom:** random split 0.932 vs time split 0.897 (5-seed means). PR-AUC 0.70 vs 0.49. The Kaggle private LB came in at 0.902.
- **Diagnosis:** with a random split, validation rows sit among training rows from the same days, cards and fraud campaigns. The model gets credit for recognising patterns it has effectively already seen. Test is 1–7 months in the future, after a 30-day gap.
- **Fix:** time-based validation (train on days 1–141, validate on days 141–182). The time split was within 0.005 of the private LB.
- **Interview one-liner:** "My random-split AUC was 0.93; the leaderboard said 0.90. Splitting by time, the way the data was actually split, matched the leaderboard within half a point, so all later decisions used time-based validation."

### [Phase 2] The random split was blind to a leaky feature
- **What I did:** compared the model with and without `TransactionDT` / `TransactionID`.
- **Symptom:** on the random split, dropping them changed nothing (0.9324 → 0.9326). On the time split it gained +0.004 (about 2 standard deviations across 5 seeds), and on the private LB +0.0015.
- **Diagnosis:** absolute time and row IDs let the model memorise "fraud was high around time T". That works inside the training period and never transfers, because future values are always outside the training range.
- **Interview one-liner:** "The validation scheme decides which ideas look good. A random split couldn't see that the timestamp was hurting generalisation."

### [Phase 2] Seed noise was as large as the effects I was measuring
- **What I did:** ran the same comparison twice. The second run disagreed with the first about the direction of a small effect.
- **Diagnosis:** LightGBM samples 200k rows to build its histogram bins (`bin_construct_sample_cnt`), so `random_state` matters even with default parameters. ROC-AUC varies by about ±0.0015 across seeds and PR-AUC by about ±0.02.
- **Fix:** compare experiments by their mean over 5 seeds and report the standard deviation. Treat differences under about 2 standard deviations as noise.
- **Interview one-liner:** "Before claiming a +0.002 gain, I measured seed-to-seed variance. It was ±0.0015, so I switched to multi-seed comparisons."

### [Phase 2] Text columns: LightGBM rejects them, and separate encoding mismatches codes
- **Symptom:** `ValueError: pandas dtypes must be int, float or bool` for the 31 `str` columns. After `astype("category")` on train and test separately, `chrome 63.0` was code 47 in train and code 32 in test.
- **Diagnosis:** each DataFrame builds its own category list. LightGBM happens to remap to the training categories internally (predictions were identical), but anything consuming `.cat.codes` would silently get wrong values.
- **Fix:** one vocabulary from train (`to_category`); unseen values map explicitly to NaN.
- **Bonus:** 61% of test `id_31` (browser) values are unseen in train (Chrome 70/71, Safari 12). This is feature drift, to handle in Phase 3.

### [Phase 2] Accuracy and the 0.5 threshold mislead
- **Fact:** at 0.5 the time-split model catches 34% of fraud with 97.3% accuracy, against 96.6% for "always legit". At FPR = 1% it catches 43%; reviewing the top 1% of transactions catches 25% at 86% precision.
- **Lesson:** report ROC-AUC, PR-AUC (against the 3.5% base rate) and operating points. Choosing the threshold is a business decision (Phase 7).

### [Phase 3] Adversarial validation with an ID column gives AUC 1.0
- **Symptom:** the train-vs-test classifier scored AUC = 1.0000, with 99.97% of its gain from `TransactionID`.
- **Diagnosis:** IDs and timestamps increase monotonically and test comes after train, so one split separates the sets perfectly.
- **Fix:** drop the trivial giveaways first. The real adversarial AUC was 0.91.

### [Phase 3] Dropping drifting features hurt
- **What I did:** recursive adversarial elimination. AUC went 0.91 → 0.82 after dropping 10 features, then plateaued at 0.80 after dropping 50.
- **Symptom:** the fraud model got worse. Dropping the top 10 cost −0.004 on the time split and −0.0045 on the private LB; dropping the top 50 cost −0.008 and −0.005.
- **Diagnosis:** the drifting features (`id_31` browser version, D-column counters, `C12`) are also predictive. Drift is spread thinly over hundreds of V/C columns, so it can't be removed anyway.
- **Lesson:** adversarial validation diagnoses drift; time-based validation decides what to do about it. Drop a feature only if it drifts *and* the time split shows it hurts.
- **Interview one-liner:** "Adversarial validation found the browser-version feature was 31% of what separates train from test. But removing drifting features cost half a point on the leaderboard, because drift and signal live in the same features."

### [Phase 3] "Normalising" the D columns increased drift
- **What I did:** applied the popular `D1n = day − D1` trick, expecting it to remove time drift.
- **Symptom:** single-feature adversarial AUC rose for every D column (D1: 0.54 → 0.91).
- **Diagnosis:** raw D1 ("days since the card was first seen") has a stable distribution. D1n is the card's *start date*, an identifier: 70.7% of test rows come from cards first seen after training ended.
- **Fix:** don't use D1n as a drift fix. Use it as an ingredient of a user ID (Phase 5), which is how the winning solutions used it.
- **Interview one-liner:** "I tested a popular feature trick before trusting it, and it did the opposite of what the forums claimed. Understanding *why* turned it into the key to building user IDs."

### [Phase 4] Fixing the imbalance didn't improve ranking, but undersampling made everything faster
- **What I did:** compared class weights, undersampling (1:1 to 1:10), oversampling and SMOTE on the time split.
- **Result:** balanced `scale_pos_weight` was slightly worse (0.900 vs 0.902). Undersampling 1:5 was slightly *better* (0.907) on 1/5 of the data, 2.3× faster. Averaging 5 undersampled models reached private LB 0.9074, the best so far.
- **Diagnosis:** AUC is a ranking metric and boosting already focuses on hard examples. Most legitimate rows are redundant.
- **Interview one-liner:** "Class weights didn't help AUC. Undersampling the majority class 1:5 lost nothing, cut training time by more than half, and averaging five different samples beat the full-data model."

### [Phase 4] SMOTE needed imputation and then hurt
- **Symptom:** `ValueError: Input X contains NaN`. After median imputation, SMOTE cost −0.008 AUC versus the same features without SMOTE.
- **Diagnosis:** imputation erases the missingness signal (Phase 1). Interpolating across 400 heavy-tailed, sparse dimensions doesn't produce realistic fraud.
- **Interview one-liner:** "SMOTE is built for dense, low-dimensional data. On 400 sparse tabular features with a GBDT, it made things worse."

### [Phase 4] Oversampling before the split inflated PR-AUC from 0.67 to 0.86
- **Diagnosis:** copies of the same fraud landed in both train and validation, so the model was graded on memorised rows.
- **Fix:** resample, impute, encode and scale inside the training fold only.

### [Phase 4] Resampling and weights wreck probability calibration
- **Symptom:** mean predicted fraud probability was 22% (balanced weights) and 9% (undersampled 1:5), against a true rate of 3.4%.
- **Fix:** prior correction `p = βp / (βp − p + 1)`, where β is the legitimate-row sampling rate. The mean went to 3.0% and the Brier score 0.0301 → 0.0223, with AUC unchanged because the correction is monotonic.
- **Interview one-liner:** "If the business uses the score as a probability, say expected loss = p × amount, resampling silently breaks it. I corrected for the sampling rate analytically."

### [Phase 4] Zero variance across seeds meant a frozen sample, not stability
- **Symptom:** undersampled runs gave identical scores for every seed (std = 0.0000).
- **Diagnosis:** below 200k rows LightGBM bins from all rows, so the seed stops mattering. The randomness lived in the sampling step, which I'd fixed.
- **Fix:** draw a different sample per run. True std ≈ ±0.001.

### [Phase 5] pandas 3 silently turned 12.5% of user IDs into NaN
- **What I did:** built `uid = card1.astype(str) + "_" + addr1.astype(str) + "_" + D1n.astype(str)`, the standard 2019-notebook approach.
- **Symptom:** a later cell crashed with `Input contains NaN`. Before that, everything ran.
- **Diagnosis:** in pandas 3, `astype(str)` keeps missing values missing (in pandas 2 they became `"nan"`), so any missing `addr1` or `D1` made the whole key NaN. `value_counts(dropna=False)` treated those 12.5% of rows as one "user" with 137k transactions, and `groupby` silently dropped them. Those rows had an 11.6% fraud rate.
- **Impact:** model AUC barely moved (NaN aggregates acted as a missing-addr1 flag), but a key statistic was inflated from 24% to 59%: "validation frauds whose uid already had fraud in training".
- **Fix:** `fillna(-999)` before converting, plus `assert df["uid"].notna().all()`.
- **Interview one-liner:** "A library upgrade changed how NaN converts to string, which silently merged 12% of transactions into one fake customer. The model hid it; my analysis didn't. Now I assert that keys are never null."

### [Phase 5] Fraud is labelled per account
- **Fact:** within a uid, the fraud rate is 0.0% before its first fraud and 45% after. 62% of fraudulent uids are entirely fraud. 24% of validation frauds belong to uids that already had fraud in training. Test overlaps less with train (23% of transactions from seen uids, vs 44% for validation).
- **Implication:** user-level features dominate, and random folds leak account labels (this broke target encoding, below).

### [Phase 5] Target encoding: leak, overfit, then fold leakage
- **Results (default model, card1):**
  - no TE: 0.9017
  - TE from all rows: 0.9228 (leak)
  - in-sample TE: 0.8852 (overfit)
  - random out-of-fold TE: 0.8955 (still hurts)
  - time-ordered TE: 0.9023 (neutral)
- **Diagnosis:** random folds share compromised accounts across folds, the same leak as a random validation split.
- **Lesson:** the encoding must respect the validation structure. Even done correctly it added nothing here.

### [Phase 5] Half of the uid-aggregate gain comes from future transactions
- **What I did:** compared global uid aggregates (computed over the account's past *and* future) against past-only (point-in-time) versions, with identical statistics.
- **Result:** global +0.006, past-only −0.001 (0.9294 / 0.9224 vs 0.9231). Richer global statistics add another +0.006. Private LB: global 0.9186 vs past-only 0.9121.
- **Lesson:** Kaggle rewards transductive features. In production that's training-serving skew. Real systems use point-in-time velocity features from a feature store.
- **Interview one-liner:** "My best features were partly a Kaggle artefact. I quantified it: +0.006 AUC came from information a real-time system can't have."

### [Phase 5] uid averaging hurt
- **What I did:** averaged predictions within each uid (a popular trick from the winning solution).
- **Result:** PR-AUC 0.646 → 0.594 locally; private LB 0.9186 → 0.9124.
- **Diagnosis:** our uid is approximate, and every compromised account has clean transactions before its first fraud. Averaging smears scores across both.

### [Phase 6] Early-stopping on the reported set overstated AUC, slightly
- **What I did:** (A) early-stopped on the holdout and reported its score, vs (C) chose trees on a separate window, refit, then scored the untouched holdout.
- **Result:** A 0.9352 vs C 0.9340 (+0.0012 optimism). It was small because the curve is flat near its optimum.
- **Also:** the same model scored 0.950 on the selection window and 0.916 on the holdout. Windows differ in difficulty, so only compare scores from the same window.
- **Fix:** a three-way time split (fit / es / holdout). Refit with trees scaled by the data ratio.

### [Phase 6] Hyperparameter search didn't beat a sensible default (winner's curse)
- **What I did:** a 17-config random search, selected on the es window and also scored on the holdout.
- **Result:** the baseline topped the selection window. The runner-up was −0.002 on the holdout. The best holdout configs (+0.001, within noise) ranked 4th and 9th in selection. Spearman ρ = 0.66 between windows. Only "small trees are worse" was robust.
- **Interview one-liner:** "Tuning bought nothing measurable; features bought +0.012. I tune last and lightly, and never trust the argmax of a noisy search."

### [Phase 6] XGBoost and blending didn't help; undersampling no longer did either
- **Result:** XGBoost 0.931 vs LightGBM 0.937 (possibly overfitting greedy categorical splits on high-cardinality columns). Predictions were 0.93 rank-correlated, so a blend gave no gain. With the strong model, undersampling plus bagging traded PR-AUC (−0.015) for ROC-AUC (+0.002).
- **Final model:** LightGBM, 469 features, 358 trees, 3 seeds, full data. **Private LB 0.9212** (Phase 2 baseline: 0.9031).

### [Phase 7] Threshold 0.5 left half the money on the table
- **Setup:** holdout split in time (tuning / evaluation). Assumed costs: missed fraud = amount + $15, false decline = $10.
- **Result (3 weeks, $341k of fraud):** approving everything cost $375k. Savings by policy:
  - threshold 0.5: $123k
  - F1-optimal: $166k
  - cost-optimal threshold (0.044): $251k
  - amount-aware Bayes rule (decline if p × (amt + 15) > (1 − p) × 10): **$272k**, catching 84% of fraud dollars
- **Caveat:** a 9% decline rate follows from the $10 false-decline assumption. State the assumptions and show the sensitivity.
- **Interview one-liner:** "I chose the threshold from a cost model, not 0.5 or F1. The amount-aware rule saved more than twice what the default threshold did."

### [Phase 7] Calibration drifts with the base rate
- **Symptom:** mean prediction 2.98% vs an actual 3.75% in the evaluation window (fraud rose from 3.13% in the tuning window). Isotonic calibration fitted on the tuning window only reached 3.34%.
- **Lesson:** calibration belongs to a time period. Refresh it with the model and monitor the base rate.

### [Phase 7] Tuning the threshold on the reported window overstated savings by 5%
- **Result:** tuned on the evaluation window itself: $117.7k cost. Tuned on the earlier window (honest): $123.9k.

### [Phase 7] Review capacity → staffing decision
- **Result:** at 25 reviews/day, 85% precision; at 100/day, 56% precision and 56% recall. The marginal fraud found per extra review fell $103 → $65 → $27 → $10 as the queue grew from 25 to 400 per day.
- **Also:** at a fixed threshold, the decline rate drifted 7.8% → 9.2% over six weeks while AUC stayed flat. Monitor decisions, not just AUC.

### [Phase 8] A random 1,000-level categorical ranked #1 in importance
- **What I did:** added pure-noise features (a random continuous value, and a random 1,000-level category) and compared importance measures.
- **Symptom:** the noise categorical ranked **#1 by split count and by gain**, and holdout AUC dropped 0.934 → 0.922. The noise continuous ranked #43 by split count.
- **Diagnosis:** native categorical splits group levels by training target statistics, which is overfitting through the split search. Split count is biased toward high-cardinality features.
- **Fix for measurement:** permutation importance on held-out data scored both noise features at about 0 (or slightly negative). Use SHAP or permutation importance, never split count.

### [Phase 8] The noise test exposed real categorical overfitting
- **What I did:** switched the six high-cardinality text columns (DeviceInfo has 1,786 levels) from native categoricals to integer codes.
- **Result:** holdout 0.9342 → 0.9375 (more than 4 standard deviations). Public LB 0.9498 → 0.9530; private LB 0.9212 → 0.9217. The best of the project, though the gain fades with distance from the training period.
- **Interview one-liner:** "A sanity check on feature importance turned into a model improvement. A random ID ranked #1, which made me suspect my real high-cardinality categoricals, and fixing them gained 0.003 on the holdout."

### [Phase 8] SHAP findings
- uid aggregates carry 26% of attribution (24 features); the 339 V columns 23%. `C13` is monotonic: 0–1 is risky, 10+ is safe ("little history = risky").
- Correlated C columns share credit (C1/C14 ρ = 0.88), so group them before concluding a feature is unimportant.
- Reason codes come from per-row SHAP. But SHAP explains the model, not causation, and the masked V columns can't be explained to customers.

### [Phase 9] A static model lost 0.047 AUC in 4 months; label delay costs about 0.02
- **Simulation:** a model trained on days 1–60 went 0.914 → 0.883 → 0.873 → 0.867 over the following four months. Monthly retraining with a realistic 30-day label delay recovered most of it (0.898–0.904). The impossible no-delay oracle reached 0.92.
- **Interview one-liner:** "Fraud models decay about 0.01 AUC a month here, so I'd retrain monthly. Waiting for chargebacks costs another ~0.02, which is why proxy labels such as disputes and analyst decisions matter."

### [Phase 9] Score PSI stayed flat while AUC decayed
- **Symptom:** score PSI ≤ 0.03 for most of a year, while the static model lost 0.047 AUC over the same months. Meanwhile `id_13` had PSI > 1.5 within a month, and `D15` crept from 0.003 to 0.195.
- **Diagnosis:** PSI catches input drift, not concept drift (a change in P(fraud | x)).
- **Lesson:** monitor inputs and scores daily (no labels needed), *and* delayed label-based metrics. Alert on jumps, not just levels.

### [Phase 9] The feedback loop: naive labelling of declined transactions made the next model unlearn the riskiest patterns
- **Simulation:** M1 declined the top 1% (24% of fraud). Labelling those as legitimate ("no chargeback") cut M2's PR-AUC from 0.565 to 0.519. M2's mean score on M1's top 1% fell from 0.85 to 0.52, although 85% of those are fraud.
- **Fixes:** drop declined transactions from training (matched the oracle in one step, but leaves a blind spot over time), or use exploration (a random 5% let through, inverse-propensity weighted) for unbiased measurement and fresh labels.
- **Interview one-liner:** "A fraud model changes the data it's later trained on. Never treat 'no chargeback' on a declined transaction as legitimate."
