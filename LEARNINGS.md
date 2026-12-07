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

