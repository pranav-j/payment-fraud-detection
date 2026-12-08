"""Shared helpers for the phase notebooks.

From Phase 3 on, notebooks import these (`from common import load, time_split, ...`) so the same
code isn't retyped in every phase. Everything here was introduced (and explained) in an earlier notebook:
- to_category / make_categories: Phase 2, section 2 (one shared vocabulary for train and test)
- time_split: Phase 2, section 4 (train on the past, validate on the future)
- multi_seed: Phase 2, section 5 (compare experiments over several seeds, not one run)

Terms used below (score, seed, ROC-AUC, PR-AUC...) are explained in GLOSSARY.md at the repo root.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

# Folder paths, relative to the notebooks/ folder (where the notebooks run from)
DATA = "../data/processed"   # cleaned parquet files written by Phase 1 and Phase 5
RAW = "../data/raw"          # the original Kaggle CSVs
SUBS = "../submissions"      # CSV files to upload to Kaggle
DAY = 24 * 60 * 60           # seconds in a day; TransactionDT is in seconds, so TransactionDT // DAY = day number

# Columns that must never be used as model inputs:
# - isFraud is the label (the answer). Giving it to the model would be cheating.
# - TransactionDT (time) and TransactionID only ever increase, so every test value is outside the
#   training range and nothing learned from them carries over to the future (Phase 2).
DROP_ALWAYS = ["isFraud", "TransactionDT", "TransactionID"]


def load():
    """Load the cleaned train and test tables saved by Phase 1."""
    train = pd.read_parquet(f"{DATA}/train.parquet")
    test = pd.read_parquet(f"{DATA}/test.parquet")
    return train, test


def make_categories(df, cols):
    """Build the vocabulary: for each text column, the sorted list of values seen in df.

    Example: {"card4": ["american express", "discover", "mastercard", "visa"], ...}
    Build it once (from train) and reuse it everywhere, so a value gets the same code in every table.
    """
    return {c: sorted(df[c].dropna().unique()) for c in cols}


def to_category(df, categories):
    """Encode text columns with a fixed vocabulary. Unseen values become NaN.

    `categories` is the output of make_categories(). A value that isn't in the vocabulary
    (e.g. a browser version that only appears in test) is turned into NaN (missing) on purpose,
    because the model has never seen it and can't have learned anything about it.
    """
    df = df.copy()  # don't modify the caller's DataFrame
    for c, cats in categories.items():
        # .where(isin) keeps known values and replaces unknown ones with NaN;
        # pd.Categorical then stores each value as a small integer code from the fixed list.
        df[c] = pd.Categorical(df[c].where(df[c].isin(cats)), categories=cats)
    return df


def time_split(train, q=0.8):
    """Boolean masks: first q of the timeline for training, the rest for validation.

    q=0.8 means: find the moment 80% of the way through the timeline (the 0.8 quantile of
    TransactionDT). Rows before it are for training, rows after it are for validation.
    Returns two True/False columns; use them like train[is_tr] and train[is_va].
    """
    cut = train["TransactionDT"].quantile(q)
    is_tr = train["TransactionDT"] < cut
    return is_tr, ~is_tr  # ~ flips True/False, so validation = "not training"


def multi_seed(X_tr, y_tr, X_va, y_va, params=None, seeds=range(3), fit_kwargs=None):
    """Fit one LightGBM per seed. Returns (per-seed scores, seed-averaged predictions, last model).

    Why: LightGBM has some randomness (even with default settings), so one run can be lucky or
    unlucky by about ±0.0015 ROC-AUC. Training with several seeds and looking at the mean and the
    spread tells us whether a difference between two experiments is real or noise.

    X_tr, y_tr: training features and labels.  X_va, y_va: validation features and labels.
    params:     LightGBM settings (None = defaults).  seeds: which random seeds to use (3 by default).
    fit_kwargs: extra arguments passed to .fit(), e.g. early stopping.
    """
    params = params or {}
    rows, preds = [], []
    for s in seeds:
        m = lgb.LGBMClassifier(verbose=-1, random_state=s, **params)  # verbose=-1 silences training logs
        m.fit(X_tr, y_tr, **(fit_kwargs or {}))
        p = m.predict_proba(X_va)[:, 1]  # column 1 = the model's fraud probability for each validation row
        preds.append(p)
        # Grade this seed's predictions against the true validation labels
        rows.append({"seed": s, "roc_auc": roc_auc_score(y_va, p), "pr_auc": average_precision_score(y_va, p)})
    # np.mean(preds, axis=0) averages the seeds' predictions row by row (a small ensemble)
    return pd.DataFrame(rows), np.mean(preds, axis=0), m


def summarize(scores):
    """One-line mean ± std summary of a multi_seed result.

    mean = the typical score; std = how much it moved between seeds (the noise level).
    """
    return {"roc_auc": scores["roc_auc"].mean(), "roc_std": scores["roc_auc"].std(),
            "pr_auc": scores["pr_auc"].mean(), "pr_std": scores["pr_auc"].std()}


def write_submission(test, preds, name):
    """Write a Kaggle submission CSV: one fraud probability per test TransactionID."""
    sub = pd.read_csv(f"{RAW}/sample_submission.csv")
    # Kaggle matches predictions to transactions by row, so the order must be identical
    assert (sub["TransactionID"].values == test["TransactionID"].values).all(), "row order mismatch"
    sub["isFraud"] = preds
    path = f"{SUBS}/{name}.csv"
    sub.to_csv(path, index=False)
    return path
