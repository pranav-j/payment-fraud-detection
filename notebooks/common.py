"""Shared helpers for the phase notebooks.

Everything here was introduced (and explained) in an earlier notebook:
- to_category / make_categories: Phase 2, section 2 (one shared vocabulary for train and test)
- time_split: Phase 2, section 4 (train on the past, validate on the future)
- multi_seed: Phase 2, section 5 (compare experiments over several seeds, not one run)
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

DATA = "../data/processed"
RAW = "../data/raw"
SUBS = "../submissions"
DAY = 24 * 60 * 60
DROP_ALWAYS = ["isFraud", "TransactionDT", "TransactionID"]  # target + absolute time/ID (Phase 2)


def load():
    train = pd.read_parquet(f"{DATA}/train.parquet")
    test = pd.read_parquet(f"{DATA}/test.parquet")
    return train, test


def make_categories(df, cols):
    return {c: sorted(df[c].dropna().unique()) for c in cols}


def to_category(df, categories):
    """Encode text columns with a fixed vocabulary. Unseen values become NaN."""
    df = df.copy()
    for c, cats in categories.items():
        df[c] = pd.Categorical(df[c].where(df[c].isin(cats)), categories=cats)
    return df


def time_split(train, q=0.8):
    """Boolean masks: first q of the timeline for training, the rest for validation."""
    cut = train["TransactionDT"].quantile(q)
    is_tr = train["TransactionDT"] < cut
    return is_tr, ~is_tr


def multi_seed(X_tr, y_tr, X_va, y_va, params=None, seeds=range(3), fit_kwargs=None):
    """Fit one LightGBM per seed. Returns (per-seed scores, seed-averaged predictions, last model)."""
    params = params or {}
    rows, preds = [], []
    for s in seeds:
        m = lgb.LGBMClassifier(verbose=-1, random_state=s, **params)
        m.fit(X_tr, y_tr, **(fit_kwargs or {}))
        p = m.predict_proba(X_va)[:, 1]
        preds.append(p)
        rows.append({"seed": s, "roc_auc": roc_auc_score(y_va, p), "pr_auc": average_precision_score(y_va, p)})
    return pd.DataFrame(rows), np.mean(preds, axis=0), m


def summarize(scores):
    """One-line mean ± std summary of a multi_seed result."""
    return {"roc_auc": scores["roc_auc"].mean(), "roc_std": scores["roc_auc"].std(),
            "pr_auc": scores["pr_auc"].mean(), "pr_std": scores["pr_auc"].std()}


def write_submission(test, preds, name):
    sub = pd.read_csv(f"{RAW}/sample_submission.csv")
    assert (sub["TransactionID"].values == test["TransactionID"].values).all(), "row order mismatch"
    sub["isFraud"] = preds
    path = f"{SUBS}/{name}.csv"
    sub.to_csv(path, index=False)
    return path
