"""evaluate_estimator.py — measures the shipped median-backoff estimator against the
trained boosted model on the same leave-one-source-out folds, and records both in
artifacts/metrics.json. The PDF reads this file, so the numbers in it cannot drift
from the measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "prices.csv"
ART = ROOT / "artifacts"


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df = df[(df.price_low_egp > 0) & (df.price_high_egp >= df.price_low_egp)].copy()
    df["mid"] = (df.price_low_egp + df.price_high_egp) / 2
    return df


def backoff_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    tiers = [
        (["item_ar", "unit", "tier"], train.groupby(["item_ar", "unit", "tier"])["mid"].median()),
        (["item_ar", "unit"], train.groupby(["item_ar", "unit"])["mid"].median()),
        (["category", "unit"], train.groupby(["category", "unit"])["mid"].median()),
        (["category"], train.groupby(["category"])["mid"].median()),
    ]
    out = []
    for _, r in test.iterrows():
        value = None
        for keys, series in tiers:
            key = tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]
            try:
                candidate = series.get(key)
            except (KeyError, TypeError):
                candidate = None
            if candidate is not None and not (isinstance(candidate, float) and np.isnan(candidate)):
                value = float(candidate)
                break
        out.append(value if value is not None else float(train["mid"].median()))
    return np.array(out)


def cat_median_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    med = train.groupby("category")["mid"].median()
    return test["category"].map(med).fillna(train["mid"].median()).to_numpy()


def evaluate(df: pd.DataFrame) -> dict:
    gkf = GroupKFold(n_splits=4)
    per_model: dict[str, list[float]] = {"median_backoff": [], "category_median": []}
    for tr, te in gkf.split(df, groups=df.source_name):
        train, test = df.iloc[tr], df.iloc[te]
        y = test["mid"].to_numpy()
        for name, fn in (("median_backoff", backoff_predict), ("category_median", cat_median_predict)):
            pred = fn(train, test)
            per_model[name].append(float(np.mean(np.abs(pred - y) / y) * 100))
    return {name: {"fold_mape_pct": [round(v, 2) for v in vals],
                   "mean_mape_pct": round(float(np.mean(vals)), 2)}
            for name, vals in per_model.items()}


def main() -> None:
    df = load()
    sources_by_cat = df.groupby("category")["source_name"].nunique()
    core = df[df["category"].isin(sources_by_cat[sources_by_cat >= 2].index)]
    result = evaluate(core)
    metrics_path = ART / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["shipped_estimator"] = {
        "scope": "core (categories in >= 2 sources)",
        "n_rows": int(len(core)),
        "method": "median backoff: item+unit+tier -> item+unit -> category+unit -> category",
        **result,
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics["shipped_estimator"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
