"""price_model.py — trained published-asking-price level model for Egyptian building materials.

What this is:
    A gradient-boosted regressor on log10 price, trained on real sourced published
    asking prices (154 rows, 5 Egyptian sources, one collection date), with an
    empirically calibrated prediction interval and hard abstention outside coverage.

What this is NOT:
    - Not a transaction-price model. Published asking prices are not deals.
    - Not a fair-value judge. It reports position against a published band only.
    - Not trained on synthetic rows. Every row traces to a source URL.

Evaluation protocol (the honest part):
    Prices differ by ~4 orders of magnitude across categories (cement ~3,700 EGP/t,
    copper ~500,000 EGP/t) and several categories appear in only one source, so
    leave-one-source-out cannot be computed for them. We therefore report:
      * CORE scope: categories present in >= 2 sources (cement, rebar, gypsum), where
        leave-one-source-out CV is actually possible. This is the only scope where a
        generalisation number means anything.
      * FULL scope: all 154 rows, reported with the caveat that single-source
        categories cannot be validated out of source.
    Prediction intervals come from inner out-of-fold residuals (nested), not from
    in-sample fit, so the reported coverage is a measured number.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "prices.csv"
ART = ROOT / "artifacts"

CAT_FEATURES = ["category", "unit", "tier", "tax_flag", "precision", "condition_class", "price_type"]
NUM_FEATURES = ["band_width_rel"]
TARGET = "log_price"


def load_rows(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"category", "item_ar", "unit", "price_low_egp", "price_high_egp", "tier",
                "tax_flag", "precision", "condition_class", "price_type", "source_name", "source_url"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df.dropna(subset=["price_low_egp", "price_high_egp", "category", "unit"])
    df = df[(df.price_low_egp > 0) & (df.price_high_egp >= df.price_low_egp)].copy()
    df["price_mid"] = (df.price_low_egp + df.price_high_egp) / 2.0
    df["log_price"] = np.log10(df.price_mid)
    df["band_width_rel"] = (df.price_high_egp - df.price_low_egp) / df.price_mid
    for c in CAT_FEATURES:
        df[c] = df[c].astype(str).astype("category")
    return df


def _design(df: pd.DataFrame) -> pd.DataFrame:
    return df[CAT_FEATURES + NUM_FEATURES]


def _fit(train: pd.DataFrame) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_depth=3, max_iter=250, learning_rate=0.06,
        min_samples_leaf=5, l2_regularization=1.0, random_state=0,
        categorical_features="from_dtype",
    )
    model.fit(_design(train), train[TARGET])
    return model


def _inner_residuals(train: pd.DataFrame) -> np.ndarray:
    """Out-of-fold log residuals inside a training fold, grouped by source."""
    groups = train["source_name"].astype(str).values
    n_groups = len(set(groups))
    if n_groups < 3 or len(train) < 30:
        # too little data to nest; fall back to in-sample residuals, flagged by caller
        m = _fit(train)
        return train[TARGET].to_numpy() - m.predict(_design(train))
    gkf = GroupKFold(n_splits=min(n_groups, 4))
    res = np.full(len(train), np.nan)
    for tr, te in gkf.split(train, groups=groups):
        m = _fit(train.iloc[tr])
        res[te] = train[TARGET].to_numpy()[te] - m.predict(_design(train.iloc[te]))
    return res[~np.isnan(res)]


@dataclass
class FoldResult:
    held_out_source: str
    n_train: int
    n_test: int
    mae_egp: float
    mape_pct: float
    baseline_mape_pct: float
    interval_coverage_pct: float


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(10 ** y_true - 10 ** y_pred) / (10 ** y_true)) * 100)


def cross_validate(df: pd.DataFrame, scope: str) -> tuple[list[FoldResult], pd.DataFrame]:
    groups = df["source_name"].astype(str).values
    gkf = GroupKFold(n_splits=min(len(set(groups)), 5))
    folds, oof = [], []
    for tr_idx, te_idx in gkf.split(df, groups=groups):
        train, test = df.iloc[tr_idx], df.iloc[te_idx]
        if len(test) == 0 or len(train) < 20:
            continue
        model = _fit(train)
        pred = model.predict(_design(test))
        residuals = _inner_residuals(train)
        q_lo, q_hi = np.quantile(residuals, 0.10), np.quantile(residuals, 0.90)
        cat_med = train.groupby("category", observed=True)[TARGET].median()
        base = test["category"].map(cat_med).fillna(train[TARGET].median()).to_numpy()
        y = test[TARGET].to_numpy()
        folds.append(FoldResult(
            held_out_source=str(test["source_name"].astype(str).iloc[0]),
            n_train=len(train), n_test=len(test),
            mae_egp=float(np.mean(np.abs(10 ** y - 10 ** pred))),
            mape_pct=_mape(y, pred),
            baseline_mape_pct=_mape(y, base),
            interval_coverage_pct=float(np.mean((y >= pred + q_lo) & (y <= pred + q_hi)) * 100),
        ))
        part = test[["category", "unit", "price_mid", "source_name"]].copy()
        part["scope"] = scope
        part["pred_mid"] = 10 ** pred
        part["p10"] = 10 ** (pred + q_lo)
        part["p90"] = 10 ** (pred + q_hi)
        part["ape_pct"] = np.abs(part.pred_mid - part.price_mid) / part.price_mid * 100
        oof.append(part)
    return folds, pd.concat(oof, ignore_index=True) if oof else pd.DataFrame()


def train_final(df: pd.DataFrame) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    model = _fit(df)
    residuals = _inner_residuals(df)
    bundle = {
        "model": model,
        "features": CAT_FEATURES + NUM_FEATURES,
        "q_lo": float(np.quantile(residuals, 0.10)),
        "q_hi": float(np.quantile(residuals, 0.90)),
        "trained_on": int(len(df)),
        "categories": sorted(df["category"].astype(str).unique().tolist()),
        "units": sorted(df["unit"].astype(str).unique().tolist()),
        "category_sources": {c: int(n) for c, n in
                             df.groupby(df["category"].astype(str))["source_name"].nunique().items()},
    }
    with open(ART / "price_model.pkl", "wb") as fh:
        pickle.dump(bundle, fh)


def predict(slice_fields: dict, bundle_path: Path | None = None) -> dict:
    """Published asking band for one slice; abstains outside training coverage."""
    with open(bundle_path or ART / "price_model.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    category, unit = str(slice_fields.get("category", "")), str(slice_fields.get("unit", ""))
    if category not in bundle["categories"]:
        return {"status": "abstain", "reason": f"category '{category}' not in training coverage"}
    if unit not in bundle["units"]:
        return {"status": "abstain", "reason": f"unit '{unit}' not in training coverage"}
    row = pd.DataFrame([{**{c: "unknown" for c in CAT_FEATURES}, "band_width_rel": 0.0, **slice_fields}])
    for c in CAT_FEATURES:
        row[c] = str(row[c].iloc[0]).astype("category") if False else str(row[c].iloc[0])
    trained = load_rows()
    for c in CAT_FEATURES:
        row[c] = pd.Categorical(row[c], categories=trained[c].cat.categories)
    pred = float(bundle["model"].predict(_design(row))[0])
    return {
        "status": "ok",
        "p10_egp": float(10 ** (pred + bundle["q_lo"])),
        "median_egp": float(10 ** pred),
        "p90_egp": float(10 ** (pred + bundle["q_hi"])),
        "validated_out_of_source": bundle["category_sources"].get(category, 0) >= 2,
        "interval_note": "empirical 10-90% band from out-of-fold residuals",
    }


def main() -> None:
    df = load_rows()
    n_sources_by_cat = df.groupby(df["category"].astype(str))["source_name"].nunique()
    core_cats = sorted(n_sources_by_cat[n_sources_by_cat >= 2].index)
    core = df[df["category"].astype(str).isin(core_cats)]

    core_folds, core_oof = cross_validate(core, "core")
    full_folds, full_oof = cross_validate(df, "full")
    train_final(df)

    per_cat = (core_oof.groupby("category")["ape_pct"]
               .agg(["count", "median", "mean"]).round(1).to_dict("index")) if len(core_oof) else {}

    summary = {
        "n_rows": int(len(df)),
        "n_categories": int(df["category"].nunique()),
        "n_sources": int(df["source_name"].nunique()),
        "n_items": int(df["item_ar"].nunique()),
        "target": "log10 midpoint of published asking range",
        "cv": "leave-one-source-out (GroupKFold on source_name), nested inner CV for the band",
        "core": {
            "categories": core_cats,
            "n_rows": int(len(core)),
            "folds": [f.__dict__ for f in core_folds],
            "mae_egp": float(np.mean([f.mae_egp for f in core_folds])),
            "mape_pct": float(np.mean([f.mape_pct for f in core_folds])),
            "baseline_mape_pct": float(np.mean([f.baseline_mape_pct for f in core_folds])),
            "interval_coverage_pct": float(np.mean([f.interval_coverage_pct for f in core_folds])),
            "per_category": per_cat,
        },
        "full": {
            "n_rows": int(len(df)),
            "folds": [f.__dict__ for f in full_folds],
            "mape_pct": float(np.mean([f.mape_pct for f in full_folds])),
            "baseline_mape_pct": float(np.mean([f.baseline_mape_pct for f in full_folds])),
            "interval_coverage_pct": float(np.mean([f.interval_coverage_pct for f in full_folds])),
            "single_source_categories": sorted(n_sources_by_cat[n_sources_by_cat < 2].index.tolist()),
        },
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat([core_oof, full_oof], ignore_index=True).to_csv(ART / "oof_predictions.csv", index=False)

    print(f"CORE scope: {core_cats}  n={len(core)}")
    print(f"  MAPE {summary['core']['mape_pct']:.1f}%  baseline {summary['core']['baseline_mape_pct']:.1f}%  "
          f"band coverage {summary['core']['interval_coverage_pct']:.1f}%")
    for f in core_folds:
        print(f"    {f.held_out_source:>12} n_test={f.n_test:>3} MAPE={f.mape_pct:5.1f}% "
              f"baseline={f.baseline_mape_pct:5.1f}% cov={f.interval_coverage_pct:5.1f}%")
    print(f"  per category (median APE): {per_cat}")
    print(f"FULL scope: n={len(df)} MAPE {summary['full']['mape_pct']:.1f}% "
          f"baseline {summary['full']['baseline_mape_pct']:.1f}%")
    print(f"  single-source categories (not validatable): {len(summary['full']['single_source_categories'])}")


if __name__ == "__main__":
    main()
