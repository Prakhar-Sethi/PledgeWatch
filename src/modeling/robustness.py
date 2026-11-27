"""
Phase 3D: Robustness Analyses
Checks that the headline comparisons survive resampling, retraining noise,
a different evaluation period, and removal of the market-wide COVID crash.
All outputs go to data/processed/robustness/ as CSV.

  paired_bootstrap.csv  paired test-set bootstrap differences (2,000 draws)
  seeds.csv             M2 / M4 / M8 retrained with 10 seeds
  walk_forward.csv      expanding-window folds testing 2021, 2022, 2023-24H1
  covid_excluded.csv    M2 / M4 retrained without COVID-window quarters
  subgroups.csv         test metrics for pledged vs. unpledged firm-quarters
  onsets.csv            per-company crash-onset detection in the test period
  pledge_coverage.csv   rows / crash rate by year and pledge-disclosure status
  pledge_observed_training.csv  M1/M2 trained only on pledge-disclosed rows

Run after evaluate.py (needs test_scores.parquet) and train_timeseries.py
(M6 scores are included in the paired bootstrap if present). Do not run in
the same process as train_timeseries.py (torch + xgboost OpenMP clash).
"""

import re
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import PROCESSED_DIR, MODELS_DIR, RANDOM_SEED
from src.utils.helpers import logger, update_progress
from src.modeling.train import (PLEDGE_FEATURES, PRICE_FIN_FEATURES, TONE_FEATURES,
                                KMP_FEATURES, XGB_PARAMS, XGB_GRID)
from src.modeling.evaluate import precision_at_top_k

OUT_DIR = PROCESSED_DIR / "robustness"
N_BOOT = 2000
SEEDS = list(range(10))
FEATURE_SETS = {
    "M2": PLEDGE_FEATURES + PRICE_FIN_FEATURES,
    "M4": PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES,
    "M8": PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES + KMP_FEATURES,
}
MODEL_FILES = {"M2": "M2_pledge_price_fin", "M4": "M4_full", "M8": "M8_full_plus_kmp"}
FIXED_CONFIG = {"max_depth": 4, "min_child_weight": 1}
# Quarters whose 182-day label window contains the March 2020 market bottom
COVID_QUARTERS = {"2019Q3", "2019Q4"}


def q_end(q: str) -> pd.Timestamp:
    m = re.match(r"(\d{4})Q([1-4])", str(q))
    return pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q").end_time.normalize()


def selected_config(model_name: str) -> dict:
    """Tree-complexity config chosen on validation by train.py."""
    with open(MODELS_DIR / f"{model_name}.pkl", "rb") as f:
        return pickle.load(f).get("selected_config", {})


def fit_xgb(tr: pd.DataFrame, va: pd.DataFrame, feats: list, seed: int = RANDOM_SEED,
            config: dict = None):
    feats = [f for f in feats if f in tr.columns]
    med = tr[feats].median()
    ytr = tr["crash_label"].values
    params = XGB_PARAMS.copy()
    params.update(config or {})
    params["random_state"] = seed
    params["scale_pos_weight"] = float((ytr == 0).sum()) / max(1, (ytr == 1).sum())
    params.pop("use_label_encoder", None)
    m = XGBClassifier(**params)
    m.fit(tr[feats].fillna(med), ytr,
          eval_set=[(va[feats].fillna(med), va["crash_label"].values)], verbose=False)
    return m, feats, med


def fit_best_xgb(tr: pd.DataFrame, va: pd.DataFrame, feats: list):
    """Grid from train.py, selected on this validation set's AUC-PR."""
    best = None
    for cfg in XGB_GRID:
        m, f, med = fit_xgb(tr, va, feats, config=cfg)
        ap = average_precision_score(va["crash_label"].values, predict(m, f, med, va))
        if best is None or ap > best[0]:
            best = (ap, m, f, med, cfg)
    return best[1], best[2], best[3], best[4]


def predict(m, feats, med, df):
    return m.predict_proba(df[feats].fillna(med).fillna(0))[:, 1]


def metrics(y, s) -> dict:
    return {"n": len(y), "positives": int(y.sum()),
            "auc_roc": round(roc_auc_score(y, s), 4),
            "auc_pr": round(average_precision_score(y, s), 4),
            "precision_top10pct": round(precision_at_top_k(y, s, 0.10), 4)}


def paired_bootstrap(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    test = df[df["split"] == "test"]
    wide = scores.pivot_table(index=["nse_symbol", "quarter"], columns="model",
                              values="score").reindex(
        pd.MultiIndex.from_frame(test[["nse_symbol", "quarter"]]))
    y = test["crash_label"].values
    pairs = [
        ("M2_pledge_price_fin", "M1_pledge_only", "add market features"),
        ("M4_full", "M5_baseline_no_tone", "add LLM tone"),
        ("M8_full_plus_kmp", "M4_full", "add resignations"),
        ("M6_gru_timeseries", "M4_full", "GRU vs XGBoost"),
        ("M2_pledge_price_fin", "B1_logistic_regression", "XGBoost vs logistic regression"),
        ("M2_pledge_price_fin", "B2_random_forest", "XGBoost vs random forest"),
        ("M2_pledge_price_fin", "B3_rule_volatility", "XGBoost vs volatility rule"),
        ("M1_pledge_only", "B4_rule_pledge", "pledge model vs pledge rule"),
    ]
    pairs = [p for p in pairs if p[0] in wide.columns and p[1] in wide.columns]
    rng = np.random.RandomState(RANDOM_SEED)
    draws = {p[:2]: ([], []) for p in pairs}
    for _ in range(N_BOOT):
        i = rng.randint(0, len(y), len(y))
        if y[i].sum() in (0, len(i)):
            continue
        for a, b, _ in pairs:
            sa, sb = wide[a].values[i], wide[b].values[i]
            draws[(a, b)][0].append(roc_auc_score(y[i], sa) - roc_auc_score(y[i], sb))
            draws[(a, b)][1].append(average_precision_score(y[i], sa) - average_precision_score(y[i], sb))
    rows = []
    for a, b, label in pairs:
        r, p = draws[(a, b)]
        sa, sb = wide[a].values, wide[b].values
        rows.append({
            "comparison": f"{a} - {b}", "meaning": label,
            "d_auc_roc": round(roc_auc_score(y, sa) - roc_auc_score(y, sb), 4),
            "d_auc_roc_lo": round(np.percentile(r, 2.5), 4),
            "d_auc_roc_hi": round(np.percentile(r, 97.5), 4),
            "d_auc_pr": round(average_precision_score(y, sa) - average_precision_score(y, sb), 4),
            "d_auc_pr_lo": round(np.percentile(p, 2.5), 4),
            "d_auc_pr_hi": round(np.percentile(p, 97.5), 4),
            "p_auc_roc_le_0": round(float(np.mean(np.array(r) <= 0)), 4),
        })
    return pd.DataFrame(rows)


def seed_runs(df: pd.DataFrame) -> pd.DataFrame:
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    rows = []
    for seed in SEEDS:
        for name, feats in FEATURE_SETS.items():
            cfg = selected_config(MODEL_FILES[name])
            for label, c in [("validation-selected", cfg), ("fixed depth-4 (midterm)", FIXED_CONFIG)]:
                m, f, med = fit_xgb(tr, va, feats, seed, c)
                rows.append({"seed": seed, "model": name, "config": label,
                             "max_depth": c.get("max_depth"), "min_child_weight": c.get("min_child_weight"),
                             "best_iteration": m.best_iteration,
                             **metrics(te["crash_label"].values, predict(m, f, med, te))})
    return pd.DataFrame(rows)


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["split"] != "censored"].copy()
    d["q_end"] = d["quarter"].map(q_end)
    d["w_end"] = d["q_end"] + pd.Timedelta(days=182)
    folds = [("2021", "2021-01-01", "2021-12-31"),
             ("2022", "2022-01-01", "2022-12-31"),
             ("2023-24H1", "2023-01-01", "2024-06-30")]
    rows = []
    for name, start, end in folds:
        t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
        v0 = t0 - pd.DateOffset(years=1)          # one-year inner validation
        test = d[(d["q_end"] >= t0) & (d["q_end"] <= t1)]
        val = d[(d["q_end"] >= v0) & (d["q_end"] < t0) & (d["w_end"] <= t0)]
        train = d[(d["q_end"] < v0) & (d["w_end"] <= v0)]
        y = test["crash_label"].values
        base = {"fold": name, "train_rows": len(train), "train_end": str(train["quarter"].max()),
                "val_rows": len(val), "test_base_rate": round(y.mean(), 4)}
        for mname, feats in [("M2", FEATURE_SETS["M2"]), ("M4", FEATURE_SETS["M4"])]:
            # Tune inside the fold: the main validation years are test years here.
            m, f, med, cfg = fit_best_xgb(train, val, feats)
            rows.append({**base, "model": mname, "max_depth": cfg["max_depth"],
                         "min_child_weight": cfg["min_child_weight"],
                         **metrics(y, predict(m, f, med, test))})
        rows.append({**base, "model": "B3_rule_volatility",
                     **metrics(y, test["price_volatility_60d"].fillna(
                         train["price_volatility_60d"].median()).values)})
    return pd.DataFrame(rows)


def covid_excluded(df: pd.DataFrame) -> pd.DataFrame:
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    tr_x = tr[~tr["quarter"].isin(COVID_QUARTERS)]
    rows = []
    for name in ["M2", "M4"]:
        for label, t in [("full train", tr), ("COVID quarters removed", tr_x)]:
            m, f, med = fit_xgb(t, va, FEATURE_SETS[name], config=selected_config(MODEL_FILES[name]))
            rows.append({"model": name, "training": label, "train_rows": len(t),
                         "train_positives": int(t["crash_label"].sum()),
                         **metrics(te["crash_label"].values, predict(m, f, med, te))})
    return pd.DataFrame(rows)


def subgroups(df: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    test = df[df["split"] == "test"][["nse_symbol", "quarter", "crash_label", "pledge_pct_promoter"]]
    rows = []
    for model in ["M1_pledge_only", "M2_pledge_price_fin", "M4_full", "B3_rule_volatility",
                  "B4_rule_pledge"]:
        s = scores[scores["model"] == model][["nse_symbol", "quarter", "score"]]
        t = test.merge(s, on=["nse_symbol", "quarter"])
        for label, mask in [("pledge > 0", t["pledge_pct_promoter"].fillna(0) > 0),
                            ("pledge = 0 or missing", t["pledge_pct_promoter"].fillna(0) <= 0)]:
            g = t[mask]
            if g["crash_label"].nunique() < 2:
                continue
            rows.append({"model": model, "group": label,
                         "base_rate": round(g["crash_label"].mean(), 4),
                         **metrics(g["crash_label"].values, g["score"].values)})
    return pd.DataFrame(rows)


def onsets(df: pd.DataFrame, scores: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Crash onset = a positive test row whose previous quarter was negative
    (or absent). Report the share of onsets flagged in the onset quarter and
    in the quarter before it, at the validation-chosen threshold and at the
    top-decile cut-off."""
    full = df[["nse_symbol", "quarter", "split", "crash_label"]].copy()
    full["qkey"] = full["quarter"].map(lambda q: int(q[:4]) * 4 + int(q[-1]) - 1)
    full = full.sort_values(["nse_symbol", "qkey"])
    full["prev_label"] = full.groupby("nse_symbol")["crash_label"].shift(1)
    full["prev_gap"] = full["qkey"] - full.groupby("nse_symbol")["qkey"].shift(1)
    onset = full[(full["split"] == "test") & (full["crash_label"] == 1) &
                 ((full["prev_label"] != 1) | (full["prev_gap"] != 1))]
    rows = []
    for model in ["M2_pledge_price_fin", "M4_full", "M6_gru_timeseries", "B1_logistic_regression"]:
        s = scores[scores["model"] == model]
        if s.empty:
            continue
        r = results[results["model"] == model]
        thr = r["threshold_val_f1"].iloc[0] if len(r) and pd.notna(r["threshold_val_f1"].iloc[0]) else None
        top = s["score"].quantile(0.90)
        o = onset.merge(s[["nse_symbol", "quarter", "score"]], on=["nse_symbol", "quarter"])
        row = {"model": model, "onsets": len(o), "top10pct_cutoff": round(top, 4),
               "flagged_top10pct": int((o["score"] >= top).sum())}
        if thr is not None:
            row.update({"val_threshold": thr, "flagged_val_threshold": int((o["score"] >= thr).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def pledge_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Rows and crash rate by year and pledge-disclosure status. The scraped
    XBRL pledge field only exists from 2018 onward, so pledge availability is
    confounded with calendar time; this table makes that visible."""
    d = df[df["split"].isin(["train", "val", "test"])].copy()
    d["year"] = d["quarter"].str[:4]
    p = d["pledge_pct_total"]
    d["pledge_status"] = np.where(p.isna(), "missing", np.where(p > 0, "pledged", "zero"))
    g = d.groupby(["year", "pledge_status"])["crash_label"].agg(rows="size", crash_rate="mean")
    return g.round(4).reset_index()


def pledge_observed_training(df: pd.DataFrame) -> pd.DataFrame:
    """Retrain M1/M2 using only training rows that have a pledge disclosure,
    removing the era signal carried by missing-vs-zero pledge values."""
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    rows = []
    for name, feats in [("M1", PLEDGE_FEATURES), ("M2", FEATURE_SETS["M2"])]:
        for label, t in [("all training rows", tr),
                         ("pledge-disclosed rows only", tr[tr["pledge_pct_total"].notna()])]:
            m, f, med, cfg = fit_best_xgb(t, va, feats)
            rows.append({"model": name, "training": label, "train_rows": len(t),
                         "train_positives": int(t["crash_label"].sum()),
                         "first_quarter": str(t["quarter"].min()),
                         "max_depth": cfg["max_depth"], "min_child_weight": cfg["min_child_weight"],
                         **metrics(te["crash_label"].values, predict(m, f, med, te))})
    return pd.DataFrame(rows)


def run_phase_3d():
    logger.info("=== PHASE 3D: Robustness Analyses ===")
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "master_dataset.parquet")
    scores = pd.read_parquet(PROCESSED_DIR / "test_scores.parquet")
    m6_path = PROCESSED_DIR / "m6_test_scores.parquet"
    if m6_path.exists():
        m6 = pd.read_parquet(m6_path).rename(columns={"m6_score": "score"})
        m6["model"] = "M6_gru_timeseries"
        scores = pd.concat([scores[scores["model"] != "M6_gru_timeseries"],
                            m6[["model", "score", "nse_symbol", "quarter", "crash_label"]]],
                           ignore_index=True)
    results = pd.read_csv(PROCESSED_DIR / "results_table.csv")

    outputs = {
        "paired_bootstrap": lambda: paired_bootstrap(df, scores),
        "seeds": lambda: seed_runs(df),
        "walk_forward": lambda: walk_forward(df),
        "covid_excluded": lambda: covid_excluded(df),
        "subgroups": lambda: subgroups(df, scores),
        "onsets": lambda: onsets(df, scores, results),
        "pledge_coverage": lambda: pledge_coverage(df),
        "pledge_observed_training": lambda: pledge_observed_training(df),
    }
    for name, fn in outputs.items():
        out = fn()
        out.to_csv(OUT_DIR / f"{name}.csv", index=False)
        logger.info(f"{name}:\n{out.to_string(index=False)}")

    note = f"Robustness outputs written: {', '.join(outputs)}"
    update_progress("DONE", "Phase 3D: Robustness Analyses", note)
    logger.info(f"Phase 3D complete. {note}")


if __name__ == "__main__":
    run_phase_3d()
