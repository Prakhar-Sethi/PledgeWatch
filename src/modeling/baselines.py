"""
Phase 3A3: Baseline Models
Reference points for the XGBoost ladder, trained on the same temporal split
and the same pledge + market feature set as M2:

  B1  logistic regression (median impute, standardise, class-balanced),
      C chosen on validation AUC-PR
  B2  random forest (500 trees, class-balanced), min_samples_leaf chosen on
      validation AUC-PR
  B3  single-feature rule: rank by 60-day volatility (no fitting)
  B4  single-feature rule: rank by promoter pledge % (no fitting)

Feature columns that are constant on the training split (the five financial
ratios, which are a -1 sentinel in every row) are dropped for B1/B2, since
they carry no information and only add noise to a linear model.

Models are saved in the same {"model", "features", "fill_values"} format as
train.py so evaluate.py scores them with identical code.
"""

import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import PROCESSED_DIR, MODELS_DIR, RANDOM_SEED
from src.utils.helpers import logger, update_progress
from src.modeling.train import PLEDGE_FEATURES, PRICE_FIN_FEATURES

BASELINE_NAMES = ["B1_logistic_regression", "B2_random_forest",
                  "B3_rule_volatility", "B4_rule_pledge"]


class RuleScorer:
    """Scores a row by one feature's empirical percentile in the training split.

    Monotone in the feature, so AUC-ROC / AUC-PR / top-k precision equal those
    of ranking by the raw feature. Scores are not probabilities; evaluate.py
    reports no threshold or calibration metrics for rules (is_rule=True).
    """
    is_rule = True

    def __init__(self, feature: str, train_values: pd.Series, fill_value: float):
        self.feature = feature
        self.fill_value = float(fill_value)
        self.sorted_train = np.sort(train_values.fillna(fill_value).values.astype(float))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.feature].fillna(self.fill_value).values.astype(float)
        p = np.searchsorted(self.sorted_train, v, side="right") / len(self.sorted_train)
        return np.column_stack([1 - p, p])


def _informative(train_df: pd.DataFrame, features: list) -> list:
    return [f for f in features
            if f in train_df.columns and train_df[f].nunique(dropna=True) > 1]


def _save(name: str, model, features: list, train_df: pd.DataFrame, extra: dict = None):
    payload = {"model": model, "features": features,
               "fill_values": train_df[features].median().to_dict()}
    payload.update(extra or {})
    with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(payload, f)


def run_phase_3a3():
    logger.info("=== PHASE 3A3: Baseline Models ===")
    df = pd.read_parquet(PROCESSED_DIR / "master_dataset.parquet")
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    feats = _informative(tr, PLEDGE_FEATURES + PRICE_FIN_FEATURES)
    logger.info(f"Baselines use {len(feats)} informative features: {feats}")
    Xtr, ytr = tr[feats], tr["crash_label"].values
    Xva, yva = va[feats], va["crash_label"].values

    # B1: logistic regression, C on validation AUC-PR
    best = None
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced",
                                             max_iter=5000, random_state=RANDOM_SEED))
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        logger.info(f"B1 C={C}: val AUC-PR={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, C, m)
    _save("B1_logistic_regression", best[2], feats, tr, {"selected": {"C": best[1]}})
    logger.info(f"B1 selected C={best[1]}")

    # B2: random forest, min_samples_leaf on validation AUC-PR
    best = None
    for leaf in [5, 20, 50, 100]:
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=500, min_samples_leaf=leaf,
                                                 max_features="sqrt",
                                                 class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=RANDOM_SEED))
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
        logger.info(f"B2 min_samples_leaf={leaf}: val AUC-PR={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, leaf, m)
    _save("B2_random_forest", best[2], feats, tr, {"selected": {"min_samples_leaf": best[1]}})
    logger.info(f"B2 selected min_samples_leaf={best[1]}")

    # B3/B4: single-feature ranking rules (no fitting beyond the train ECDF)
    vol_fill = float(tr["price_volatility_60d"].median())
    _save("B3_rule_volatility",
          RuleScorer("price_volatility_60d", tr["price_volatility_60d"], vol_fill),
          ["price_volatility_60d"], tr)
    # Missing pledge data is treated as no pledge (0), the train median.
    _save("B4_rule_pledge",
          RuleScorer("pledge_pct_promoter", tr["pledge_pct_promoter"], 0.0),
          ["pledge_pct_promoter"], tr)

    note = f"Trained {len(BASELINE_NAMES)} baselines on {len(feats)} features"
    update_progress("DONE", "Phase 3A3: Baseline Models", note)
    logger.info(f"Phase 3A3 complete. {note}")


if __name__ == "__main__":
    # Run via the importable module so pickled RuleScorer objects reference
    # src.modeling.baselines.RuleScorer rather than __main__.RuleScorer.
    from src.modeling.baselines import run_phase_3a3 as _run
    _run()
