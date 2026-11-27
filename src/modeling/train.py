"""
Phase 3A: Model Training
Trains 5 XGBoost model variants (M1-M5) with temporal train/val/test split.
"""

import sys
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import PROCESSED_DIR, MODELS_DIR, RANDOM_SEED, MIN_POSITIVE
from src.utils.helpers import logger, update_progress

PLEDGE_FEATURES = [
    "pledge_pct_promoter", "pledge_pct_total", "pledge_change_1q",
    "pledge_change_2q", "pledge_acceleration", "pledge_high_flag",
    "pledge_rising_3q", "pledge_pct_4q_max", "pledge_pct_vs_4q_max",
    "promoter_holding_pct",
]

PRICE_FIN_FEATURES = [
    "price_return_3m", "price_return_6m", "price_volatility_60d",
    "price_vs_52w_high", "volume_spike_flag", "market_cap_log",
    "debt_to_equity", "interest_coverage", "current_ratio",
    "roe_ttm", "revenue_growth_yoy",
]

TONE_FEATURES = [
    "evasiveness_score", "confidence_score", "debt_mention_count",
    "reassurance_score", "analyst_tension_score", "guidance_vagueness_score",
    "liquidity_stress_mentions", "tone_shift_flag", "overall_distress_score",
]

EMPLOYEE_FEATURES = [
    "employee_rating_avg", "employee_rating_count", "employee_sentiment_score",
]

KMP_FEATURES = [
    "kmp_resignation_count_1q", "kmp_resignation_count_2q",
    "auditor_resignation_flag", "kmp_resignation_rising_flag",
]

XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 50,
    "random_state": RANDOM_SEED,
    "use_label_encoder": False,
    "tree_method": "hist",
}


# Tree-complexity grid searched per model on validation AUC-PR (the same
# criterion used for early stopping). The earlier fixed configuration
# (max_depth=4, min_child_weight=1) is in the grid; with purged splits it
# scores near chance on validation, so it is no longer assumed.
XGB_GRID = [{"max_depth": d, "min_child_weight": w}
            for d in (1, 2, 3, 4, 6) for w in (1, 10, 50)]


def get_available_features(df: pd.DataFrame, feature_list: list) -> list:
    return [f for f in feature_list if f in df.columns]


def prepare_split(df: pd.DataFrame, features: list, split_name: str):
    subset = df[df["split"] == split_name].copy()
    avail = get_available_features(subset, features)
    X = subset[avail].copy()
    y = subset["crash_label"].values
    # Fill NaN with median
    X = X.fillna(X.median())
    return X, y, avail


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame,
                features: list, model_name: str) -> tuple:
    """Train single XGBoost model."""
    avail = get_available_features(train_df, features)
    if not avail:
        logger.warning(f"{model_name}: No valid features found.")
        return None, []

    X_train = train_df[avail].fillna(train_df[avail].median())
    y_train = train_df["crash_label"].values
    X_val = val_df[avail].fillna(train_df[avail].median())
    y_val = val_df["crash_label"].values

    if y_train.sum() == 0:
        logger.warning(f"{model_name}: No positive samples in training set.")
        return None, avail

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos = float(neg_count) / float(pos_count) if pos_count > 0 else 1.0

    from sklearn.metrics import average_precision_score
    best = None
    for cfg in XGB_GRID:
        params = XGB_PARAMS.copy()
        params.pop("use_label_encoder", None)
        params.update(cfg)
        params["scale_pos_weight"] = scale_pos
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        val_ap = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        if best is None or val_ap > best[0]:
            best = (val_ap, cfg, model)
    val_ap, cfg, model = best
    model.selected_config = dict(cfg)
    model.val_auc_pr = float(val_ap)
    logger.info(f"{model_name}: selected {cfg} (val AUC-PR={val_ap:.4f}), "
                f"best_iteration={model.best_iteration}, "
                f"scale_pos_weight={scale_pos:.1f}, features={len(avail)}")
    return model, avail


def run_phase_3a():
    logger.info("=== PHASE 3A: Model Training ===")

    dataset_path = PROCESSED_DIR / "master_dataset.parquet"
    if not dataset_path.exists():
        logger.error("No master_dataset.parquet. Run Phase 2D first.")
        update_progress("FAILED", "Phase 3A: Train Models", "No dataset")
        return

    df = pd.read_parquet(dataset_path)
    logger.info(f"Dataset: {len(df)} rows, crash rate={df['crash_label'].mean():.3%}")

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    # Tone-available subsets for M3 (tone-only ablation)
    train_tone = train_df[train_df["tone_available"] == 1].copy()
    val_tone = val_df[val_df["tone_available"] == 1].copy()

    # M4/M5: train on FULL dataset; tone features imputed -1 where missing.
    # This lets the model use tone where available while keeping full training size.
    train_full_imputed = train_df.copy()
    val_full_imputed = val_df.copy()
    for feat in TONE_FEATURES:
        if feat in train_full_imputed.columns:
            train_full_imputed[feat] = train_full_imputed[feat].fillna(-1)
            val_full_imputed[feat] = val_full_imputed[feat].fillna(-1)

    model_configs = {
        "M1_pledge_only": (train_df, val_df, PLEDGE_FEATURES),
        "M2_pledge_price_fin": (train_df, val_df, PLEDGE_FEATURES + PRICE_FIN_FEATURES),
        "M3_tone_only": (train_tone, val_tone, TONE_FEATURES),
        "M4_full": (train_full_imputed, val_full_imputed, PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES),
        "M5_baseline_no_tone": (train_df, val_df, PLEDGE_FEATURES + PRICE_FIN_FEATURES),
    }

    # M7: M4 features + employee sentiment, restricted to rows where both
    # tone and employee review data are available. Employee review coverage
    # is currently 0% (see Phase 1E/2E) because public review aggregators
    # disallow AI-agent scraping by name in robots.txt -- so this subset is
    # expected to be empty right now; skip cleanly rather than train on
    # nothing, and report that explicitly instead of a fabricated result.
    if "employee_review_available" in train_df.columns:
        train_emp = train_df[(train_df["tone_available"] == 1) &
                              (train_df["employee_review_available"] == 1)].copy()
        val_emp = val_df[(val_df["tone_available"] == 1) &
                          (val_df["employee_review_available"] == 1)].copy()
        if len(train_emp) > 0 and train_emp["crash_label"].sum() >= min(MIN_POSITIVE, 5):
            model_configs["M7_full_plus_employee"] = (
                train_emp, val_emp,
                PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES + EMPLOYEE_FEATURES,
            )
        else:
            logger.warning(
                f"M7_full_plus_employee: skipped, only {len(train_emp)} train rows / "
                f"{int(train_emp['crash_label'].sum()) if len(train_emp) else 0} positives "
                f"with both tone and employee review data available (employee coverage is "
                f"0% this run -- see Phase 1E)."
            )

    # M8: M4 features + KMP/director/auditor resignation features, trained
    # on the full dataset the same way M4 is (tone/KMP imputed -1 where
    # unavailable), since BSE-sourced resignation coverage is expected to be
    # much broader than the blocked employee-review attempt.
    if "kmp_resignation_available" in train_df.columns:
        train_kmp_imputed = train_full_imputed.copy()
        val_kmp_imputed = val_full_imputed.copy()
        for feat in KMP_FEATURES:
            if feat in train_kmp_imputed.columns:
                train_kmp_imputed[feat] = train_kmp_imputed[feat].fillna(-1)
                val_kmp_imputed[feat] = val_kmp_imputed[feat].fillna(-1)
        model_configs["M8_full_plus_kmp"] = (
            train_kmp_imputed, val_kmp_imputed,
            PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES + KMP_FEATURES,
        )

    trained_models = {}
    trained_features = {}

    for model_name, (tr, va, features) in model_configs.items():
        logger.info(f"Training {model_name}...")
        if len(tr) == 0 or tr["crash_label"].sum() == 0:
            logger.warning(f"{model_name}: insufficient training data, skipping.")
            continue
        model, feat_list = train_model(tr, va, features, model_name)
        if model is not None:
            trained_models[model_name] = model
            trained_features[model_name] = feat_list
            model_path = MODELS_DIR / f"{model_name}.pkl"
            with open(model_path, "wb") as f:
                fill = tr[feat_list].median().to_dict()
                pickle.dump({"model": model, "features": feat_list,
                             "fill_values": fill,
                             "selected_config": model.selected_config,
                             "val_auc_pr": model.val_auc_pr}, f)
            logger.info(f"Saved {model_name} to {model_path}")

    # Save feature lists
    feat_path = MODELS_DIR / "feature_lists.pkl"
    with open(feat_path, "wb") as f:
        pickle.dump(trained_features, f)

    note = f"Trained {len(trained_models)}/5 models: {list(trained_models.keys())}"
    update_progress("DONE", "Phase 3A: Train Models", note)
    logger.info(f"Phase 3A complete. {note}")
    return trained_models, trained_features


if __name__ == "__main__":
    run_phase_3a()
