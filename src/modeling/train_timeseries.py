"""
Phase 3A2: Time-Series Model (M6)
Trains a GRU + attention-pooling sequence classifier over per-company
quarterly feature histories, as a sequential counterpart to the panel
XGBoost models (M1-M5). Appends its result row to results_table.csv.

Architecture choice (GRU+attention over Transformer/TCN/TFT): company
histories here are short (<=40 quarters, most far fewer) and the positive
class is small (~1,648/9,885 rows). Attention-heavy sequence architectures
(TFT, PatchTST) need substantially more data per entity to avoid
overfitting at this scale; a small recurrent model is the better-justified
choice given the data, not the most exotic one available.
"""

import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import PROCESSED_DIR, MODELS_DIR, RANDOM_SEED
from src.utils.helpers import logger, update_progress
from src.modeling.train import PLEDGE_FEATURES, PRICE_FIN_FEATURES, TONE_FEATURES
from src.modeling.evaluate import (bootstrap_ci, precision_at_top_k, recall_at_precision,
                                   recall_at_top_k, f1_optimal_threshold, threshold_metrics)
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, brier_score_loss

SEQ_FEATURES = PLEDGE_FEATURES + PRICE_FIN_FEATURES + TONE_FEATURES
WINDOW = 8
MODEL_NAME = "M6_gru_timeseries"
MAX_EPOCHS = 200
PATIENCE = 20

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def quarter_sort_key(q: str) -> tuple:
    import re
    m = re.match(r"(\d{4})Q([1-4])", str(q))
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2)))


def build_sequences(df: pd.DataFrame, features: list):
    """For each row, build an 8-quarter left-padded window ending at that row's quarter."""
    avail = [f for f in features if f in df.columns]
    df = df.copy()
    for feat in TONE_FEATURES:
        if feat in df.columns:
            df[feat] = df[feat].fillna(-1)
    # Impute with training-split medians only (matches the XGBoost models;
    # medians over all splits would leak test-period feature distributions).
    df[avail] = df[avail].fillna(df.loc[df["split"] == "train", avail].median())

    seqs, labels, splits, meta = [], [], [], []
    for symbol, g in df.groupby("nse_symbol"):
        g = g.sort_values("quarter", key=lambda s: s.map(quarter_sort_key)).reset_index(drop=True)
        X = g[avail].values.astype(np.float32)
        y = g["crash_label"].values
        sp = g["split"].values
        q = g["quarter"].values
        for i in range(len(g)):
            start = max(0, i - WINDOW + 1)
            window = X[start:i + 1]
            if window.shape[0] < WINDOW:
                pad = np.zeros((WINDOW - window.shape[0], window.shape[1]), dtype=np.float32)
                window = np.vstack([pad, window])
            seqs.append(window)
            labels.append(y[i])
            splits.append(sp[i])
            meta.append((symbol, q[i]))
    return np.stack(seqs), np.array(labels), np.array(splits), meta, avail


class AttnPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        # h: (batch, seq, hidden)
        weights = torch.softmax(self.score(h).squeeze(-1), dim=1)  # (batch, seq)
        return torch.sum(h * weights.unsqueeze(-1), dim=1)


class GRUAttnClassifier(nn.Module):
    def __init__(self, n_features, hidden_dim=32, n_layers=2):
        super().__init__()
        self.proj = nn.Linear(n_features, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=n_layers,
                           batch_first=True, bidirectional=True, dropout=0.2)
        self.pool = AttnPool(hidden_dim * 2)
        self.out = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        h = torch.relu(self.proj(x))
        h, _ = self.gru(h)
        pooled = self.pool(h)
        return self.out(pooled).squeeze(-1)


def standardize(X_train, *others):
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6
    return [(o - mean) / std for o in (X_train,) + others], mean, std


def run_phase_3a2():
    logger.info("=== PHASE 3A2: Time-Series Model (M6) ===")

    dataset_path = PROCESSED_DIR / "master_dataset.parquet"
    if not dataset_path.exists():
        logger.error("No master_dataset.parquet. Run Phase 2D first.")
        update_progress("FAILED", "Phase 3A2: Train Time-Series Model (M6)", "No dataset")
        return None

    df = pd.read_parquet(dataset_path)
    X, y, splits, meta, avail = build_sequences(df, SEQ_FEATURES)
    logger.info(f"Built {len(X)} sequences, window={WINDOW}, features={len(avail)}")

    train_mask, val_mask, test_mask = splits == "train", splits == "val", splits == "test"
    X_train, X_val, X_test = X[train_mask], X[val_mask], X[test_mask]
    y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]

    if y_train.sum() == 0 or y_val.sum() == 0:
        logger.warning("M6: insufficient positive samples in train/val, skipping.")
        update_progress("FAILED", "Phase 3A2: Train Time-Series Model (M6)", "Insufficient positives")
        return None

    (X_train, X_val, X_test), mean, std = standardize(X_train, X_val, X_test)

    device = torch.device("cpu")
    Xt_train = torch.tensor(X_train, device=device)
    yt_train = torch.tensor(y_train, dtype=torch.float32, device=device)
    Xt_val = torch.tensor(X_val, device=device)
    yt_val = torch.tensor(y_val, dtype=torch.float32, device=device)
    Xt_test = torch.tensor(X_test, device=device)

    pos_weight = torch.tensor([(y_train == 0).sum() / max(1, (y_train == 1).sum())], dtype=torch.float32)
    logger.info(f"M6: pos_weight={pos_weight.item():.1f}")

    model = GRUAttnClassifier(n_features=len(avail)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_aucpr = -1.0
    best_state = None
    patience_ctr = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        optimizer.zero_grad()
        logits = model(Xt_train)
        loss = criterion(logits, yt_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(Xt_val)
            val_probs = torch.sigmoid(val_logits).numpy()
        try:
            val_aucpr = average_precision_score(y_val, val_probs)
        except Exception:
            val_aucpr = 0.0

        if val_aucpr > best_val_aucpr:
            best_val_aucpr = val_aucpr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                logger.info(f"M6: early stopping at epoch {epoch}, best_val_aucpr={best_val_aucpr:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_logits = model(Xt_test)
        y_score = torch.sigmoid(test_logits).numpy()
        val_score = torch.sigmoid(model(Xt_val)).numpy()

    if y_test.sum() == 0:
        logger.warning("M6: no positive labels in test set.")
        update_progress("FAILED", "Phase 3A2: Train Time-Series Model (M6)", "No test positives")
        return None

    # Persist per-row test scores so paired comparisons against XGBoost are possible
    test_meta = [m for m, keep in zip(meta, test_mask) if keep]
    pd.DataFrame(test_meta, columns=["nse_symbol", "quarter"]).assign(
        m6_score=y_score, crash_label=y_test).to_parquet(
        PROCESSED_DIR / "m6_test_scores.parquet", index=False)

    y_pred = (y_score >= 0.5).astype(int)
    auc_roc = roc_auc_score(y_test, y_score)
    auc_pr = average_precision_score(y_test, y_score)
    auc_roc_lo, auc_roc_hi = bootstrap_ci(y_test, y_score, roc_auc_score)
    auc_pr_lo, auc_pr_hi = bootstrap_ci(y_test, y_score, average_precision_score)

    result_row = {
        "model": MODEL_NAME,
        "test_samples": len(y_test),
        "test_positives": int(y_test.sum()),
        "auc_roc": round(float(auc_roc), 4),
        "auc_roc_ci_lo": round(auc_roc_lo, 4) if not np.isnan(auc_roc_lo) else None,
        "auc_roc_ci_hi": round(auc_roc_hi, 4) if not np.isnan(auc_roc_hi) else None,
        "auc_pr": round(float(auc_pr), 4),
        "auc_pr_ci_lo": round(auc_pr_lo, 4) if not np.isnan(auc_pr_lo) else None,
        "auc_pr_ci_hi": round(auc_pr_hi, 4) if not np.isnan(auc_pr_hi) else None,
        "precision_top10pct": round(precision_at_top_k(y_test, y_score, 0.10), 4),
        "recall_at_50pct_precision": round(recall_at_precision(y_test, y_score, 0.50), 4),
        "f1_default_threshold": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision_default": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall_default": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "recall_top10pct": round(recall_at_top_k(y_test, y_score, 0.10), 4),
        "brier": round(float(brier_score_loss(y_test, y_score)), 4),
    }
    thr = f1_optimal_threshold(y_val, val_score)
    result_row["threshold_val_f1"] = round(thr, 4)
    result_row.update(threshold_metrics(y_test, y_score, thr, "val_threshold"))

    results_path = PROCESSED_DIR / "results_table.csv"
    if results_path.exists():
        results_df = pd.read_csv(results_path)
        results_df = results_df[results_df["model"] != MODEL_NAME]
        results_df = pd.concat([results_df, pd.DataFrame([result_row])], ignore_index=True)
    else:
        results_df = pd.DataFrame([result_row])
    results_df.to_csv(results_path, index=False)

    model_path = MODELS_DIR / f"{MODEL_NAME}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "features": avail,
        "window": WINDOW,
        "mean": mean,
        "std": std,
    }, model_path)

    xgb_best = None
    other_results = PROCESSED_DIR / "results_table.csv"
    try:
        all_results = pd.read_csv(other_results)
        # XGBoost variants only (M-prefixed, not M6); baselines are B-prefixed
        xgb_rows = all_results[all_results["model"].str.startswith("M") &
                               (all_results["model"] != MODEL_NAME)]
        if not xgb_rows.empty:
            xgb_best = xgb_rows["auc_roc"].max()
    except Exception:
        pass

    comparison = (
        f"M6 (GRU+attention) AUC-ROC={auc_roc:.4f}, AUC-PR={auc_pr:.4f}. "
        + (f"Best XGBoost variant AUC-ROC={xgb_best:.4f} -> "
           + ("M6 UNDERPERFORMS XGBoost." if xgb_best is not None and auc_roc < xgb_best else "M6 matches/exceeds best XGBoost variant.")
           if xgb_best is not None else "")
    )
    logger.info(comparison)
    update_progress("DONE", "Phase 3A2: Train Time-Series Model (M6)", comparison)
    return result_row


if __name__ == "__main__":
    run_phase_3a2()
