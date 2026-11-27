"""
Phase 2D: Assemble Master Dataset
Joins pledge, financial, tone features with crash labels.
Adds temporal train/val/test split column.
"""

import sys
import re
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import PROCESSED_DIR, LABELS_DIR, TRAIN_END, VAL_END, RAW_DIR
from src.utils.helpers import logger, update_progress


def quarter_to_sortable(quarter: str) -> str:
    """Convert YYYYQN to sortable string YYYY-QN."""
    m = re.match(r"(\d{4})Q([1-4])", str(quarter))
    if m:
        return f"{m.group(1)}-Q{m.group(2)}"
    return quarter


def assign_split(quarter: str, train_end: str, val_end: str) -> str:
    """Assign train/val/test based on quarter."""
    m = re.match(r"(\d{4})Q([1-4])", str(quarter))
    if not m:
        return "unknown"
    yr, q = int(m.group(1)), int(m.group(2))
    date_approx = pd.Timestamp(yr, q * 3, 28)

    train_ts = pd.Timestamp(train_end)
    val_ts = pd.Timestamp(val_end)

    if date_approx <= train_ts:
        return "train"
    elif date_approx <= val_ts:
        return "val"
    else:
        return "test"


def run_phase_2d():
    logger.info("=== PHASE 2D: Assemble Master Dataset ===")

    # Load all feature parquets
    def load_parquet(name):
        path = PROCESSED_DIR / name
        if path.exists():
            return pd.read_parquet(path)
        logger.warning(f"Missing: {name}")
        return pd.DataFrame()

    pledge_df = load_parquet("pledge_features.parquet")
    financial_df = load_parquet("financial_features.parquet")
    tone_df = load_parquet("tone_features.parquet")
    employee_df = load_parquet("employee_sentiment_features.parquet")
    kmp_df = load_parquet("kmp_resignation_features.parquet")

    # Load crash labels
    labels_path = LABELS_DIR / "crash_events.csv"
    if labels_path.exists():
        labels_df = pd.read_csv(labels_path)
    else:
        logger.error("No crash_events.csv. Run Phase 1D first.")
        update_progress("FAILED", "Phase 2D: Assemble Dataset", "Missing crash labels")
        return

    # Standardize join keys
    for df in [pledge_df, financial_df, tone_df, labels_df]:
        if not df.empty and "quarter" in df.columns:
            df["quarter"] = df["quarter"].astype(str).str.strip()
        if not df.empty and "nse_symbol" in df.columns:
            df["nse_symbol"] = df["nse_symbol"].astype(str).str.strip().str.upper()

    # Point-in-time alignment. The label for quarter q covers (q_end, q_end+182d],
    # so every feature must be public by q_end. Shareholding/pledge disclosures
    # are filed up to 21 days after quarter end, and earnings calls about quarter q
    # are held 4-8 weeks after it ends; transcripts are keyed to the fiscal quarter
    # they discuss. Both are therefore shifted forward one quarter: the row for q
    # uses disclosures/calls about q-1, which are public before q_end.
    def _next_quarter(q: str) -> str:
        m = re.match(r"(\d{4})Q([1-4])", str(q))
        if not m:
            return q
        yr, qn = int(m.group(1)), int(m.group(2))
        return f"{yr + 1}Q1" if qn == 4 else f"{yr}Q{qn + 1}"

    if not pledge_df.empty:
        keys = pledge_df[["nse_symbol", "quarter"]].drop_duplicates()
        lagged = pledge_df.copy()
        lagged["quarter"] = lagged["quarter"].map(_next_quarter)
        pledge_df = keys.merge(lagged, on=["nse_symbol", "quarter"], how="left")
    if not tone_df.empty:
        tone_df["quarter"] = tone_df["quarter"].map(_next_quarter)

    if labels_df["nse_symbol"].dtype == object:
        labels_df["nse_symbol"] = labels_df["nse_symbol"].str.upper()

    # Start from pledge_features as base (all valid company-quarter combos)
    if pledge_df.empty:
        # Fall back to labels_df as base
        base_df = labels_df[["nse_symbol", "quarter"]].drop_duplicates()
        logger.warning("No pledge features found. Using labels as base.")
    else:
        base_df = pledge_df.copy()

    # Left join financial features
    if not financial_df.empty:
        base_df = base_df.merge(financial_df, on=["nse_symbol", "quarter"], how="left", suffixes=("", "_fin"))

    # Left join tone features
    if not tone_df.empty:
        base_df = base_df.merge(tone_df, on=["nse_symbol", "quarter"], how="left", suffixes=("", "_tone"))
        base_df["tone_available"] = base_df["tone_available"].fillna(0).astype(int)
    else:
        base_df["tone_available"] = 0

    # Left join employee sentiment features (company-level, not quarter-level)
    if not employee_df.empty:
        base_df = base_df.merge(employee_df, on="nse_symbol", how="left", suffixes=("", "_emp"))
        base_df["employee_review_available"] = base_df["employee_review_available"].fillna(0).astype(int)
    else:
        base_df["employee_review_available"] = 0

    # Left join KMP/director/auditor resignation features (quarter-level,
    # same grid as pledge/financial -- the public, testable alternative to
    # the blocked employee-review signal; see Phase 1F/2F)
    if not kmp_df.empty:
        base_df = base_df.merge(kmp_df, on=["nse_symbol", "quarter"], how="left", suffixes=("", "_kmp"))
        base_df["kmp_resignation_available"] = base_df["kmp_resignation_available"].fillna(0).astype(int)
        for col in ["kmp_resignation_count_1q", "kmp_resignation_count_2q",
                    "auditor_resignation_flag", "kmp_resignation_rising_flag"]:
            if col in base_df.columns:
                base_df.loc[base_df["kmp_resignation_available"] == 0, col] = -1
                base_df[col] = base_df[col].fillna(-1)
    else:
        base_df["kmp_resignation_available"] = 0
        for col in ["kmp_resignation_count_1q", "kmp_resignation_count_2q",
                    "auditor_resignation_flag", "kmp_resignation_rising_flag"]:
            base_df[col] = -1

    # Left join crash labels
    label_cols = ["nse_symbol", "quarter", "crash_label", "max_drawdown_pct",
                  "drawdown_verified", "news_headline", "company_name", "bse_code"]
    label_cols = [c for c in label_cols if c in labels_df.columns]
    base_df = base_df.merge(labels_df[label_cols], on=["nse_symbol", "quarter"], how="left")
    base_df["crash_label"] = base_df["crash_label"].fillna(0).astype(int)

    # Add split column
    base_df["split"] = base_df["quarter"].apply(
        lambda q: assign_split(q, TRAIN_END, VAL_END)
    )

    # Exclude label-censored rows: a company-quarter's label is only observed if
    # daily prices cover the whole 182-day forward window. Rows past the end of
    # the price data (or before a stock's first listing / after delisting) would
    # otherwise silently default to crash_label=0.
    price_dir = RAW_DIR / "nse_prices"
    first_last = {}
    for sym in base_df["nse_symbol"].unique():
        fp = price_dir / f"{sym}.csv"
        if fp.exists():
            try:
                d = pd.read_csv(fp, usecols=["date"], parse_dates=["date"])["date"]
                if len(d):
                    first_last[sym] = (d.min(), d.max())
            except Exception:
                pass

    def _observed(row) -> bool:
        m = re.match(r"(\d{4})Q([1-4])", str(row["quarter"]))
        if not m or row["nse_symbol"] not in first_last:
            return False
        q_end = pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q").end_time.normalize()
        lo, hi = first_last[row["nse_symbol"]]
        return lo <= q_end and q_end + pd.Timedelta(days=182) <= hi

    observed = base_df.apply(_observed, axis=1)
    base_df.loc[~observed, "split"] = "censored"
    logger.info(f"Label-censored rows excluded from all splits: {int((~observed).sum())}")

    # Purge rows whose 182-day label window runs past the end of their own
    # split. Their labels depend on prices from the next split's period, so
    # keeping them would let training (or early stopping) see outcomes that
    # overlap the evaluation period (purged split, Lopez de Prado 2018).
    def _window_end(q: str):
        m = re.match(r"(\d{4})Q([1-4])", str(q))
        if not m:
            return pd.NaT
        return (pd.Period(f"{m.group(1)}Q{m.group(2)}", freq="Q").end_time.normalize()
                + pd.Timedelta(days=182))

    w_end = base_df["quarter"].map(_window_end)
    purge = (((base_df["split"] == "train") & (w_end > pd.Timestamp(TRAIN_END))) |
             ((base_df["split"] == "val") & (w_end > pd.Timestamp(VAL_END))))
    base_df.loc[purge, "split"] = "purged"
    logger.info(f"Purged boundary rows (label window crosses split end): {int(purge.sum())}")

    # Add sortable quarter for ordering
    base_df["quarter_sort"] = base_df["quarter"].apply(quarter_to_sortable)
    base_df = base_df.sort_values(["nse_symbol", "quarter_sort"]).drop(columns=["quarter_sort"])

    # Fill tone score columns with -1 sentinel where tone_available=0
    tone_score_cols = [
        "evasiveness_score", "confidence_score", "debt_mention_count",
        "reassurance_score", "analyst_tension_score", "guidance_vagueness_score",
        "liquidity_stress_mentions", "tone_shift_flag", "overall_distress_score",
    ]
    for col in tone_score_cols:
        if col in base_df.columns:
            base_df.loc[base_df["tone_available"] == 0, col] = -1
            base_df[col] = base_df[col].fillna(-1)
        else:
            base_df[col] = -1

    out_path = PROCESSED_DIR / "master_dataset.parquet"
    base_df.to_parquet(out_path, index=False)

    # Print and log class distribution
    total = len(base_df)
    pos = int(base_df["crash_label"].sum())
    neg = total - pos
    train_pos = int((base_df[base_df["split"] == "train"]["crash_label"]).sum())
    val_pos = int((base_df[base_df["split"] == "val"]["crash_label"]).sum())
    test_pos = int((base_df[base_df["split"] == "test"]["crash_label"]).sum())
    tone_cov = int(base_df["tone_available"].sum())

    stats = (
        f"\n{'='*50}\n"
        f"DATASET STATISTICS\n"
        f"Total rows: {total:,}\n"
        f"Companies: {base_df['nse_symbol'].nunique()}\n"
        f"Positive (crash=1): {pos} ({pos/total*100:.1f}%)\n"
        f"Negative (crash=0): {neg} ({neg/total*100:.1f}%)\n"
        f"Train positives: {train_pos}\n"
        f"Val positives: {val_pos}\n"
        f"Test positives: {test_pos}\n"
        f"Tone coverage: {tone_cov}/{total} ({tone_cov/total*100:.1f}%)\n"
        f"{'='*50}"
    )
    logger.info(stats)
    print(stats)

    note = f"Master dataset: {total} rows, {pos} positives, {tone_cov} with tone features"
    update_progress("DONE", "Phase 2D: Assemble Dataset", note)
    logger.info(f"Phase 2D complete. {note}")
    return base_df


if __name__ == "__main__":
    run_phase_2d()
