"""
Phase 2E (exploratory): Employee Sentiment Features
Builds the employee-review feature group for the M7 ablation. Joins on
nse_symbol only (company-level, not quarter-level) since public review
aggregates are not published as a historical quarterly series.

As of this writing, Phase 1E (employee_reviews_scraper) finds that the
major public review aggregators disallow AI-agent crawlers by name in
robots.txt, so no reviews are collected and this phase produces a
feature table with employee_review_available=0 for every company --
explicit zero coverage, not a silently-dropped feature.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.utils.helpers import logger, update_progress

REVIEWS_DIR = RAW_DIR / "employee_reviews"

EMPLOYEE_FEATURES = [
    "employee_rating_avg", "employee_rating_count",
    "employee_sentiment_score", "employee_review_available",
]


def run_phase_2e():
    logger.info("=== PHASE 2E: Employee Sentiment Features ===")

    universe_path = PROCESSED_DIR / "universe.csv"
    if not universe_path.exists():
        logger.error("No universe.csv. Run Phase 1A first.")
        update_progress("FAILED", "Phase 2E: Employee Sentiment Features", "No universe")
        return pd.DataFrame()

    universe_df = pd.read_csv(universe_path)
    symbols = universe_df["nse_symbol"].astype(str).str.strip().str.upper().unique()

    review_files = list(REVIEWS_DIR.glob("*.json")) if REVIEWS_DIR.exists() else []
    review_data = {}
    for rf in review_files:
        import json
        try:
            review_data[rf.stem.upper()] = json.loads(rf.read_text())
        except Exception:
            continue

    rows = []
    for symbol in symbols:
        rec = review_data.get(symbol)
        if rec:
            rows.append({
                "nse_symbol": symbol,
                "employee_rating_avg": rec.get("rating_avg"),
                "employee_rating_count": rec.get("rating_count"),
                "employee_sentiment_score": rec.get("sentiment_score"),
                "employee_review_available": 1,
            })
        else:
            rows.append({
                "nse_symbol": symbol,
                "employee_rating_avg": None,
                "employee_rating_count": None,
                "employee_sentiment_score": None,
                "employee_review_available": 0,
            })

    feat_df = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / "employee_sentiment_features.parquet"
    feat_df.to_parquet(out_path, index=False)

    coverage = int(feat_df["employee_review_available"].sum())
    note = f"Employee sentiment features: {coverage}/{len(feat_df)} companies with data"
    logger.info(note)
    update_progress("DONE" if coverage > 0 else "FAILED",
                    "Phase 2E: Employee Sentiment Features", note)
    return feat_df


if __name__ == "__main__":
    run_phase_2e()
