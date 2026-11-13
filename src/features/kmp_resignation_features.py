"""
Phase 2F: KMP/Director/Auditor Resignation Features
Builds quarter-level features from Phase 1F's scraped resignation events,
on the same (nse_symbol, quarter) grid as pledge_features.parquet so it
joins exactly like pledge/financial/tone features (unlike the company-
level employee-review attempt in Phase 2E).

kmp_resignation_available distinguishes "checked this company and found
none" (0 resignations, a real negative) from "never checked" (NaN) --
the same distinction tone_available/employee_review_available make
elsewhere in this pipeline.
"""

import sys
import json
import re
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.utils.helpers import logger, update_progress

RESIGNATIONS_DIR = RAW_DIR / "kmp_resignations"

KMP_FEATURES = [
    "kmp_resignation_count_1q", "kmp_resignation_count_2q",
    "auditor_resignation_flag", "kmp_resignation_rising_flag",
]


def quarter_sort_key(q: str) -> tuple:
    m = re.match(r"(\d{4})Q([1-4])", str(q))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def prev_quarter(q: str, n: int = 1) -> str:
    m = re.match(r"(\d{4})Q([1-4])", str(q))
    if not m:
        return q
    yr, qtr = int(m.group(1)), int(m.group(2))
    idx = yr * 4 + (qtr - 1) - n
    return f"{idx // 4}Q{idx % 4 + 1}"


def run_phase_2f():
    logger.info("=== PHASE 2F: KMP Resignation Features ===")

    pledge_path = PROCESSED_DIR / "pledge_features.parquet"
    if not pledge_path.exists():
        logger.error("No pledge_features.parquet. Run Phase 2A first.")
        update_progress("FAILED", "Phase 2F: KMP Resignation Features", "No base grid")
        return pd.DataFrame()

    base = pd.read_parquet(pledge_path)[["nse_symbol", "quarter"]].drop_duplicates()
    base["nse_symbol"] = base["nse_symbol"].astype(str).str.strip().str.upper()

    checked_symbols = set()
    events_by_symbol_quarter = {}
    for f in RESIGNATIONS_DIR.glob("*.json") if RESIGNATIONS_DIR.exists() else []:
        symbol = f.stem.upper()
        checked_symbols.add(symbol)
        try:
            events = json.loads(f.read_text())
        except Exception:
            continue
        for e in events:
            key = (symbol, e["quarter"])
            events_by_symbol_quarter.setdefault(key, []).append(e)

    rows = []
    for _, r in base.iterrows():
        symbol, quarter = r["nse_symbol"], r["quarter"]
        available = 1 if symbol in checked_symbols else 0

        q1 = events_by_symbol_quarter.get((symbol, quarter), [])
        q_prev = events_by_symbol_quarter.get((symbol, prev_quarter(quarter, 1)), [])
        count_1q = len(q1)
        count_2q = count_1q + len(q_prev)
        auditor_flag = int(any(e["role"] == "auditor" for e in q1))
        rising_flag = int(count_1q > 0 and len(q_prev) > 0)

        rows.append({
            "nse_symbol": symbol,
            "quarter": quarter,
            "kmp_resignation_count_1q": count_1q if available else None,
            "kmp_resignation_count_2q": count_2q if available else None,
            "auditor_resignation_flag": auditor_flag if available else None,
            "kmp_resignation_rising_flag": rising_flag if available else None,
            "kmp_resignation_available": available,
        })

    feat_df = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / "kmp_resignation_features.parquet"
    feat_df.to_parquet(out_path, index=False)

    coverage = int(feat_df["kmp_resignation_available"].sum())
    checked_companies = feat_df[feat_df["kmp_resignation_available"] == 1]["nse_symbol"].nunique()
    hits = int((feat_df["kmp_resignation_count_1q"].fillna(0) > 0).sum())
    note = (f"KMP resignation features: {coverage}/{len(feat_df)} company-quarters checked "
            f"({checked_companies}/{feat_df['nse_symbol'].nunique()} companies), "
            f"{hits} quarters with >=1 resignation")
    logger.info(note)
    update_progress("DONE" if coverage > 0 else "FAILED", "Phase 2F: KMP Resignation Features", note)
    return feat_df


if __name__ == "__main__":
    run_phase_2f()
