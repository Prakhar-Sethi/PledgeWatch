"""
Phase 1F: KMP / Director / Auditor Resignation Scraper
Replaces the blocked employee-review-sentiment idea (Phase 1E) with a
public, SEBI-mandated, directly scrapable proxy for the same underlying
hypothesis -- that insiders sense distress before outsiders do.

SEBI LODR Regulation 30 requires listed companies to disclose, within a
fixed window, the resignation of directors, the CFO, the company
secretary, or the statutory auditor. A cluster of such resignations is a
well-documented pre-crash signal in Indian markets (DHFL, IL&FS, Yes Bank
all saw resignation waves before their collapses) -- a stronger-grounded,
and actually testable, analogue to "employee sentiment" than a review
aggregator's star rating.

Uses the same BSE announcements API and scraping pattern already used by
transcript_collector.py (same endpoint, same session/rate-limit
conventions), filtered to resignation-related announcement text instead
of transcript-related text. No new site, no new robots.txt concern --
this is the same bseindia.com API this pipeline already scrapes.
"""

import sys
import re
import json
import time
import requests
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.utils.helpers import logger, update_progress

RESIGNATIONS_DIR = RAW_DIR / "kmp_resignations"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.bseindia.com/",
}

RESIGNATION_KEYWORDS = re.compile(
    r"resign|resignation|cessation|ceased to be|stepped down|relieved",
    re.IGNORECASE,
)
ROLE_KEYWORDS = {
    "auditor": re.compile(r"auditor", re.IGNORECASE),
    "director": re.compile(r"director", re.IGNORECASE),
    "cfo": re.compile(r"chief financial officer|\bcfo\b", re.IGNORECASE),
    "company_secretary": re.compile(r"company secretary", re.IGNORECASE),
    "ceo_md": re.compile(r"managing director|chief executive officer|\bceo\b|\bmd\b", re.IGNORECASE),
}


def _extract_quarter(date_str: str) -> str:
    m = re.search(r"(\d{4})-(\d{2})-\d{2}", str(date_str))
    if not m:
        return "UNKNOWN"
    yr, mo = int(m.group(1)), int(m.group(2))
    q = (mo - 1) // 3 + 1
    return f"{yr}Q{q}"


def scrape_resignations(bse_code: str, session: requests.Session) -> list:
    results = []
    if not bse_code:
        return results

    url = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
    for year in range(2015, 2025):
        params = {
            "strCat": "-1",
            "strPrevDate": f"{year}0101",
            "strScrip": bse_code,
            "strSearch": "P",
            "strToDate": f"{year}1231",
            "strType": "C",
            "subcategory": "-1",
        }
        try:
            r = session.get(url, params=params, timeout=15)
            if r.status_code != 200:
                time.sleep(0.3)
                continue
            for ann in r.json().get("Table", []):
                sub = str(ann.get("NEWSSUB", ""))
                if not RESIGNATION_KEYWORDS.search(sub):
                    continue
                role = next((name for name, pat in ROLE_KEYWORDS.items() if pat.search(sub)), "other_kmp")
                date_str = str(ann.get("DT_TM", ""))
                results.append({
                    "date": date_str,
                    "quarter": _extract_quarter(date_str),
                    "role": role,
                    "text": sub,
                })
            time.sleep(0.3)
        except Exception as e:
            logger.debug(f"KMP resignation scrape failed for {bse_code} {year}: {e}")
    return results


def run_phase_1f():
    logger.info("=== PHASE 1F: KMP/Director/Auditor Resignation Scraper ===")
    RESIGNATIONS_DIR.mkdir(parents=True, exist_ok=True)

    universe_path = PROCESSED_DIR / "universe.csv"
    code_map_path = PROCESSED_DIR / "bse_code_map.json"
    if not universe_path.exists() or not code_map_path.exists():
        logger.error("Missing universe.csv or bse_code_map.json. Run Phase 1A/1C first.")
        update_progress("FAILED", "Phase 1F: KMP Resignation Scraper", "Missing universe or BSE code map")
        return pd.DataFrame()

    universe_df = pd.read_csv(universe_path)
    bse_code_map = json.loads(code_map_path.read_text())

    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.bseindia.com", timeout=10)
        time.sleep(1.5)
    except Exception as e:
        logger.warning(f"BSE session init failed: {e}")

    checked, with_hits, total_events = 0, 0, 0
    for _, row in universe_df.iterrows():
        symbol = str(row["nse_symbol"]).strip().upper()
        bse_code = bse_code_map.get(symbol, "")
        out_path = RESIGNATIONS_DIR / f"{symbol}.json"
        if out_path.exists():
            checked += 1
            continue
        if not bse_code:
            continue

        events = scrape_resignations(bse_code, session)
        out_path.write_text(json.dumps(events, indent=2))
        checked += 1
        if events:
            with_hits += 1
            total_events += len(events)

    note = f"Checked {checked}/{len(universe_df)} companies; {with_hits} with >=1 resignation event; {total_events} total events found"
    logger.info(note)
    update_progress("DONE" if checked > 0 else "FAILED", "Phase 1F: KMP Resignation Scraper", note)
    return universe_df


if __name__ == "__main__":
    run_phase_1f()
