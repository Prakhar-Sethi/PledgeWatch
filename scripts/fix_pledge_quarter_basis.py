"""
One-time migration: relabel pledge CSVs scraped with the old fiscal-quarter
mapping in bse_scraper._normalize_quarter to calendar quarters.

Old mapping (calendar year kept, fiscal quarter number):
    Apr-Jun -> YQ1, Jul-Sep -> YQ2, Oct-Dec -> YQ3, Jan-Mar -> YQ4
Calendar equivalent:
    YQ1 -> YQ2,     YQ2 -> YQ3,     YQ3 -> YQ4,     YQ4 -> YQ1
The map is a bijection within each year, so no rows collide.

Writes data/raw/bse_pledging/QUARTER_BASIS.txt; refuses to run twice.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BSE_DIR = ROOT / "data" / "raw" / "bse_pledging"
MARKER = BSE_DIR / "QUARTER_BASIS.txt"
FISCAL_TO_CAL = {1: 2, 2: 3, 3: 4, 4: 1}


def to_calendar(q: str) -> str:
    m = re.fullmatch(r"(\d{4})Q([1-4])", str(q).strip())
    if not m:
        raise ValueError(f"unexpected quarter {q!r}")
    return f"{m.group(1)}Q{FISCAL_TO_CAL[int(m.group(2))]}"


def main() -> int:
    if MARKER.exists():
        print(f"Already migrated ({MARKER.read_text().strip()}); nothing to do.")
        return 0
    files = sorted(BSE_DIR.glob("*.csv"))
    for f in files:
        df = pd.read_csv(f)
        df["quarter"] = df["quarter"].map(to_calendar)
        assert not df["quarter"].duplicated().any(), f
        df.sort_values("quarter").to_csv(f, index=False)
    MARKER.write_text("calendar (migrated from fiscal-number labels by scripts/fix_pledge_quarter_basis.py)\n")
    print(f"Migrated {len(files)} files to calendar quarters.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
