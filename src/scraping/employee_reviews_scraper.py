"""
Phase 1E (exploratory): Employee Review Sentiment Scraper
Attempts to collect public aggregate employee-review data (rating,
review text) per company from public review aggregators, as a candidate
feature for an M7 ablation.

Before scraping any source, we check robots.txt for rules naming
AI/LLM-affiliated crawlers (this pipeline is driven by Claude). As of
this writing, the major Indian/global employee-review aggregators
(AmbitionBox, Glassdoor, Indeed) explicitly list crawlers such as
"claudebot", "anthropic-ai", "Claude-Web", "Claude-User" as disallowed
from the entire site -- not a generic rate-limit rule, but a named
opt-out directed at AI agents specifically. We honor that and do not
scrape these sources under a different user-agent string; doing so would
be circumventing a rule aimed specifically at this kind of pipeline.

Given that, this phase currently returns zero coverage by design. It is
kept as a real, runnable check (not a stub) so that if a source's policy
changes, or a licensed/consented data feed becomes available, only the
`SOURCES` list and `fetch_company_reviews()` need to change -- the
caching, feature-assembly, and ablation wiring downstream already handle
partial/zero coverage gracefully (same pattern as other phases).
"""

import sys
import json
import urllib.robotparser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.utils.helpers import logger, update_progress, log_assumption

AI_AGENT_TOKENS = [
    "claudebot", "claude-web", "claude-user", "claude-searchbot",
    "anthropic-ai", "gptbot", "chatgpt-user", "ccbot", "cohere-ai", "cohere",
]

SOURCES = [
    ("AmbitionBox", "https://www.ambitionbox.com"),
    ("Glassdoor", "https://www.glassdoor.co.in"),
    ("Indeed", "https://www.indeed.com"),
]

REVIEWS_DIR = RAW_DIR / "employee_reviews"


def ai_agent_blocked(base_url: str) -> bool:
    """Return True if robots.txt names an AI-agent UA with a site-wide disallow."""
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{base_url}/robots.txt")
    try:
        rp.read()
    except Exception as e:
        logger.warning(f"Could not read robots.txt for {base_url}: {e}")
        return False
    for token in AI_AGENT_TOKENS:
        try:
            if not rp.can_fetch(token, f"{base_url}/"):
                return True
        except Exception:
            continue
    return False


def check_sources() -> dict:
    status = {}
    for name, url in SOURCES:
        blocked = ai_agent_blocked(url)
        status[name] = "blocked_for_ai_agents" if blocked else "not_checked_further"
        logger.info(f"{name}: {status[name]}")
    return status


def run_phase_1e():
    logger.info("=== PHASE 1E: Employee Review Sentiment (exploratory) ===")
    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    status = check_sources()
    blocked = [name for name, s in status.items() if s == "blocked_for_ai_agents"]

    summary_path = PROCESSED_DIR / "employee_review_source_status.json"
    summary_path.write_text(json.dumps(status, indent=2))

    if len(blocked) == len(SOURCES):
        msg = (f"All {len(SOURCES)} candidate sources ({', '.join(blocked)}) disallow "
               f"AI-agent crawlers by name in robots.txt. Skipping scrape; M7 (employee "
               f"sentiment) feature coverage = 0%.")
        logger.warning(msg)
        log_assumption(f"Employee review scrape skipped: {msg}")
        update_progress("FAILED", "Phase 1E: Employee Review Sentiment", msg)
        return {}

    logger.info(f"{len(SOURCES) - len(blocked)} source(s) not blocked for AI agents; "
                f"scraping not yet implemented for them in this pass.")
    update_progress("FAILED", "Phase 1E: Employee Review Sentiment",
                    "No AI-agent-permitted source available this run")
    return {}


if __name__ == "__main__":
    run_phase_1e()
