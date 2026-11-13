"""
Near-real-time transcript monitor.
Re-checks sources for newly published earnings-call transcripts since the
last run, scores only the new ones, and refreshes the master dataset +
a live M4 risk score for the affected company-quarters.

"Real-time" here means minimizing the latency between a transcript's
publication and its risk score being updated (hours, via a scheduled
check) -- earnings calls themselves are inherently quarterly events, so
this does not provide continuous intra-quarter monitoring. Intended to be
invoked on a schedule (e.g. cron); this script does not install one.
"""

import sys
import json
import pickle
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.config import TRANSCRIPTS_DIR, PROCESSED_DIR, MODELS_DIR
from src.utils.helpers import logger, update_progress

STATE_PATH = TRANSCRIPTS_DIR / "last_checked.json"


def load_state() -> dict:
    if STATE_PATH.exists():
        with open(STATE_PATH) as f:
            return json.load(f)
    return {}


def save_state(state: dict):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def find_new_transcripts(state: dict) -> list:
    """Compare transcript files on disk against last-seen state; return new (symbol, quarter) stems."""
    new_items = []
    for tf in TRANSCRIPTS_DIR.glob("*.json"):
        if tf.name == "last_checked.json":
            continue
        stem = tf.stem
        if stem not in state:
            new_items.append(stem)
    return new_items


def score_updated_rows(stems: list):
    """Load M4_full and score the newly tone-updated company-quarters."""
    model_path = MODELS_DIR / "M4_full.pkl"
    dataset_path = PROCESSED_DIR / "master_dataset.parquet"
    if not model_path.exists() or not dataset_path.exists():
        logger.warning("M4_full model or master_dataset.parquet missing; skipping live scoring.")
        return

    import pandas as pd
    with open(model_path, "rb") as f:
        model_dict = pickle.load(f)
    model, features = model_dict["model"], model_dict["features"]

    df = pd.read_parquet(dataset_path)
    pairs = set()
    for stem in stems:
        parts = stem.rsplit("_", 1)
        if len(parts) == 2:
            pairs.add((parts[0], parts[1]))

    if not pairs:
        return

    mask = df.apply(lambda r: (r["nse_symbol"], r["quarter"]) in pairs, axis=1)
    subset = df[mask].copy()
    if subset.empty:
        logger.info("No matching rows in master_dataset for newly scored transcripts.")
        return

    avail = [f for f in features if f in subset.columns]
    X = subset[avail].fillna(-1)
    scores = model.predict_proba(X)[:, 1]
    for (_, row), score in zip(subset.iterrows(), scores):
        logger.info(f"LIVE SCORE: {row['nse_symbol']} {row['quarter']} -> risk={score:.3f}")


def run_realtime_monitor():
    logger.info("=== Near-Real-Time Transcript Monitor ===")
    state = load_state()

    from src.scraping.transcript_collector import run_phase_1c
    from src.features.tone_extractor import run_phase_2c
    from src.features.assemble_dataset import run_phase_2d

    before = set(f.stem for f in TRANSCRIPTS_DIR.glob("*.json") if f.name != "last_checked.json")
    run_phase_1c()
    after = set(f.stem for f in TRANSCRIPTS_DIR.glob("*.json") if f.name != "last_checked.json")
    new_items = sorted(after - before - set(state.keys()))

    if not new_items:
        logger.info("0 new transcripts found since last check.")
        update_progress("DONE", "Realtime Monitor: Check Transcripts", "0 new transcripts")
        return

    logger.info(f"{len(new_items)} new transcripts found: {new_items[:10]}{'...' if len(new_items) > 10 else ''}")
    run_phase_2c()
    run_phase_2d()
    score_updated_rows(new_items)

    ts = datetime.now().isoformat()
    for item in new_items:
        state[item] = ts
    save_state(state)

    note = f"{len(new_items)} new transcripts scored and dataset refreshed"
    update_progress("DONE", "Realtime Monitor: Check Transcripts", note)
    logger.info(note)


if __name__ == "__main__":
    run_realtime_monitor()
