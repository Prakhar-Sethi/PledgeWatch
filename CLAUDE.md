# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

PledgeWatch: early-warning system for Indian stock crashes driven by promoter share pledging. Multi-modal XGBoost classifier (pledge data + price/financial ratios + LLM-extracted earnings-call tone) with SHAP explainability, written up as a Springer LNCS paper for PAKDD 2027 (`paper/main.tex`, compile with `cd paper && tectonic main.tex`).

## Commands

```bash
pip install -r requirements.txt

# Full resumable pipeline (reads PROGRESS.md, skips completed steps)
python run_all.py

# Individual phases, in dependency order
python -m src.scraping.bse_scraper
python -m src.scraping.nse_price_fetcher
python -m src.scraping.transcript_collector
python -m src.scraping.build_crash_labels
python -m src.features.pledge_features
python -m src.features.financial_features
python -m src.features.tone_extractor
python -m src.features.assemble_dataset
python -m src.modeling.train
python -m src.modeling.baselines
python -m src.modeling.evaluate
python -m src.modeling.train_timeseries   # separate process (torch/xgboost OpenMP)
python -m src.modeling.shap_analysis
python -m src.modeling.robustness
```

No test suite, linter, or build step exists in this repo.

## Architecture

Pipeline is five sequential phases, each phase a module with a `run_phase_*` entrypoint that `run_all.py` imports and calls. State lives in `PROGRESS.md`: `run_all.py` parses `[DONE] ... | <step name> |` lines out of it to decide what to skip, and every phase function calls `update_progress()` (in `src/utils/helpers.py`) on completion/failure. **To force a phase to re-run, delete or edit its line in `PROGRESS.md`** — there is no CLI flag for this.

1. **Scraping** (`src/scraping/`) — `bse_scraper.py` builds the company universe + pledge disclosures (NSE XBRL, BSE fallback); `nse_price_fetcher.py` pulls OHLCV via `yfinance`/`nsepython`; `transcript_collector.py` scrapes earnings-call transcripts from Screener.in / BSE Announcements API; `build_crash_labels.py` derives crash labels from price drawdowns.
2. **Features** (`src/features/`) — `pledge_features.py` and `financial_features.py` are pure transforms over scraped data; `tone_extractor.py` calls an LLM per transcript to score distress tone, caching every response to `data/raw/transcripts/tone_cache/` (never re-calls for a cached transcript); `assemble_dataset.py` joins everything into `data/processed/master_dataset.parquet` and performs the temporal train/val/test split.
3. **Modeling** (`src/modeling/`) — `train.py` fits the M1–M5 ablation variants (see below), `evaluate.py` computes AUC-ROC/AUC-PR with bootstrap CIs into `data/processed/results_table.csv`, `shap_analysis.py` generates SHAP global/beeswarm/per-company figures into `paper/figures/`.
4. **Paper filling** — `run_all.py`'s `fill_paper_placeholders()` substitutes `\INPUT{...}` tokens in `paper/main.tex` directly from `results_table.csv` / `master_dataset.parquet`. Edit the `\INPUT{}` placeholders in the LaTeX, not hardcoded numbers — rerunning the pipeline overwrites them.

All paths/dates/thresholds are centralized in `config.yaml`, loaded once by `src/utils/config.py` into module-level constants (`RAW_DIR`, `TRAIN_END`, `CRASH_THRESHOLD`, `CLAUDE_MODEL`, etc.) — import constants from there rather than reading `config.yaml` directly, and directories it lists are auto-created on import.

### Naming mismatch: "Claude" config key is DeepSeek

`config.yaml`'s `claude:` block and `src/utils/config.py`'s `CLAUDE_MODEL` constant actually configure **DeepSeek V3** (`deepseek/deepseek-chat-v3-0324`), called via the OpenAI-compatible `openai` SDK against `https://api.aicredits.in/v1` in `tone_extractor.py`. The variable/config keys are still named `claude`/`CLAUDE_MODEL` for import compatibility only — don't assume they configure Anthropic's API when touching this phase. README and requirements.txt have been corrected to match; the key name itself is unchanged.

### Model ablation (M1–M5)

M4 (full model) vs M5 (tone features dropped) is the key comparison isolating tone's incremental value. Both run on the full universe (tone imputed -1 where no transcript), so M5 is identical to M2; only M3 (tone only) uses the transcript-available subset. XGBoost tree complexity is chosen per model on validation (`XGB_GRID`); baselines B1–B4 live in `baselines.py`, robustness checks in `robustness.py`. See README.md "Model Variants".

### Crash labels

`max_drawdown(t, t+182d) >= 30%` from measured prices only; ten hardcoded reference episodes (`SEED_CRASHES` in `build_crash_labels.py`) are checked against labels (`data/labels/reference_crash_check.csv`) but not forced positive. Auto-lowering threshold to 25% if positives fall below 20 is also there, not `config.yaml`. Temporal split boundaries (`train_end`/`val_end`) are in `config.yaml`; `assemble_dataset.py` additionally marks `censored` (no full forward window) and `purged` (label window crosses split end) rows, which are excluded from train/val/test.

### Pledge quarters are calendar quarters

`bse_scraper._normalize_quarter` used to emit fiscal-quarter numbers with the calendar year; raw CSVs were migrated by `scripts/fix_pledge_quarter_basis.py` (marker `data/raw/bse_pledging/QUARTER_BASIS.txt`). Don't re-run the migration on freshly scraped data.

## Working with this repo

- `pipeline.log` / `pipeline_run.log` and `assumptions.log` record what the last actual run did and any judgment calls the scraper/pipeline made (e.g. fallback data sources used, companies skipped) — check these before assuming a data gap is a bug.
- Tone extraction needs `AICREDITS_API_KEY` set (`OPENROUTER_API_KEY`/`ANTHROPIC_API_KEY` are read as fallbacks but won't authenticate against the hardcoded `aicredits.in` endpoint) — missing-key failures show up as `[FAILED] ... Phase 2C ... API key missing` in `PROGRESS.md` and leave `tone_available=0` rows in the dataset rather than aborting the pipeline.
