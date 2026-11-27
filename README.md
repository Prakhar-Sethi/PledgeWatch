# PledgeWatch

**Early warning system for Indian stock crashes driven by promoter share pledging.**

Predicts equity distress 3-6 months before it materialises, using only publicly available data. Combines BSE shareholding disclosures, NSE price history, and LLM-extracted tone from earnings call transcripts in a multi-modal XGBoost classifier with full SHAP explainability.

---

## Why This Exists

Promoter share pledging is a structural feature of Indian capital markets. When pledged collateral falls below loan-to-value thresholds, lenders trigger forced sales, accelerating the very price decline that caused the margin call. This reflexive mechanism drove some of the worst crashes in recent Indian market history: DHFL, Zee Entertainment, Reliance Capital, IL&FS Engineering, Yes Bank.

SEBI mandates quarterly disclosure of pledged shares, yet no accessible, predictive tool existed to act on this data systematically. PledgeWatch fills that gap.

---

## Architecture

```
pledge_warning/
├── data/
│   ├── raw/
│   │   ├── bse_pledging/          # Per-company quarterly shareholding CSVs
│   │   ├── nse_prices/            # Daily OHLCV + return features
│   │   └── transcripts/
│   │       └── tone_cache/        # Cached LLM responses (no re-calls)
│   ├── processed/                 # Feature parquets, model artifacts
│   └── labels/
│       └── crash_events.csv       # Labeled company-quarters
├── src/
│   ├── scraping/
│   │   ├── bse_scraper.py         # BSE shareholding scraper + NSE fallback
│   │   ├── nse_price_fetcher.py   # yfinance + nsepython fallback
│   │   └── transcript_collector.py# Screener.in + BSE API, Q&A/CEO split
│   ├── features/
│   │   ├── pledge_features.py     # Delta, acceleration, momentum features
│   │   ├── financial_features.py  # Price + Screener.in ratio features
│   │   ├── tone_extractor.py      # LLM tone extraction with disk cache
│   │   └── assemble_dataset.py    # Master dataset assembly + temporal split
│   ├── modeling/
│   │   ├── train.py               # M1-M5 XGBoost ablation training
│   │   ├── evaluate.py            # AUC-ROC/PR + bootstrap CIs
│   │   └── shap_analysis.py       # SHAP global, beeswarm, waterfall plots
│   └── utils/
│       ├── config.py              # Centralised paths and config loading
│       └── helpers.py             # Logging, progress tracking, retries
├── paper/
│   ├── main.tex                   # Full IEEE conference paper (IEEEtran)
│   └── figures/                   # Auto-generated SHAP and timeseries plots
├── config.yaml
├── requirements.txt
├── run_all.py                     # Resumable end-to-end pipeline
└── PROGRESS.md                    # Live step-by-step execution log
```

---

## Data Sources

| Source | What | How |
|---|---|---|
| BSE Corporate Portal | Quarterly promoter shareholding + pledge counts | `requests` + `BeautifulSoup`, NSE bulk CSV fallback |
| NSE / yfinance | Daily OHLCV price history 2014-2024 | `yfinance (.NS)`, `nsepython` fallback |
| Screener.in | Earnings call transcript PDFs + financial ratios | HTTP scraper, `PyMuPDF` for PDF text extraction |
| BSE Announcements API | Transcript PDF fallback | JSON API filtered by announcement type |
| DeepSeek V3 (via aicredits.in) | Tone feature extraction from CEO speech | OpenAI-compatible `openai` SDK, 9 structured scores per transcript |

---

## Feature Groups

### Pledge Features (9)
| Feature | Description |
|---|---|
| `pledge_pct_promoter` | % of promoter shares pledged |
| `pledge_pct_total` | % of total shares pledged |
| `pledge_change_1q` | Quarter-on-quarter delta |
| `pledge_change_2q` | Two-quarter delta |
| `pledge_acceleration` | Change-in-change (second derivative) |
| `pledge_high_flag` | Binary: pledge > 50% |
| `pledge_rising_3q` | Binary: rising 3 consecutive quarters |
| `pledge_pct_4q_max` | Rolling 4-quarter maximum |
| `pledge_pct_vs_4q_max` | Distance from rolling max |

### Price + Financial Features (11)
`price_return_3m`, `price_return_6m`, `price_volatility_60d`, `price_vs_52w_high`, `volume_spike_flag`, `market_cap_log`, `debt_to_equity`, `interest_coverage`, `current_ratio`, `roe_ttm`, `revenue_growth_yoy`

### LLM Tone Features (9)
Extracted from CEO/MD Q&A speech turns via DeepSeek V3 (OpenAI-compatible API, `aicredits.in` proxy):

| Score | What it measures |
|---|---|
| `evasiveness_score` | Deflection and non-answers under analyst questioning |
| `confidence_score` | Forward-looking positive language |
| `debt_mention_count` | Frequency of debt/pledging/borrowing references |
| `reassurance_score` | Over-reassurance language ("everything is fine") |
| `analyst_tension_score` | Hostility or defensiveness in Q&A responses |
| `guidance_vagueness_score` | Vagueness about future plans or guidance |
| `liquidity_stress_mentions` | Cash flow / liquidity / working capital references |
| `tone_shift_flag` | Q&A tone noticeably different from prepared statement |
| `overall_distress_score` | Holistic financial distress signal (0-10) |

---

## Model Variants

| Model | Features | Dataset |
|---|---|---|
| M1 | Pledge only | Full universe |
| M2 | Pledge + Price + Financial | Full universe |
| M3 | Tone only | Transcript-available subset |
| M4 | All features (full model) | Full universe; tone = -1 where no transcript |
| M5 | M2 features (no tone), same rows as M4 — identical to M2 by construction | Full universe |
| M6 | GRU + attention over an 8-quarter window of M4 features (sequential, PyTorch) | Full universe |
| M7 | M4 features + employee review sentiment | Tone + employee-review subset (currently 0% coverage, see below) |
| M8 | M4 features + KMP/director/auditor resignation signal | Full universe, imputed where not yet scraped (partial coverage, see below) |

M4 vs M5 is the critical ablation: identical rows, identical tuning procedure, only difference is presence of tone features. (Because M4 is trained on the full universe with tone imputed, M5 is literally M2.) **On the current test split this does not show tone adding value** — M5 matches or slightly exceeds M4 on both AUC-ROC and AUC-PR, within bootstrap CI overlap (see `CHANGES.md` for why an earlier draft of the paper claimed the opposite, and the placeholder-substitution bug that let that go unchecked).

M6 is trained by `src/modeling/train_timeseries.py` and evaluated with the same metrics as M1-M5; it underperforms the best XGBoost variant on AUC-ROC but attains the highest AUC-PR of all six models — a mixed result, reported as such.

M7 is specified in `train.py`/`evaluate.py` but not trainable right now: `src/scraping/employee_reviews_scraper.py` checks `robots.txt` on public review aggregators (AmbitionBox, Glassdoor, Indeed) first, and all three explicitly disallow AI-agent crawlers by name — so no employee review data is collected, by design, rather than scraped around that policy.

M8 is the practical alternative to M7: `src/scraping/kmp_resignation_scraper.py` pulls director/CFO/company-secretary/auditor resignation disclosures (SEBI LODR Reg. 30) from the same BSE announcements API already used for transcripts — no robots.txt conflict, no new source. A resignation cluster is a well-documented pre-crash signal (DHFL, IL&FS, Yes Bank); our own scrape already found ZEEL had 3 director resignations clustered in 2019Q4, matching this paper's own crash case study for ZEEL. BSE's API is slow (~2 min/company); M8 can be trained on whatever coverage exists (run `kmp_resignation_scraper.py` → `kmp_resignation_features.py` → `assemble_dataset.py` → `train.py`/`evaluate.py`), and its reported result should be read against the coverage noted in the paper at the time it was trained.

**XGBoost config:** `n_estimators=500`, `lr=0.05`, `subsample=0.8`, `colsample=0.8`, early stopping on validation AUC-PR (patience=50), `scale_pos_weight` = train neg/pos ratio. `max_depth` ∈ {1,2,3,4,6} × `min_child_weight` ∈ {1,10,50} is selected per model on validation AUC-PR (`XGB_GRID` in `train.py`); the earlier fixed `max_depth=4` scores near chance on validation once boundary rows are purged, and is kept only as a sensitivity check (`robustness/seeds.csv`).

**Baselines (`src/modeling/baselines.py`):** B1 logistic regression, B2 random forest (both on the 16 informative M2 features, regularisation chosen on validation), B3 rank-by-60-day-volatility rule, B4 rank-by-pledge-% rule. On the current test split the volatility rule is the strongest ranker (see `results_table.csv`); any claimed model gain must be read against it.

**Robustness (`src/modeling/robustness.py` → `data/processed/robustness/`):** paired bootstrap differences, 10-seed retraining, expanding-window walk-forward folds (2021, 2022, 2023–24H1, tuned inside each fold), COVID-quarter exclusion, pledged vs. unpledged subgroups, crash-onset detection, and pledge-coverage-by-year.

**M6 (GRU) config:** 8-quarter window, 2-layer bidirectional GRU (hidden=32) + additive attention pooling, `BCEWithLogitsLoss` with a pos_weight matching XGBoost's `scale_pos_weight`, early stopping on validation AUC-PR (patience=20, max 200 epochs). Requires `torch` (CPU is sufficient for this dataset size).

---

## Crash Labels

A company-quarter is labeled as a crash event if:

```
max_drawdown(t, t+180d) >= 30%
```

Labels come from measured drawdowns only. Ten well-known episodes (DHFL 2019Q3, ZEEL 2019Q3, RELCAPITAL 2019Q3, YESBANK 2020Q1, FRETAIL 2020Q3, ZEEMEDIA 2019Q3, ILFSENGG 2018Q4, ADANIENT 2023Q1, RCOM 2019Q2, JETAIRWAYS 2019Q1) are checked against the measured labels in `data/labels/reference_crash_check.csv` (7 detected; DHFL and ILFSENGG have no price data; ADANIENT 2023Q1 is mis-timed, 15% drawdown) but are no longer forced positive. If the positive class remains below 20 events, threshold auto-lowers to 25%.

**Temporal split:** Train 2015Q1-2020Q4 | Val 2021Q1-2022Q4 | Test 2023Q1-2024Q4, with point-in-time controls:
- pledge and tone features lagged one quarter to their publication dates;
- rows without a full 182-day forward price window are `censored` (test effectively ends 2024Q2);
- rows whose label window crosses the end of their split (2020Q3-Q4, 2022Q3-Q4) are `purged`;
- imputation uses training-split medians only.

**Pledge quarter basis:** pledge rows are keyed to calendar quarters. Data scraped before 2026-11-27 used fiscal-quarter numbers with the calendar year (Mar-2020 → "2020Q4") and was migrated by `scripts/fix_pledge_quarter_basis.py`.

---

## Running the Pipeline

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key (required for tone extraction only)
export AICREDITS_API_KEY=...

# Run full pipeline (resumable at any point)
cd pledge_warning
python run_all.py
```

The pipeline is fully resumable. `PROGRESS.md` tracks every completed step. Re-running skips completed steps automatically. If a phase fails, the pipeline continues with available data and logs the failure.

Individual phases can be run standalone:

```bash
python -m src.scraping.bse_scraper
python -m src.scraping.nse_price_fetcher
python -m src.scraping.transcript_collector
python -m src.scraping.build_crash_labels
python -m src.features.pledge_features
python -m src.features.financial_features
python -m src.features.tone_extractor
python -m src.scraping.employee_reviews_scraper   # checks robots.txt; 0% coverage by current site policy
python -m src.features.employee_sentiment_features
python -m src.features.assemble_dataset
python -m src.modeling.train
python -m src.modeling.baselines
python -m src.modeling.evaluate
python -m src.modeling.train_timeseries  # M6, separate process (torch/xgboost OpenMP clash); appends to results_table.csv
python -m src.modeling.shap_analysis
python -m src.modeling.robustness        # after M6, so M6 is in the paired bootstrap
```

**Near-real-time transcript monitoring.** `src/scraping/realtime_transcript_monitor.py` re-checks transcript sources for newly-published earnings calls, scores only the new ones, and refreshes the dataset + a live M4 risk score. It is not scheduled automatically — invoke it on whatever cadence you want (e.g. a cron entry):

```bash
python -m src.scraping.realtime_transcript_monitor
# e.g. cron: 0 */6 * * * cd /path/to/PledgeWatch && python -m src.scraping.realtime_transcript_monitor
```

---

## Outputs

| Output | Path |
|---|---|
| Master dataset | `data/processed/master_dataset.parquet` |
| Model artifacts | `data/processed/models/*.pkl` |
| Evaluation results | `data/processed/results_table.csv` |
| SHAP importance | `data/processed/shap_importance.csv` |
| Figures | `paper/figures/*.png` |
| Research paper | `paper/main.tex` |
| Execution log | `pipeline.log` |
| Assumptions | `assumptions.log` |

---

## Research Paper

`paper/main.tex` is a complete IEEE two-column conference paper targeting DSAA 2025 Application Track. All result placeholders (`\INPUT{...}`) are filled automatically by `run_all.py` from actual evaluation outputs. Figures are generated by `shap_analysis.py` and referenced directly from `paper/figures/`.

---

## Requirements

Python 3.10+. Key dependencies:

```
xgboost>=2.0.0        scikit-learn>=1.4.0    shap>=0.44.0
pandas>=2.0.0         numpy>=1.26.0          pyarrow>=14.0.0
openai>=1.0.0         yfinance>=0.2.36       PyMuPDF>=1.23.0
requests>=2.31.0      beautifulsoup4>=4.12.0 matplotlib>=3.8.0
nsepython>=2.0        seaborn>=0.13.0        plotly>=5.18.0
```

---

## Limitations

- Positive class is small in absolute terms (historically significant but rare events)
- Pledge disclosures exist in the scrape only from 2018 onward, so pledge availability is confounded with calendar time
- Financial ratios (Screener.in) were unavailable for every row and are a constant -1; `market_cap_log` is log(close price), not market capitalisation
- The 30% drawdown label is not volatility-adjusted; a rank-by-volatility rule is a strong baseline
- Universe is a hardcoded 262-name snapshot including known distress cases (not survivorship-free)
- Transcript coverage is incomplete for smaller-cap companies
- Threshold-based labeling may mislabel distress events that were subsequently reversed
- LLM tone extraction quality degrades for Hindi-English code-switched earnings calls

---

## License

MIT
