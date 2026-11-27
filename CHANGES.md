# Changes: point-in-time audit and baselines (2026-11-27/28)

Audit for the final B.Tech report. Every change below was checked against the
data; numbers are in `data/processed/results_table.csv` and
`data/processed/robustness/`.

1. **Pledge quarter bug.** `bse_scraper._normalize_quarter` mapped months to
   Indian fiscal-quarter numbers but kept the calendar year (Mar-2020 ->
   "2020Q4", Jun-2020 -> "2020Q1"), while prices and labels use calendar
   quarters. Every pledge row was misaligned (Q1-Q3 shifted one quarter early,
   cancelling the publication lag; March data shifted three quarters late).
   Fixed the scraper; migrated raw CSVs with `scripts/fix_pledge_quarter_basis.py`.
2. **Seed labels no longer forced.** Forcing made DHFL 2019Q3 (no price data,
   all features missing) and ADANIENT 2023Q1 (15% drawdown, test split)
   positives. Seeds are now a reference check (`data/labels/reference_crash_check.csv`):
   7/10 detected by measured drawdown.
3. **Purged split.** Rows whose 182-day label window crosses the end of their
   split (910 rows: 2020Q3-Q4, 2022Q3-Q4) are excluded.
4. **XGBoost tuned on validation.** With purging, the fixed max_depth=4 config
   scores AUC 0.51 on validation and 0.42 on test (10 seeds: 0.47 +/- 0.06).
   Tree depth / min_child_weight are now selected on validation AUC-PR
   (selects depth 1 for M2/M4/M5/M8). The fixed config is reported as a
   sensitivity check only.
5. **Baselines added** (logistic regression, random forest, volatility rule,
   pledge rule). The volatility rule is the strongest ranker on test
   (AUC 0.843 vs 0.720 for M2) and in every walk-forward fold.
6. **Robustness module**: paired bootstrap, 10 seeds, walk-forward (tuned
   inside each fold), COVID exclusion, subgroups, onsets, pledge coverage.
7. **Evaluation**: Brier score, recall in top decile, F1 threshold chosen on
   validation; per-row test scores saved to `test_scores.parquet`.
8. **M6** imputes with training medians (was all-split medians).
9. **Removed** a synthetic-data fallback in the DHFL timeseries figure and
   stale figures (`shap_dhfl.png`, `zeel_timeseries.png`).

Known, documented, not fixed: pledge data exists only from 2018 (pledge
availability is confounded with time); financial ratios are a constant
sentinel; `market_cap_log` is log price; transcript quarter keys mix
discussed-quarter and announcement-quarter (both conservative, never
earlier than publication). `paper/main.tex` reflects the pre-audit pipeline
(commit 86cbf3d) and has not been updated.

# Changes: faculty-suggestion round (2026-11-13)

Faculty gave four suggestions on PledgeWatch: (1) also train a time-series
model, (2) support predictions with real-time transcript analysis, (3)
check the work against the literature for novelty, (4) consider whether
internal-employee statements can support predictions. This log records
what was actually built, what was found, and why, including two things
that turned out to need correcting rather than just implementing.

## 1. Time-series model (M6)

Added `src/modeling/train_timeseries.py`: a GRU + attention-pooling
sequence classifier trained on 8-quarter windows of the same features and
labels as the panel XGBoost models (M1-M5), evaluated with the same
metrics/bootstrap-CI code. Chose GRU+attention over Transformer-family
architectures (TFT, PatchTST) because company histories here are short
(<=40 quarters) and the positive class is small -- conditions under which
attention-heavy sequence models tend to overfit and gradient-boosted
trees tend to hold their own (Shwartz-Ziv & Armon, 2022).

**Result, honestly reported**: M6 does not beat the best XGBoost variant
on AUC-ROC (0.650 vs. 0.666) and is statistically indistinguishable from
M4 (its closest panel counterpart) given CI overlap, but it attains the
*highest* AUC-PR, Prec@Top10%, and F1 of all six models (0.120 vs. 0.084
for the next-best). This is a genuinely mixed result, not a clean win or
loss, and is written up that way in the paper.

Wired into `run_all.py` after Phase 3B (evaluate), so it appends to
`results_table.csv` without being overwritten. Added `torch>=2.0.0` to
`requirements.txt`.

## 2. Near-real-time transcript monitoring

Added `src/scraping/realtime_transcript_monitor.py`, which re-checks
transcript sources, scores only newly-published transcripts (reusing the
existing disk-cache in `tone_extractor.py`), refreshes the master
dataset, and logs an updated M4 risk score for the affected
company-quarters. "Real-time" here means reduced publish-to-score
latency, not continuous intra-quarter monitoring -- earnings calls are
quarterly events. No cron job was installed; the script is meant to be
invoked on a schedule the user sets up themselves.

## 3. Employee-review sentiment (M7) -- blocked, not silently dropped

Added `src/scraping/employee_reviews_scraper.py` and
`src/features/employee_sentiment_features.py`. Before scraping, checked
`robots.txt` on AmbitionBox, Glassdoor, and Indeed and found that all
three explicitly name AI/LLM-affiliated crawlers (`claudebot`,
`anthropic-ai`, `Claude-Web`, `Claude-User`) as disallowed site-wide --
not a generic bot throttle, a targeted opt-out. Since this pipeline is
itself Claude-orchestrated, we did not route around that with a
different user-agent string. Result: 0/262 companies with employee
review data this run, logged explicitly (`assumptions.log`,
`PROGRESS.md`) rather than fabricated or hidden. M7 is specified in
`train.py`/`evaluate.py` (feature list, ablation config, test-set
wiring) and will train automatically once real data exists, but is
reported in the paper as "specified but not realized" with the actual
reason.

## 3b. Practical alternative to the blocked signal: M8 (KMP/director/auditor resignations)

Rather than leave the "internal signal" idea at a dead end, pivoted to a
public, directly scrapable, and arguably better-grounded proxy for the
same hypothesis: SEBI LODR Regulation 30 mandates disclosure of director,
CFO, company secretary, and auditor resignations, filed via the same BSE
announcements API this pipeline already scrapes for transcripts -- no
new site, no robots.txt conflict. Added `src/scraping/kmp_resignation_scraper.py`
and `src/features/kmp_resignation_features.py`, and wired a new ablation,
**M8** (M4 features + resignation-count/auditor-flag features), into
`train.py`/`evaluate.py`/`run_all.py` the same way M4 is trained (full
dataset, feature imputed where unchecked).

This is a real, literature-grounded hypothesis -- director/auditor
resignation waves preceded the collapses of DHFL, IL&FS, and Yes Bank --
and the scrape immediately surfaced a direct hit: **ZEEL shows three
director resignations clustered in 2019Q4**, the exact quarter this
paper's own case study already identifies as ZEEL's crash onset.

**Caveat, stated plainly**: the scrape is slow (BSE's API, ~2 min/company)
and was still running in the background when this draft was finalized.
Trained and reported M8 on partial coverage (26/247 companies checked at
training time) at the user's explicit choice, rather than wait hours for
full coverage. Result: M8 (AUC-ROC 0.653) is statistically indistinguishable
from M4 (0.653) -- no measurable aggregate effect yet, which is expected
given ~90% of rows have no real signal to learn from (imputed). The ZEEL
match is a real, mechanistically sound case-level finding; the aggregate
ablation is inconclusive on this partial data. Re-run `src/scraping/kmp_resignation_scraper.py`
then `src/features/kmp_resignation_features.py` → `assemble_dataset.py` →
`train.py`/`evaluate.py` once the scrape finishes for a fuller-coverage result.

## 4. Literature check and citation corrections

Searched the literature (via live web search, not from memory) to check
the paper's existing bibliography and to find support for the new
sections. **Found three existing citations that could not be verified as
published papers and corrected them**:

| Old (suspect) | Replacement (verified) |
|---|---|
| `kim2024` -- "Kim, Jang, Kim, Pacific-Basin Finance Journal 2024" | `aozhao2025` -- Ao & Zhao, "Familiar Signal, New Context," SSRN 5495579, 2025 |
| `mishra2024pledging` -- "Mishra, Journal of Financial Stability vol. 70, 2024" | `chauhan2021pledging` -- Chauhan, Mishra & Spahr, "Stock pledging and firm risk: Evidence from India," *Financial Management* 50(1), 261-280, 2021 |
| `xgboostfin2021` -- "Wang, Wang, Zhang, Finance Research Letters 2021" | `yang2021xgboostshap` -- Yang, Li, Cai & Zhang, "The extraction of early warning features...," *Int. J. Financial Engineering* 8, 2141004, 2021 |

These looked like plausible placeholder citations from an earlier draft
that were never checked against a real database. Flagging this
explicitly: a published paper should not carry citations that can't be
traced to a real source.

Added four new, verified citations supporting the new sections:
Shwartz-Ziv & Armon (2022, tabular vs. deep learning), Pellegrino et al.
(2024, multi-head LSTM bankruptcy prediction), Green, Huang, Wen & Zhou
(2019, Glassdoor ratings predict stock returns), and Campbell & Shang
(2022, employee-review text predicts corporate misconduct).

## 5. A bug this process surfaced: placeholder substitution never worked

While filling in the new M6/M7 numbers, found that `fill_paper_placeholders()`
in `run_all.py` searched for `\INPUT{M1_AUC_ROC}` (unescaped underscore)
but `main.tex` has always contained `\INPUT{M1\_AUC\_ROC}` (LaTeX-escaped
underscore, required by every version in git history). The `str.replace()`
call silently matched nothing, every time, in every prior run -- the
"Filled N placeholders" log message counts the replacement dict, not
actual matches, so it reported success regardless. **This means no run of
this pipeline, ever, actually filled in real numbers**; the apparent
results in `main.tex` (e.g. "M4 outperforms M5 by ... (0.663 vs. 0.655)")
were hand-typed illustrative numbers that were never checked against
`results_table.csv`.

Fixed the substitution to escape underscores in the search key
(`run_all.py`). Once real numbers actually flowed through, they revealed
**the opposite of the paper's "Core Finding" claim**: on the real test
split, M5 (no tone) matches or slightly exceeds M4 (with tone) on both
AUC-ROC and AUC-PR, with heavily overlapping bootstrap CIs. The "tone
features add significant value" framing was not supported by the actual
evaluation output. Rewrote the abstract, the Results subsection (renamed
"Core Finding: Tone Features Are Not Shown to Add Value on This Split"),
the relevant CI note, and the Conclusion to state this plainly, including
noting the correction itself rather than quietly swapping numbers into
the old framing.

## Files touched

- New: `src/modeling/train_timeseries.py`, `src/scraping/realtime_transcript_monitor.py`,
  `src/scraping/employee_reviews_scraper.py`, `src/features/employee_sentiment_features.py`,
  `src/scraping/kmp_resignation_scraper.py`, `src/features/kmp_resignation_features.py`,
  `CHANGES.md`
- Edited: `src/modeling/train.py`, `src/modeling/evaluate.py`, `src/features/assemble_dataset.py`,
  `run_all.py`, `requirements.txt`, `paper/main.tex`, `README.md` (from an earlier pass in this
  session, DeepSeek/openai correction), `data/processed/results_table.csv`,
  `data/processed/master_dataset.parquet`, `data/processed/employee_sentiment_features.parquet`,
  `data/processed/kmp_resignation_features.parquet`, `paper/figures/model_comparison.png`,
  `paper/figures/shap_*.png`

## What's still not verifiable here

No `pdflatex`/`latexmk` available on this machine, so `main.tex` has not
been compile-checked -- only brace/environment balance and citation
key cross-referencing (every `\cite{}` has a matching `\bibitem{}` and
vice versa) were verified programmatically. A local or Overleaf compile
is the remaining step before submission.
