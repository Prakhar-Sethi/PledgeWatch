=== CURRENT STATUS ===
Last completed step: Phase 3A2: Train Time-Series Model (M6)
Next step to run: (see log)
Overall progress: 70/18 steps done
Blocking issues: None
=====================

[DONE] 2026-04-18 00:00 | Phase 0: Project Scaffold | All source files, configs, LaTeX paper, run_all.py written
[DONE] 2026-04-18 16:24 | Phase 1A: BSE Pledging Scraper | Scraped 247/262 companies via NSE XBRL; 15 failed; first failures: ['ILFSENGG', 'ADANITRANS', 'IBULHSGFIN', 'JUBILANT', 'MOTHERSUMI', 'TATAMOTORS', 'CENTURYTEX', 'GARWARE', 'GLOBALHEALT', 'IBREALEST']
[DONE] 2026-04-18 16:29 | Phase 1B: NSE Price Fetcher | Downloaded prices for 243/262 companies; 19 failed
[DONE] 2026-04-18 16:41 | Phase 1D: Crash Event Labels | Labeled 10480 company-quarters; crash=1: 1707, crash=0: 8773; threshold=30%; 0 news-verified
[DONE] 2026-04-18 16:41 | Phase 2A: Pledge Features | Computed pledge features for 247 companies, 9885 rows
[DONE] 2026-04-18 16:45 | Phase 2B: Financial Features | Financial features for 247 companies, 9885 rows
[FAILED] 2026-04-18 16:45 | Phase 2C: Claude Tone Features | ANTHROPIC_API_KEY missing
[FAILED] 2026-04-18 17:01 | Phase 2C: Claude Tone Features | ANTHROPIC_API_KEY missing
[DONE] 2026-04-18 17:01 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 0 with tone features
[DONE] 2026-04-18 17:01 | Phase 3A: Train Models | Trained 2/5 models: ['M1_pledge_only', 'M2_pledge_price_fin']
[DONE] 2026-04-18 17:01 | Phase 3B: Evaluate Models | Evaluated 2 models; best AUC-ROC=0.6664
[DONE] 2026-04-18 17:01 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-04-18 17:01 | Phase 4A: LaTeX Paper | Placeholders filled from actual results
[DONE] 2026-04-18 17:01 | Phase 5: Full Pipeline Orchestration | 12/12 phases done
[DONE] 2026-04-18 17:46 | Phase 1C: Transcript Collector | Collected 1135 transcripts for 262 companies (433.2% coverage); 1330 links found
[DONE] 2026-08-31 21:29 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-08-31 21:29 | Phase 3A: Train Models | Trained 5/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone']
[DONE] 2026-08-31 21:30 | Phase 3B: Evaluate Models | Evaluated 5 models; best AUC-ROC=0.6664
[DONE] 2026-08-31 21:30 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-11-13 17:27 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6496, AUC-PR=0.1195. Best XGBoost variant AUC-ROC=0.6664 -> M6 UNDERPERFORMS XGBoost.
[FAILED] 2026-11-13 17:36 | Phase 1E: Employee Review Sentiment | No AI-agent-permitted source available this run
[FAILED] 2026-11-13 17:36 | Phase 2E: Employee Sentiment Features | Employee sentiment features: 0/262 companies with data
[DONE] 2026-11-13 17:36 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-11-13 17:36 | Phase 3A: Train Models | Trained 5/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone']
[DONE] 2026-11-13 17:37 | Phase 3B: Evaluate Models | Evaluated 5 models; best AUC-ROC=0.6664
[DONE] 2026-11-13 17:37 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6496, AUC-PR=0.1195. Best XGBoost variant AUC-ROC=0.6664 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-13 17:37 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[FAILED] 2026-11-13 17:48 | Phase 1E: Employee Review Sentiment | No AI-agent-permitted source available this run
[FAILED] 2026-11-13 17:48 | Phase 2C: LLM Tone Features | API key missing
[FAILED] 2026-11-13 17:48 | Phase 2E: Employee Sentiment Features | Employee sentiment features: 0/262 companies with data
[DONE] 2026-11-13 17:48 | Phase 4A: LaTeX Paper | Placeholders filled from actual results
[DONE] 2026-11-13 17:48 | Phase 5: Full Pipeline Orchestration | 15/15 phases done
[DONE] 2026-11-13 18:14 | Phase 2F: KMP Resignation Features | KMP resignation features: 1077/9885 company-quarters checked (247 companies), 73 quarters with >=1 resignation
[DONE] 2026-11-13 18:15 | Phase 2F: KMP Resignation Features | KMP resignation features: 1113/9885 company-quarters checked (26/247 companies), 73 quarters with >=1 resignation
[DONE] 2026-11-13 18:15 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-11-13 18:15 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-13 18:15 | Phase 3B: Evaluate Models | Evaluated 6 models; best AUC-ROC=0.6664
[DONE] 2026-11-13 18:15 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6496, AUC-PR=0.1195. Best XGBoost variant AUC-ROC=0.6664 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-13 18:16 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[FAILED] 2026-11-13 18:17 | Phase 1E: Employee Review Sentiment | No AI-agent-permitted source available this run
[DONE] 2026-11-13 19:16 | Phase 1C: Transcript Collector | Collected 1080 transcripts for 262 companies (412.2% coverage); 1271 links found
[FAILED] 2026-11-13 19:16 | Phase 2C: LLM Tone Features | API key missing
[DONE] 2026-11-13 19:16 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-11-13 19:16 | Realtime Monitor: Check Transcripts | 3 new transcripts scored and dataset refreshed
[DONE] 2026-11-13 21:44 | Phase 1F: KMP Resignation Scraper | Checked 238/262 companies; 190 with >=1 resignation event; 712 total events found
[DONE] 2026-11-15 12:54 | Phase 2A: Pledge Features | Computed pledge features for 247 companies, 9885 rows
[DONE] 2026-11-15 12:54 | Phase 2F: KMP Resignation Features | KMP resignation features: 9584/9885 company-quarters checked (238/247 companies), 566 quarters with >=1 resignation
[DONE] 2026-11-15 12:54 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-11-15 12:54 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-15 12:54 | Phase 3B: Evaluate Models | Evaluated 6 models; best AUC-ROC=0.7381
[DONE] 2026-11-15 13:09 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6137, AUC-PR=0.1782. Best XGBoost variant AUC-ROC=0.7381 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-15 13:09 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-11-15 13:11 | Phase 2A: Pledge Features | Computed pledge features for 247 companies, 9885 rows
[DONE] 2026-11-15 13:11 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 942 with tone features
[DONE] 2026-11-15 13:11 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-15 13:11 | Phase 3B: Evaluate Models | Evaluated 6 models; best AUC-ROC=0.7279
[DONE] 2026-11-15 13:11 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6032, AUC-PR=0.1927. Best XGBoost variant AUC-ROC=0.7279 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-15 13:11 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-11-15 13:14 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1648 positives, 943 with tone features
[DONE] 2026-11-15 13:14 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-15 13:14 | Phase 3B: Evaluate Models | Evaluated 6 models; best AUC-ROC=0.7215
[DONE] 2026-11-15 13:14 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.5858, AUC-PR=0.1937. Best XGBoost variant AUC-ROC=0.7215 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-15 13:14 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-11-27 23:38 | Phase 2A: Pledge Features | Computed pledge features for 247 companies, 9885 rows
[DONE] 2026-11-27 23:38 | Phase 2F: KMP Resignation Features | KMP resignation features: 9584/9885 company-quarters checked (238/247 companies), 569 quarters with >=1 resignation
[DONE] 2026-11-27 23:40 | Phase 1D: Crash Event Labels | Labeled 10480 company-quarters; crash=1: 1704, crash=0: 8776; threshold=30%; 0 news-verified
[DONE] 2026-11-27 23:43 | Phase 2B: Financial Features | Financial features for 247 companies, 9885 rows
[DONE] 2026-11-27 23:43 | Phase 2D: Assemble Dataset | Master dataset: 9885 rows, 1649 positives, 949 with tone features
[DONE] 2026-11-27 23:43 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-27 23:43 | Phase 3A3: Baseline Models | Trained 4 baselines on 16 features
[DONE] 2026-11-27 23:43 | Phase 3B: Evaluate Models | Evaluated 8 models; best AUC-ROC=0.7782
[DONE] 2026-11-28 00:49 | Phase 3A: Train Models | Trained 6/5 models: ['M1_pledge_only', 'M2_pledge_price_fin', 'M3_tone_only', 'M4_full', 'M5_baseline_no_tone', 'M8_full_plus_kmp']
[DONE] 2026-11-28 00:49 | Phase 3A3: Baseline Models | Trained 4 baselines on 16 features
[DONE] 2026-11-28 00:50 | Phase 3B: Evaluate Models | Evaluated 10 models; best AUC-ROC=0.8429
[DONE] 2026-11-28 00:50 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6134, AUC-PR=0.1890. Best XGBoost variant AUC-ROC=0.8429 -> M6 UNDERPERFORMS XGBoost.
[DONE] 2026-11-28 00:50 | Phase 3C: SHAP Analysis | SHAP analysis complete; 6 figures saved to paper/figures/
[DONE] 2026-11-28 00:51 | Phase 3D: Robustness Analyses | Robustness outputs written: paired_bootstrap, seeds, walk_forward, covid_excluded, subgroups, onsets
[DONE] 2026-11-28 00:53 | Phase 3D: Robustness Analyses | Robustness outputs written: paired_bootstrap, seeds, walk_forward, covid_excluded, subgroups, onsets, pledge_coverage, pledge_observed_training
[DONE] 2026-11-28 00:54 | Phase 3A2: Train Time-Series Model (M6) | M6 (GRU+attention) AUC-ROC=0.6134, AUC-PR=0.1890. Best XGBoost variant AUC-ROC=0.7201 -> M6 UNDERPERFORMS XGBoost.
