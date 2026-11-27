"""Report-side verification: re-scores saved models on the test split (read-only;
does not write to data/). Outputs report/scripts/out/verify_*.csv"""
import pickle, sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
df = pd.read_parquet(ROOT / "data/processed/master_dataset.parquet")
test = df[df.split == "test"].copy()
TONE = ["evasiveness_score","confidence_score","debt_mention_count","reassurance_score","analyst_tension_score","guidance_vagueness_score","liquidity_stress_mentions","tone_shift_flag","overall_distress_score"]
scores = {}
for m in ["M1_pledge_only","M2_pledge_price_fin","M3_tone_only","M4_full","M5_baseline_no_tone","M8_full_plus_kmp"]:
    d = pickle.load(open(ROOT / f"data/processed/models/{m}.pkl","rb"))
    t = test[test.tone_available == 1] if m == "M3_tone_only" else test
    X = t[d["features"]].fillna(d["fill_values"]).fillna(0)
    s = d["model"].predict_proba(X)[:,1]
    scores[m] = pd.Series(s, index=t.index)
m6 = pd.read_parquet(ROOT / "data/processed/m6_test_scores.parquet")
m6 = test[["nse_symbol","quarter"]].reset_index().merge(m6, on=["nse_symbol","quarter"]).set_index("index")
scores["M6_gru_timeseries"] = m6["m6_score"]
rows = []
for m, s in scores.items():
    y = test.loc[s.index, "crash_label"].values
    tn, fp, fn, tp = confusion_matrix(y, (s.values >= 0.5).astype(int)).ravel()
    rows.append(dict(model=m, n=len(y), pos=int(y.sum()), auc_roc=round(roc_auc_score(y, s),4),
                     auc_pr=round(average_precision_score(y, s),4), tn=tn, fp=fp, fn=fn, tp=tp))
pd.DataFrame(rows).to_csv(OUT/"verify_metrics.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
# paired bootstrap on full test split
rng = np.random.RandomState(42); y = test.crash_label.values; idx_all = test.index
S = {m: scores[m].reindex(idx_all).values for m in scores if m != "M3_tone_only"}
pairs = [("M2_pledge_price_fin","M1_pledge_only"),("M4_full","M5_baseline_no_tone"),("M8_full_plus_kmp","M4_full"),("M6_gru_timeseries","M4_full")]
res = {p: ([],[]) for p in pairs}
for _ in range(2000):
    i = rng.randint(0, len(y), len(y))
    if y[i].sum() in (0, len(i)): continue
    for a,b in pairs:
        res[(a,b)][0].append(roc_auc_score(y[i],S[a][i]) - roc_auc_score(y[i],S[b][i]))
        res[(a,b)][1].append(average_precision_score(y[i],S[a][i]) - average_precision_score(y[i],S[b][i]))
out=[]
for (a,b),(r,p) in res.items():
    out.append(dict(comparison=f"{a} - {b}", d_auc_roc=round(roc_auc_score(y,S[a])-roc_auc_score(y,S[b]),4),
        roc_lo=round(np.percentile(r,2.5),4), roc_hi=round(np.percentile(r,97.5),4),
        d_auc_pr=round(average_precision_score(y,S[a])-average_precision_score(y,S[b]),4),
        pr_lo=round(np.percentile(p,2.5),4), pr_hi=round(np.percentile(p,97.5),4)))
pd.DataFrame(out).to_csv(OUT/"verify_paired.csv", index=False); print(pd.DataFrame(out).to_string(index=False))
# M4 vs M5 on tone-available test rows
tt = test[test.tone_available==1]
print("tone-subset M4", round(roc_auc_score(tt.crash_label, scores["M4_full"][tt.index]),4), "M5", round(roc_auc_score(tt.crash_label, scores["M5_baseline_no_tone"][tt.index]),4), "n",len(tt), "pos", int(tt.crash_label.sum()))
print("pledged>0 among labelled (non-censored) rows %", round((df[df.split!='censored'].pledge_pct_promoter.fillna(0)>0).mean()*100,1),
      "| any pledge_pct_total>0 %", round(((df[df.split!='censored'][['pledge_pct_promoter','pledge_pct_total']].fillna(0)>0).any(axis=1)).mean()*100,1))
print("M3 train rows/pos", int(((df.split=='train')&(df.tone_available==1)).sum()), int(df[(df.split=='train')&(df.tone_available==1)].crash_label.sum()))
