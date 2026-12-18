"""X6: alternate-bearing baselines for Study 2 (date palm). Post hoc.

Question: is last year's yield strong because of alternate bearing (a heavy crop followed by a light one), and does any
model with climate beat a baseline that models it?
Baselines use only earlier years of the same region, fitted on the training rows of each test year (training years
FIRST_TRAIN .. t-1, as in date_palm_study/models.py):
  last2          yield two years earlier (pure two-year alternation)
  AR1 (FE)       y_t = a_region + b1*y_{t-1}              pooled slope, region intercepts
  AR2 (FE)       y_t = a_region + b1*y_{t-1} + b2*y_{t-2}
Diagnostic: within-region correlation of successive yield changes (negative = alternation) in the pre-test years.
Intervals: same two-way bootstrap as R1-04 (regions and years resampled independently, 97.5%).
  .venv/Scripts/python.exe revision_experiments/X6_alternate_bearing/alternate_bearing.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "date_palm_study"))
from models import HERE, TESTS, FIRST_TRAIN, rmse
B, SEED = 5000, 1

p = pd.read_csv(HERE / "results/predictions_offset+0.csv")
y_all = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
y_all = y_all[y_all.large_enough & y_all.harvest_year.between(1999, 2011)][["region", "harvest_year", "y"]].sort_values(["region", "harvest_year"])  # the paper's 11 regions
assert y_all.groupby("region").size().eq(13).all() and y_all.region.nunique() == 11, "expected 11 regions x 13 years"
y_all["y1"] = y_all.groupby("region").y.shift(1)
y_all["y2"] = y_all.groupby("region").y.shift(2)
regs = sorted(y_all.region.unique())


def fe(df, cols):
    D = pd.get_dummies(df.region).reindex(columns=regs, fill_value=0).astype(float).to_numpy()
    return np.hstack([D, df[cols].to_numpy(float)]) if cols else D


def fit_predict(train, test, cols):
    b, *_ = np.linalg.lstsq(fe(train, cols), train.y.to_numpy(), rcond=None)
    return fe(test, cols) @ b, b[len(regs):]


preds = {k: [] for k in ("Two years earlier (last2)", "AR(1), region intercepts", "AR(2), region intercepts")}
coefs = []
for t in TESTS:
    tr = y_all[y_all.harvest_year.between(FIRST_TRAIN, t - 1)].dropna(subset=["y1", "y2"])
    te = y_all[y_all.harvest_year == t]
    preds["Two years earlier (last2)"].append(pd.Series(te.y2.to_numpy(), index=te.index))
    pr, b = fit_predict(tr, te, ["y1"]); preds["AR(1), region intercepts"].append(pd.Series(pr, index=te.index)); coefs.append({"year": t, "model": "AR1", "b1": b[0]})
    pr, b = fit_predict(tr, te, ["y1", "y2"]); preds["AR(2), region intercepts"].append(pd.Series(pr, index=te.index)); coefs.append({"year": t, "model": "AR2", "b1": b[0], "b2": b[1]})
pd.DataFrame(coefs).to_csv(OUT / "ar_coefficients.csv", index=False, float_format="%.4f")

# align with the 55 prediction rows of the paper
key = p[["region", "harvest_year", "y", "last1"]].merge(y_all[["region", "harvest_year", "y", "y1"]], on=["region", "harvest_year"], suffixes=("", "_h"), validate="1:1")
assert np.allclose(key.y, key.y_h) and np.allclose(key.y1, key.last1), "rows or yields differ from the paper's prediction file"
cand = {}
for name, parts in preds.items():
    s = pd.concat(parts)
    m = y_all.loc[s.index, ["region", "harvest_year"]].assign(pred=s.to_numpy()).merge(p[["region", "harvest_year"]], on=["region", "harvest_year"], how="right")
    assert m.pred.notna().all()
    cand[name] = m.pred.to_numpy()
PERS = "Last year's yield (persistence)"
refs = {PERS: p.last1.to_numpy(), "Random Forest, all inputs": p.rf_full.to_numpy(), "Ridge, all inputs": p.ridge_full.to_numpy(),
        "Random Forest, year only": p.rf_year.to_numpy(), "Ridge, year only": p.ridge_year.to_numpy()}
y = p.y.to_numpy()
assert abs(rmse(y, refs[PERS]) - 0.632) < 0.001, rmse(y, refs[PERS])  # paper: 0.632 t/ha
reg_i = {r: i for i, r in enumerate(sorted(p.region.unique()))}; yr_i = {t: i for i, t in enumerate(sorted(p.harvest_year.unique()))}
ri, ti = p.region.map(reg_i).to_numpy(), p.harvest_year.map(yr_i).to_numpy()


def grid(v):
    g = np.full((len(reg_i), len(yr_i)), np.nan); g[ri, ti] = v; return g


def intervals(pred, ref):
    """RMSE(ref) - RMSE(pred): positive = pred better. 97.5% intervals: regions only, years only, two-way."""
    A, R = grid((y - pred) ** 2), grid((y - ref) ** 2)
    rng = np.random.default_rng(SEED); nr, nt = A.shape
    ir, it = rng.integers(0, nr, (B, nr)), rng.integers(0, nt, (B, nt))
    out = {"gain": float(np.sqrt(np.nanmean(R)) - np.sqrt(np.nanmean(A))), "years_better": int((A.mean(0) < R.mean(0)).sum())}
    d = {"regions": np.sqrt(R[ir].mean((1, 2))) - np.sqrt(A[ir].mean((1, 2))), "years": np.sqrt(R[:, it].mean((0, 2))) - np.sqrt(A[:, it].mean((0, 2))),
         "two_way": np.array([np.sqrt(R[np.ix_(ir[b], it[b])].mean()) - np.sqrt(A[np.ix_(ir[b], it[b])].mean()) for b in range(B)])}
    for k, v in d.items():
        lo, hi = np.percentile(v, [1.25, 98.75]); out[k + "_lo"], out[k + "_hi"] = float(lo), float(hi)
    return out


AR2 = "AR(2), region intercepts"
allm = {**cand, **{k: v for k, v in refs.items() if k != PERS}}
rows = []
for name, pr in allm.items():
    r = {"method": name, "rmse": rmse(y, pr), "mean_error": float((pr - y).mean())}
    for tag, rn in (("persistence", PERS), ("AR2", AR2)):
        if name == rn: continue
        v = intervals(pr, refs[PERS] if tag == "persistence" else cand[AR2]); r |= {f"vs_{tag}_{k}": x for k, x in v.items()}
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(OUT / "alternate_bearing_table.csv", index=False, float_format="%.6f")
print("persistence RMSE", round(rmse(y, refs[PERS]), 3))
print(t[["method", "rmse", "mean_error", "vs_persistence_gain", "vs_persistence_two_way_lo", "vs_persistence_two_way_hi", "vs_persistence_years_better"]].round(3).to_string(index=False))
print("\nAgainst AR(2) (positive gain = row beats AR(2)):")
print(t[["method", "vs_AR2_gain", "vs_AR2_two_way_lo", "vs_AR2_two_way_hi", "vs_AR2_years_better"]].dropna().round(3).to_string(index=False))

# diagnostic: do successive yield changes alternate? within-region correlation, years 2001-2006 (before the first test year)
d = y_all.copy(); d["dy"] = d.groupby("region").y.diff(); d["dy1"] = d.groupby("region").dy.shift(1)
pre = d[d.harvest_year.between(2001, 2006)].dropna(subset=["dy", "dy1"])
within = pre.assign(dy=pre.dy - pre.groupby("region").dy.transform("mean"), dy1=pre.dy1 - pre.groupby("region").dy1.transform("mean"))
rho = float(np.corrcoef(within.dy, within.dy1)[0, 1]); rho_raw = float(np.corrcoef(pre.dy, pre.dy1)[0, 1])
rng = np.random.default_rng(SEED); regions = np.array(regs); boots = []
for _ in range(B):
    s = pd.concat([within[within.region == r] for r in rng.choice(regions, len(regions))]); boots.append(np.corrcoef(s.dy, s.dy1)[0, 1])
# demeaning inside a region with only six pairs forces a negative correlation of about -1/(n-1) even without any alternation,
# so compare with a null made by shuffling each region's changes (2000-2006, seven changes) in time
seq = {r: d[(d.region == r) & d.harvest_year.between(2000, 2006)].dy.to_numpy() for r in regs}
def within_corr(s):
    a = np.concatenate([x[:-1] - x[:-1].mean() for x in s.values()]); b = np.concatenate([x[1:] - x[1:].mean() for x in s.values()])
    return float(np.corrcoef(a, b)[0, 1])
obs = within_corr(seq); null = np.array([within_corr({r: rng.permutation(x) for r, x in seq.items()}) for _ in range(B)])
diag = {"n_pairs": int(len(pre)), "corr_successive_changes_raw": rho_raw, "corr_within_region": rho, "region_bootstrap_95": [float(x) for x in np.nanpercentile(boots, [2.5, 97.5])],
        "within_corr_observed": obs, "permutation_null_mean": float(null.mean()), "permutation_null_95": [float(x) for x in np.percentile(null, [2.5, 97.5])],
        "permutation_p_one_sided_le": float((null <= obs).mean()),
        "note": "negative = a rise tends to be followed by a fall (alternation). The within-region value must be judged against the permutation null, not against zero"}
(OUT / "alternation_diagnostic.json").write_text(json.dumps(diag, indent=1)); print("\n", json.dumps(diag, indent=1))
print("\nself-check ok: persistence RMSE reproduces 0.632 t/ha on the 55 rows")
