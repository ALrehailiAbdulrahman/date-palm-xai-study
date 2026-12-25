"""R1-04 (two-way bootstrap), R1-08 (year-only control in the climate rule), R3-10 and R2-24 (panel regression comparators).

Reads the saved Study 2 predictions (date_palm_study/results/predictions_offset+0.csv). Fits only the regression comparators.
  .venv/Scripts/python.exe revision_experiments/R1-04/s2_intervals_controls_fe.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
from models import HERE, SOIL, TESTS, FIRST_TRAIN, add_history, load, rmse, compare
OUT = Path(__file__).resolve().parent
B, SEED = 5000, 1

p = pd.read_csv(HERE / "results/predictions_offset+0.csv")
reg, yrs = sorted(p.region.unique()), sorted(p.harvest_year.unique())


def grid(pred, ref):
    e = pd.DataFrame({"r": p.region, "t": p.harvest_year, "a": (p.y - pred) ** 2, "b": (p.y - ref) ** 2})
    return (e.pivot(index="r", columns="t", values=c).to_numpy() for c in "ab")


def intervals(pred, ref):
    """RMSE(ref) - RMSE(pred) with 97.5% intervals: regions only (as in the paper), years only, regions and years independently."""
    A, B_ = grid(pred, ref)
    rng = np.random.default_rng(SEED)
    nr, nt = A.shape
    ir, it = rng.integers(0, nr, (B, nr)), rng.integers(0, nt, (B, nt))
    r2 = lambda i, j: np.sqrt(B_[i][:, j].mean((1, 2))) - np.sqrt(A[i][:, j].mean((1, 2))) if False else None
    out = {"gain": float(np.sqrt(B_.mean()) - np.sqrt(A.mean())), "years_better": int((A.mean(0) < B_.mean(0)).sum())}
    allt = np.arange(nt)
    d_reg = np.sqrt(B_[ir].mean((1, 2))) - np.sqrt(A[ir].mean((1, 2)))
    d_yr = np.sqrt(B_[:, it].mean((0, 2))) - np.sqrt(A[:, it].mean((0, 2)))
    d_two = np.array([np.sqrt(B_[np.ix_(ir[b], it[b])].mean()) - np.sqrt(A[np.ix_(ir[b], it[b])].mean()) for b in range(B)])
    for name, d in (("regions", d_reg), ("years", d_yr), ("two_way", d_two)):
        lo, hi = np.percentile(d, [1.25, 98.75]); out[name + "_lo"], out[name + "_hi"] = float(lo), float(hi)
    return out


# reproduce the paper's region-only interval first
chk = compare(add_history(pd.DataFrame({"region": p.region, "harvest_year": p.harvest_year, "y": p.y})) if False else None, None, None) if False else None
names = {"rf": "Random Forest", "ridge": "Ridge", "xgb": "XGBoost", "svr": "SVR"}
refs = {"last1": "Last year's yield", "last5": "Mean of last five", "trend": "Linear trend", "all": "Long-run mean"}
rows = []
for k, nm in names.items():
    for ref, rn in {**refs, f"{k}_year_soil": "Year-and-soil control", f"{k}_year": "Year-only control"}.items():
        v = intervals(p[f"{k}_full"], p[ref])
        rows.append({"model": nm, "reference": rn, **v})
t = pd.DataFrame(rows)
t.to_csv(OUT / "intervals_two_way.csv", index=False, float_format="%.6g")  # the paper rounds once, from these digits
# the rule with each kind of interval; skill = better than all four baselines, interval above 0 and >=4 years
def rule(kind, controls):
    res = {}
    for k in names:
        q = t[t.model == names[k]]
        need = [q[q.reference == r] for r in [*refs.values(), *controls]]
        res[k] = bool(all((x[kind + "_lo"].iloc[0] > 0) and (x.years_better.iloc[0] >= 4) for x in need))
    return res
summary = {f"{kind}|{ctl}": rule(kind, c) for kind in ("regions", "years", "two_way") for ctl, c in (("baselines+year_soil", ["Year-and-soil control"]), ("baselines+year_soil+year", ["Year-and-soil control", "Year-only control"]))}
print(json.dumps(summary, indent=1))
print(t[t.reference.isin(["Last year's yield", "Year-and-soil control", "Year-only control"])].round(3).to_string(index=False))
# the one interval in the paper that excluded zero: RF vs year-and-soil
print(t[(t.model == "Random Forest") & (t.reference == "Year-and-soil control")].round(4).to_string(index=False))
(OUT / "rule_summary.json").write_text(json.dumps(summary, indent=1))

# ---------- panel regression comparators (rolling origin on the same 55 rows) ----------
d, weather = load()
yy = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
d = add_history(d.merge(yy[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1"))
two = ["dv_tmax", "fl_rain"]  # the two drivers planted in the generated yields, fixed before any result
regs = sorted(d.region.unique())


def design(df, kind, cols, t0=2000):
    X = [pd.get_dummies(df.region).reindex(columns=regs, fill_value=0).astype(float).to_numpy()]
    tt = (df.harvest_year - t0).to_numpy(float)[:, None]
    if kind == "common":
        X.append(tt)
    elif kind == "region":
        X.append(pd.get_dummies(df.region).reindex(columns=regs, fill_value=0).astype(float).to_numpy() * tt)
    if cols:
        X.append(df[cols].to_numpy(float))
    return np.hstack(X)


def ridge_ols(X, y, pen_from, lam):
    """Least squares with a small ridge penalty on the climate columns only (index pen_from onward)."""
    P = np.zeros(X.shape[1]); P[pen_from:] = lam
    return np.linalg.solve(X.T @ X + np.diag(P) + 1e-8 * np.eye(X.shape[1]), X.T @ y)


def fe_models(df):
    out = {}
    for label, kind, cols, lam in (("FE + common trend", "common", [], 0), ("FE + region trends", "region", [], 0),
                                   ("FE + common trend + 2 climate", "common", two, 0), ("FE + region trends + 2 climate", "region", two, 0),
                                   ("FE + common trend + 11 climate (ridge)", "common", weather, 10.0)):
        pred = pd.Series(np.nan, index=df.index)
        for t_ in TESTS:
            tr, te = df[df.harvest_year.between(FIRST_TRAIN, t_ - 1)], df[df.harvest_year == t_]
            Xt, Xe = design(tr, kind, cols), design(te, kind, cols)
            pen = Xt.shape[1] - len(cols)
            b = ridge_ols(Xt, tr.y.to_numpy(), pen, lam)
            pred[te.index] = Xe @ b
        out[label] = pred.dropna()
    # first differences: last year's yield plus a change explained by the change in climate (region fixed effects = intercept per region)
    for label, cols, lam in (("First differences (random walk with drift)", [], 0), ("First differences + 2 climate changes", two, 0), ("First differences + 11 climate changes (ridge)", weather, 10.0)):
        pred = pd.Series(np.nan, index=df.index)
        z = df.copy(); z["dy"] = z.groupby("region").y.diff()
        for c in weather: z["d_" + c] = z.groupby("region")[c].diff()
        dc = ["d_" + c for c in cols]
        for t_ in TESTS:
            tr = z[z.harvest_year.between(FIRST_TRAIN, t_ - 1)].dropna(subset=["dy"]); te = z[z.harvest_year == t_]
            # one common intercept: region effects in levels drop out in first differences (a region-specific drift would be a region trend)
            Xt = np.hstack([np.ones((len(tr), 1))] + ([tr[dc].to_numpy(float)] if dc else []))
            Xe = np.hstack([np.ones((len(te), 1))] + ([te[dc].to_numpy(float)] if dc else []))
            b = ridge_ols(Xt, tr.dy.to_numpy(), 1, lam)
            pred[te.index] = te.y.to_numpy() - (te.y - te.last1).to_numpy() + Xe @ b  # last1 + predicted change
        out[label] = pred.dropna()
    return out


fe = fe_models(d)
test = d[d.harvest_year.isin(TESTS)]
rows = []
for label, pr in fe.items():
    pr = pr.loc[test.index]
    q = pd.DataFrame({"region": test.region, "harvest_year": test.harvest_year, "y": test.y})
    rows.append({"method": label, "rmse": rmse(test.y, pr), "mean_error": float((pr - test.y).mean()),
                 **{f"vs_{b}": intervals_ for b, intervals_ in {}.items()}})
    fe[label] = pr
fe_df = pd.DataFrame(rows)
# skill rule against last year's yield with the three interval types (reuse the grid on a temporary frame)
p_backup = p
res = []
for label, pr in fe.items():
    p = p_backup.copy(); p["m"] = pr.reindex(p.index) if pr.index.equals(p.index) else pd.Series(pr.to_numpy(), index=p.index)
    v = intervals(p["m"], p["last1"])
    res.append({"method": label, "rmse": rmse(test.y.to_numpy(), pr.to_numpy()), **{"vs_last1_" + k: x for k, x in v.items()}})
fe_t = pd.DataFrame(res)
fe_t.to_csv(OUT / "panel_regression_comparators.csv", index=False, float_format="%.6g")
print(fe_t[["method", "rmse", "vs_last1_gain", "vs_last1_two_way_lo", "vs_last1_two_way_hi", "vs_last1_years_better"]].round(3).to_string(index=False))
pd.DataFrame({k: v.values for k, v in fe.items()}).assign(region=test.region.values, harvest_year=test.harvest_year.values, y=test.y.values).to_csv(OUT / "panel_regression_predictions.csv", index=False, float_format="%.6g")
