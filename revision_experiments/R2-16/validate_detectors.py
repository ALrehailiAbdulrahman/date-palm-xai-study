"""R2-16: validation of the threshold and interaction detectors of Study 2 on generated yields with known structure.

Five kinds of generated yields (12 sets each, seeds fixed below), all built on the real predictors of Study 2 (same rows, same years):
  none         region levels, drift and noise only (no effect of any predictor)
  linear       two straight-line effects (the 'synthetic' yields of the paper, 60% of the yearly variation)
  threshold1   no effect of Tmax in July-August below +0.5 SD, a steep loss above it (the planted threshold of the paper)
  threshold2   threshold1 plus a loss of rain at flowering below -0.5 SD
  interaction  a pure product effect of Tmax in July-August and mean temperature in September-October, no main effects
For each set the Random Forest is tuned and fitted as in the main analysis (rolling origin, free choice of anchor), SHAP values and
SHAP interaction values are computed for the 55 test rows, and
  - for each of the 11 climate factors the supremum-F test of a two-segment line against a straight line (permutation p, 1,000 permutations),
    Holm-adjusted over the 11 factors within the set; the best break of the planted factor is recorded,
  - the strongest SHAP interaction pair and its share of the total SHAP effect.
Output: validate_detectors.csv (one row per set and factor) and validate_interactions.csv (one row per set).

  .venv/Scripts/python.exe revision_experiments/R2-16/validate_detectors.py [--jobs 3] [--sets 12]
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
from models import SOIL, add_history, load, rolling, synthetic
from thresholds import forest_values, pair_strength, test_rows

OUT = Path(__file__).resolve().parent
B = 1000


def fits(x, y):
    grid = np.linspace(*np.percentile(x, [10, 90]), 81); one = np.ones_like(x)
    A0 = np.column_stack([one, x]); b0 = np.linalg.lstsq(A0, y, rcond=None)[0]; r0 = y - A0 @ b0; sse0 = float(r0 @ r0)
    sse = []
    for b in grid:
        A = np.column_stack([one, x, np.maximum(x - b, 0)]); r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; sse.append(float(r @ r))
    sse = np.array(sse); F = (sse0 - sse) / (sse / (len(x) - 3))
    return grid, F, A0 @ b0, r0


def sup_f(x, y, rng):
    grid, F, fit0, r0 = fits(x, y)
    null = np.array([fits(x, fit0 + rng.permutation(r0))[1].max() for _ in range(B)])
    return grid[int(F.argmax())], float((1 + (null >= F.max()).sum()) / (B + 1))


def make_yields(kind, d, weather, rng):
    base = synthetic(d, weather, 0.0, rng)
    g = base.groupby("region").y
    dev = 0.2 * (base.y - g.transform("mean"))
    level = g.transform("mean")
    if kind == "none":
        return base
    if kind == "linear":
        return synthetic(d, weather, 0.6, rng)
    out = base.copy()
    if kind == "threshold1":
        out["y"] = level + dev - 1.5 * np.maximum(base.dv_tmax - 0.5, 0)
    elif kind == "threshold2":
        out["y"] = level + dev - 1.5 * np.maximum(base.dv_tmax - 0.5, 0) - 1.0 * np.maximum(-0.5 - base.fl_rain, 0)
    elif kind == "interaction":
        out["y"] = level + dev - 0.8 * base.dv_tmax * base.rp_tmean
    return out


def one(kind, i, d, weather):
    seed = {"none": 1, "linear": 2, "threshold1": 3, "threshold2": 4, "interaction": 5}[kind]
    rng = np.random.default_rng([2026, seed, i])
    cols = ["harvest_year", *SOIL, *weather]
    p = add_history(make_yields(kind, d, weather, rng))
    s = rolling(p, cols, "rf")[1]
    sv, iv = forest_values(p, cols, s, None)
    X = test_rows(p, cols)
    rows, ps = [], []
    for c in weather:
        j = cols.index(c)
        b, pv = sup_f(X[:, j], sv[:, j], rng)
        rows.append({"kind": kind, "set": i, "factor": c, "break": b, "p": pv}); ps.append(pv)
    order = np.argsort(ps); m = len(ps); run = 0; adj = np.empty(m)
    for rank, k in enumerate(order):
        run = max(run, (m - rank) * ps[k]); adj[k] = min(1, run)
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    ps_ = pair_strength(iv); pairs = list(itertools.combinations(cols, 2)); k = int(np.argmax(ps_))
    inter = {"kind": kind, "set": i, "top_pair": " x ".join(pairs[k]), "top_share_of_total": float(ps_[k] / np.abs(sv).mean(0).sum()),
             "pair_dv_tmax_rp_tmean_share": float(ps_[pairs.index(("dv_tmax", "rp_tmean"))] / np.abs(sv).mean(0).sum())}
    return rows, inter


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--jobs", type=int, default=3); a.add_argument("--sets", type=int, default=12); a = a.parse_args()
    d, weather = load()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(k, i, d, weather) for k in ("none", "linear", "threshold1", "threshold2", "interaction") for i in range(a.sets))
    pd.DataFrame([r for rows, _ in res for r in rows]).to_csv(OUT / "validate_detectors.csv", index=False, float_format="%.4g")
    pd.DataFrame([x for _, x in res]).to_csv(OUT / "validate_interactions.csv", index=False, float_format="%.4g")
    print("done")
