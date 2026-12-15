"""Thresholds, interactions and growth stages. Rules: ANALYSIS_PLAN.md section 7. Choices: DEVIATIONS.md. Run explain.py first.

python date_palm_study/thresholds.py --synthetic [--refits N]    made-up yields, reads and writes results_synthetic/
python date_palm_study/thresholds.py --real                      real yields, reads and writes results/
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed

from explain import group, importance, ranked_forest, shap_values
from models import FIRST_TRAIN, HERE, SOIL, TESTS, add_history, load, make, rolling, synthetic


def break_point(x, y):
    """Best break of a continuous two-segment line, searched between the 10th and 90th percentile of x.
    Also returns the share of the straight line's squared error that the break removes."""
    grid = np.linspace(*np.percentile(x, [10, 90]), 81)
    sse = lambda *c: float(((y - np.column_stack(c) @ np.linalg.lstsq(np.column_stack(c), y, rcond=None)[0]) ** 2).sum())
    one = np.ones_like(x)
    e = [sse(one, x, np.maximum(x - b, 0)) for b in grid]
    line = sse(one, x)
    k = int(np.argmin(e))
    return grid[k], (1 - e[k] / line if line > 1e-12 else 0.0), k in (0, len(grid) - 1)


def forest_values(d, cols, settings, regions):
    """SHAP and SHAP interaction values of the Random Forest for the 55 test rows, fitted as in explain.py."""
    sv, iv = [], []
    for t in TESTS:
        tr, te = d[d.harvest_year.between(FIRST_TRAIN, t - 1)], d[d.harvest_year == t]
        s = settings[t]
        f = tr if regions is None else pd.concat([tr[tr.region == r] for r in regions])
        m = make("rf", s["params"]).fit(f[cols].to_numpy(), f.y - f[s["anchor"]])
        X, T = tr[cols].to_numpy(float), te[cols].to_numpy(float)
        tree, zT = ranked_forest(m, T)
        e = shap.TreeExplainer(tree, feature_perturbation="tree_path_dependent")
        v = np.asarray(e.shap_interaction_values(zT))
        assert np.abs(v.sum((1, 2)) + float(np.ravel(e.expected_value)[0]) - m.predict(T)).max() < 1e-5
        iv.append(s["shrink"] * v)
        # after the interactions: SHAP overwrites the forest's own leaf counts when it is given a background
        sv.append(s["shrink"] * shap_values(m, "rf", X, T))
    return np.vstack(sv), np.vstack(iv)


def pair_strength(v):
    """Mean absolute interaction of every pair. SHAP splits it over both halves of the matrix."""
    a = np.abs(v).mean(0)
    return np.array([a[i, j] + a[j, i] for i, j in itertools.combinations(range(a.shape[0]), 2)])


def region_draws(d, n):
    """The same resampled regions as analyse() in explain.py."""
    names = d.region.unique()
    return [np.random.default_rng([11, i]).choice(names, len(names)) for i in range(n)]


def threshold_table(x, point, refits, cols, stable):
    """x: test rows x factors. point: SHAP values of the full fit. refits: refits x rows x factors."""
    rows = []
    for j, c in enumerate(cols):
        if c == "harvest_year":
            continue
        b, gain, _ = break_point(x[:, j], point[:, j])
        r = [break_point(x[:, j], v[:, j]) for v in refits]
        lo, hi = np.percentile([q[0] for q in r], [5, 95])
        span = np.ptp(x[:, j])
        rows.append({"factor": c, "break_point": b, "p05": lo, "p95": hi, "range_share": (hi - lo) / span, "error_removed": gain,
                     "median_error_removed_refits": np.median([q[1] for q in r]), "refits_at_edge": np.mean([q[2] for q in r]),
                     "stable": bool(stable[c]), "established": bool(stable[c] and hi - lo < span / 3)})
    return pd.DataFrame(rows)


def interaction_table(point, refits, cols):
    names = list(itertools.combinations(cols, 2))
    p, r = pair_strength(point), np.array([pair_strength(v) for v in refits])
    top = np.argsort(-r, axis=1, kind="stable")[:, :3]
    order = np.argsort(-p, kind="stable")[:3]
    total = np.abs(point).mean(0).sum()
    return pd.DataFrame([{"pair": " x ".join(names[k]), "strength_t_ha": p[k], "share_of_total": p[k] / total, "p05": np.percentile(r[:, k], 5),
                          "p95": np.percentile(r[:, k], 95), "top3_frequency": (top == k).any(1).mean()} for k in order])


def stage_table(refits, cols, model, method):
    imp = pd.DataFrame([importance(v) for v in refits], columns=cols)
    rows = []
    for g in dict.fromkeys(map(group, cols)):
        s = imp[[c for c in cols if group(c) == g]]
        for q, v in (("sum", s.sum(axis=1)), ("per_variable", s.mean(axis=1))):
            rows.append({"model": model, "method": method, "group": g, "measure": q, "median": v.median(), "p05": v.quantile(0.05), "p95": v.quantile(0.95)})
    return pd.DataFrame(rows)


def test_rows(d, cols):
    return np.vstack([d[d.harvest_year == t][cols].to_numpy(float) for t in TESTS])


def analyse(d, weather, out, n_refits):
    cols = ["harvest_year", *SOIL, *weather]
    d = add_history(d)
    saved = np.load(out / "explain_refits.npz")
    assert list(saved["factors"]) == cols
    n = n_refits or len(saved["rf_shap"])
    settings = {int(t): s for t, s in json.loads((out / "explain_summary.json").read_text())["settings"]["data_rf"].items()}
    f = pd.read_csv(out / "explain_factors.csv")
    stable = f[(f.model == "rf") & (f.method == "shap")].set_index("factor").stable.map(lambda v: str(v) == "True")
    res = Parallel(n_jobs=2)(delayed(forest_values)(d, cols, settings, r) for r in [None, *region_draws(d, n)])
    refits = np.array([r[0] for r in res[1:]])
    assert np.allclose(refits, saved["rf_shap"][:n], atol=1e-9), "these are not the refits of explain.py"
    tables = {"thresholds": threshold_table(test_rows(d, cols), res[0][0], refits, cols, stable),
              "interactions": interaction_table(res[0][1], [r[1] for r in res[1:]], cols),
              "stages": pd.concat([stage_table(saved[f"{k}_{m}"], cols, k, m) for k in ("rf", "ridge") for m in ("shap", "lime")])}
    for name, t in tables.items():
        if n_refits is None:  # a short test writes nothing
            t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    return tables


def planted(d, weather, rng):
    """Made-up yields with a threshold: no effect of dv_tmax below +0.5, a steep loss above it."""
    d = synthetic(d, weather, 0.0, rng)
    d["y"] = d.groupby("region").y.transform("mean") + 0.2 * (d.y - d.groupby("region").y.transform("mean")) - 1.5 * np.maximum(d.dv_tmax - 0.5, 0)
    return d


def self_check():
    x = np.linspace(-2, 2, 55)
    b, gain, edge = break_point(x, -np.maximum(x - 0.5, 0))
    assert abs(b - 0.5) < 0.05 and gain > 0.95 and not edge
    assert break_point(x, 2 * x)[1] == 0
    v = np.zeros((4, 3, 3))
    v[:, 0, 2] = v[:, 2, 0] = -1
    assert list(pair_strength(v)) == [0, 2, 0]
    print("self-check passed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--refits", type=int, help="short test on made-up yields, writes nothing")
    a.add_argument("--real", action="store_true")
    a = a.parse_args()
    assert not (a.real and (a.synthetic or a.refits)), "--real runs alone and in full"
    self_check()
    if not (a.real or a.synthetic):
        return
    d, weather = load()
    if a.real:
        y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
        tables = analyse(d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1"), weather, HERE / "results", None)
    else:
        tables = analyse(synthetic(d, weather, 0.9, np.random.default_rng(0)), weather, HERE / "results_synthetic", a.refits)
        p, cols = add_history(planted(d, weather, np.random.default_rng(5))), ["harvest_year", *SOIL, *weather]
        s = rolling(p, cols, "rf")[1]
        r = Parallel(n_jobs=2)(delayed(forest_values)(p, cols, s, q) for q in [None, *region_draws(p, a.refits or 30)])
        t = threshold_table(test_rows(p, cols), r[0][0], [q[0] for q in r[1:]], cols, {c: c == "dv_tmax" for c in cols})
        tables["planted threshold at dv_tmax = 0.5"] = t[t.factor == "dv_tmax"]
        if a.refits is None:
            t.to_csv(HERE / "results_synthetic" / "thresholds_planted.csv", index=False, float_format="%.6g")
    for name, t in tables.items():
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
