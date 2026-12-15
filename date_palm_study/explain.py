"""SHAP and LIME rankings and their stability. Rules: ANALYSIS_PLAN.md section 6. Choices: DEVIATIONS.md.

python date_palm_study/explain.py --synthetic [--quick]    made-up yields only, results in results_synthetic/
python date_palm_study/explain.py --real                   real yields, results in results/
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import rankdata

from models import FIRST_TRAIN, HERE, SOIL, TESTS, add_history, load, make, rolling, synthetic

MAIN = ("rf", "ridge")
STAGES = {"fl": "flowering", "fs": "fruit set", "dv": "development", "rp": "ripening"}
TOP = 5


def group(c):
    return "year" if c == "harvest_year" else "soil" if c in SOIL else STAGES[c[:2]]


def ranked_forest(m, *Xs):
    """The same trees and rows with every split point replaced by its rank. SHAP 0.46 rounds split points to float32,
    which can send a row down the wrong branch (see replication_package/research/explain_verified.py)."""
    trees = [e.tree_ for e in m.estimators_]
    cuts = [np.unique(np.concatenate([t.threshold[t.feature == j] for t in trees])) for j in range(Xs[0].shape[1])]
    out = []
    for t in trees:
        th = np.zeros(t.node_count)
        for j, c in enumerate(cuts):
            th[t.feature == j] = np.searchsorted(c, t.threshold[t.feature == j])
        out.append({"children_left": t.children_left, "children_right": t.children_right, "children_default": t.children_left,
                    "features": t.feature, "thresholds": th, "values": t.value[:, 0, :] / len(trees), "node_sample_weight": t.weighted_n_node_samples})
    z = [np.column_stack([np.searchsorted(c, X[:, j].astype(np.float32)) for j, c in enumerate(cuts)]).astype(float) for X in Xs]
    return {"trees": out, "base_offset": 0.0, "internal_dtype": np.float64, "input_dtype": np.float64,
            "objective": "squared_error", "tree_output": "raw_value"}, *z


def shap_values(m, kind, X, T):
    """Exact SHAP values against all training rows. SHAP cuts the background to 100 rows unless told otherwise."""
    if kind == "ridge":
        scale, ridge = m[0], m[-1]
        v = (T - X.mean(0)) / scale.scale_ * ridge.coef_
    else:
        tree, zX, zT = ranked_forest(m, X, T) if kind == "rf" else (m, X, T)
        bg = shap.maskers.Independent(zX, max_samples=len(zX))
        v = shap.TreeExplainer(tree, data=bg, feature_perturbation="interventional").shap_values(zT, check_additivity=False)
    assert np.abs(v.sum(1) + m.predict(X).mean() - m.predict(T)).max() < 1e-5
    return v


def lime_values(m, X, T, seed):
    """LIME slopes times the distance from the training mean, so they are on the same scale as SHAP. Also returns the fit (R2)."""
    e = LimeTabularExplainer(X, mode="regression", discretize_continuous=False, random_state=seed)
    v, fit = np.zeros(T.shape), []
    for i, t in enumerate(T):
        x = e.explain_instance(t, m.predict, num_features=X.shape[1], num_samples=5000)
        for j, slope in x.local_exp[1]:
            v[i, j] = slope * (t[j] - e.scaler.mean_[j]) / e.scaler.scale_[j]
        fit.append(x.score)
    return v, fit


def explain(d, cols, kind, settings, regions=None, lime_seeds=(0,)):
    """Values for the 55 test rows, on the predicted departure. regions: resampled regions used for fitting only."""
    sv, dist, lv, fit = [], [], {s: [] for s in lime_seeds}, []
    for t in TESTS:
        tr, te = d[d.harvest_year.between(FIRST_TRAIN, t - 1)], d[d.harvest_year == t]
        s = settings[t]
        f = tr if regions is None else pd.concat([tr[tr.region == r] for r in regions])
        m = make(kind, s["params"]).fit(f[cols].to_numpy(), f.y - f[s["anchor"]])
        X, T = tr[cols].to_numpy(float), te[cols].to_numpy(float)  # the same background for every refit
        sv.append(s["shrink"] * shap_values(m, kind, X, T))
        dist.append(T - X.mean(0))
        for q in lime_seeds:
            v, r = lime_values(m, X, T, q)
            lv[q].append(s["shrink"] * v)
            fit += r
    return {"shap": np.vstack(sv), "lime": {q: np.vstack(v) for q, v in lv.items()}, "dist": np.vstack(dist), "fit": fit}


def importance(v):
    return np.abs(v).mean(0)


def top(imp, k=TOP):
    return set(np.argsort(-imp, kind="stable")[:k])


def direction(v, dist):
    """+1 if higher values of the factor raise the prediction, -1 if they lower it."""
    return np.sign((v * dist).sum(0))


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def agreement(a, b):
    return {"top5_overlap": len(top(a) & top(b)) / TOP, "rank_correlation": spearman(a, b)}


def stability(vals, dist):
    """vals: refits x rows x factors."""
    imp = np.array([importance(v) for v in vals])
    tops = np.array([[j in top(i) for j in range(imp.shape[1])] for i in imp])
    sign = np.array([direction(v, dist) for v in vals])
    pairs = [agreement(a, b) for a, b in itertools.combinations(imp, 2)]
    return {"top5_frequency": tops.mean(0), "same_direction": np.maximum((sign > 0).mean(0), (sign < 0).mean(0)),
            "top5_overlap": float(np.mean([p["top5_overlap"] for p in pairs])),
            "rank_correlation": float(np.mean([p["rank_correlation"] for p in pairs])),
            "top5_share": float(np.mean([np.sort(i)[::-1][:TOP].sum() / i.sum() for i in imp]))}


def settings_for(d, cols, kind):
    return rolling(d, cols, kind)[1]


def refit(d, cols, kind, settings, regions):
    r = explain(d, cols, kind, settings, regions)
    return r["shap"], r["lime"][0], r["dist"]


def shuffled(d, rng):
    """Yields shuffled among the years of each region."""
    d = d.copy()
    d["y"] = d.groupby("region").y.transform(lambda y: rng.permutation(y.to_numpy()))
    return d


def study(sets, cols, draws):
    """Tune every data set once, then refit it on the same resampled regions. Returns stability and values per set, model and method."""
    keys = [(n, k) for n in sets for k in MAIN]
    with Parallel(n_jobs=10) as run:
        chosen = dict(zip(keys, run(delayed(settings_for)(sets[n], cols, k) for n, k in keys)))
        jobs = [(n, k, i) for n, k in keys for i in range(len(draws))]
        res = run(delayed(refit)(sets[n], cols, k, chosen[n, k], draws[i]) for n, k, i in jobs)
    stab, values = {}, {}
    for n, k in keys:
        mine = [r for j, r in zip(jobs, res) if j[:2] == (n, k)]
        for q, method in enumerate(("shap", "lime")):
            values[n, k, method] = np.array([r[q] for r in mine])
            stab[n, k, method] = stability(values[n, k, method], mine[0][2])
    return chosen, stab, values


def analyse(d, weather, known, out, n_shuffles=19, n_refits=30):
    """d: study rows with yields. known: made-up sets with two known drivers, by name."""
    cols = ["harvest_year", *SOIL, *weather]
    raw = {"data": d, **{f"shuffled{i:02d}": shuffled(d, np.random.default_rng([7, i])) for i in range(n_shuffles)}, **known}
    sets = {n: add_history(x) for n, x in raw.items()}
    names = d.region.unique()
    draws = [np.random.default_rng([11, i]).choice(names, len(names)) for i in range(n_refits)]
    chosen, stab, values = study(sets, cols, draws)

    point = {k: explain(sets["data"], cols, k, chosen["data", k], lime_seeds=(0, 1, 2)) for k in MAIN}
    xgb = explain(sets["data"], cols, "xgb", settings_for(sets["data"], cols, "xgb"), lime_seeds=())
    imp = {(k, "shap"): importance(point[k]["shap"]) for k in MAIN}
    imp |= {(k, "lime"): np.mean([importance(v) for v in point[k]["lime"].values()], axis=0) for k in MAIN}
    imp["xgb", "shap"] = importance(xgb["shap"])

    rows = []
    for (k, method), v in imp.items():
        t = pd.DataFrame({"model": k, "method": method, "factor": cols, "group": [group(c) for c in cols], "importance_t_ha": v})
        t["rank"] = t.importance_t_ha.rank(ascending=False, method="first").astype(int)
        t["rank_without_year"] = t.importance_t_ha.where(t.factor != "harvest_year").rank(ascending=False, method="first")
        if k in MAIN:
            vals = point[k]["shap"] if method == "shap" else np.mean(list(point[k]["lime"].values()), axis=0)
            t["direction"] = direction(vals, point[k]["dist"])
            s = stab["data", k, method]
            shuf = np.array([stab[f"shuffled{i:02d}", k, method]["top5_frequency"] for i in range(n_shuffles)])
            t["top5_frequency"], t["same_direction"], t["shuffled_max_top5_frequency"] = s["top5_frequency"], s["same_direction"], shuf.max(0)
            t["stable"] = (t.top5_frequency >= 0.8) & (t.same_direction >= 0.9) & (t.top5_frequency > t.shuffled_max_top5_frequency)
        rows.append(t)
    factors = pd.concat(rows, ignore_index=True)
    groups = factors.groupby(["model", "method", "group"]).importance_t_ha.agg(total="sum", per_variable="mean").reset_index()
    levels = pd.DataFrame([{"set": n, "model": k, "method": m, **{q: s[q] for q in ("top5_overlap", "rank_correlation", "top5_share")},
                            "mean_top5_frequency_known_drivers": float(np.mean([s["top5_frequency"][cols.index(c)] for c in ("dv_tmax", "fl_rain")]))}
                           for (n, k, m), s in stab.items()])
    agree = {f"{'_'.join(a)} vs {'_'.join(b)}": agreement(imp[a], imp[b]) for a, b in itertools.combinations(imp, 2)}
    for k in MAIN:
        seeds = [importance(v) for v in point[k]["lime"].values()]
        agree[f"{k}_lime between seeds"] = {q: float(np.mean([agreement(a, b)[q] for a, b in itertools.combinations(seeds, 2)]))
                                            for q in ("top5_overlap", "rank_correlation")}
    fit = {k: dict(zip(("min", "median", "max"), np.percentile(point[k]["fit"], [0, 50, 100]))) for k in MAIN}

    out.mkdir(exist_ok=True)
    factors.to_csv(out / "explain_factors.csv", index=False, float_format="%.6g")
    groups.to_csv(out / "explain_groups.csv", index=False, float_format="%.6g")
    levels.to_csv(out / "explain_stability.csv", index=False, float_format="%.6g")
    (out / "explain_summary.json").write_text(json.dumps({"lime_fit_r2": fit, "agreement": agree,
        "settings": {"_".join(k): v for k, v in chosen.items() if k[0] == "data"}}, indent=1, default=float))
    np.savez_compressed(out / "explain_refits.npz", factors=np.array(cols),  # thresholds in section 7 need the refit values
                        **{f"{k}_{m}": values["data", k, m] for k in MAIN for m in ("shap", "lime")})
    return factors, groups, levels, agree, fit


def self_check():
    d, weather = load()
    d = add_history(synthetic(d, weather, 0.9, np.random.default_rng(0)))
    cols = ["harvest_year", *SOIL, *weather]
    s = {t: {"anchor": "last1", "shrink": 0.5, "params": {"alpha": 1}} for t in TESTS}
    r = explain(d, cols, "ridge", s)
    assert r["shap"].shape == (55, 15)
    assert np.allclose(r["shap"], r["lime"][0], atol=0.02) and min(r["fit"]) > 0.95  # a straight-line model: LIME must match SHAP
    x = shuffled(d, np.random.default_rng(0))
    assert not np.allclose(x.y, d.y) and np.allclose(x.groupby("region").y.sum(), d.groupby("region").y.sum())
    v = np.array([[[3.0, -1, 0, 0, 0, 0.1]], [[3.0, 1, 0, 0, 0, 0.1]]])
    q = stability(v, np.ones((1, 6)))
    assert q["top5_frequency"][0] == 1 and q["same_direction"][1] == 0.5 and np.isclose(q["top5_overlap"], 1)
    print("self-check passed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--quick", action="store_true", help="made-up yields with 2 shuffles and 3 refits")
    a.add_argument("--real", action="store_true")
    a = a.parse_args()
    assert not (a.real and (a.quick or a.synthetic)), "--real runs alone and in full"
    self_check()
    if not (a.real or a.synthetic):
        return
    d, weather = load()
    known = {f"known{int(100 * s)}_{i}": synthetic(d, weather, s, np.random.default_rng([13, i, int(100 * s)])) for s in (0.6, 0.9) for i in range(3)}
    if a.real:
        y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
        x, out = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1"), HERE / "results"
    else:
        x, out = synthetic(d, weather, 0.9, np.random.default_rng(0)), HERE / "results_synthetic"
    assert len(x) == 143
    if a.quick:
        known = {"known90_0": known["known90_0"]}
    r = analyse(x, weather, known, out, *((2, 3) if a.quick else (19, 30)))
    if a.synthetic:
        for t in r:
            print(t if isinstance(t, pd.DataFrame) else json.dumps(t, indent=1, default=float))


if __name__ == "__main__":
    main()
