"""Date palm explanation stability measured as in the 39-panel study (Jaccard overlap, year left out), and extra checklist items.
Exploratory, see DEVIATIONS.md. Run explain.py --real first. Writes results/panel_*.csv and results/figure_data.npz.

python date_palm_study/panel_comparison.py
"""
import itertools
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from explain import MAIN, agreement, direction, explain, importance, settings_for, shap_values, shuffled, spearman, top
from models import FIRST_TRAIN, HERE, SOIL, TESTS, add_history, load, make, synthetic
from thresholds import forest_values, region_draws, test_rows

OUT = HERE / "results"


def jaccard(a, b):
    """Overlap of the five leading factors. Column 0 is the harvest year and is left out."""
    a, b = top(a[1:]), top(b[1:])
    return len(a & b) / len(a | b)


def year_blocks(d, rng):
    """Keeps every region's trend and moves the departures of all regions together between years."""
    w = d.pivot(index="harvest_year", columns="region", values="y")
    t = w.index.to_numpy(float)
    fit = np.column_stack([np.polyval(np.polyfit(t, w[r], 1), t) for r in w])
    new = pd.DataFrame(fit + (w.to_numpy() - fit)[rng.permutation(len(w))], index=w.index, columns=w.columns)
    d = d.copy()
    d["y"] = [new.at[h, r] for h, r in zip(d.harvest_year, d.region)]
    return d


def pairs(imp):
    p = list(itertools.combinations(imp, 2))
    return {"jaccard": np.mean([jaccard(a, b) for a, b in p]), "rank_correlation": np.mean([spearman(a[1:], b[1:]) for a, b in p])}


def later_models(d, cols, kind, settings):
    """Importances on the 2011 rows for the models of all five test years."""
    out, T = [], d[d.harvest_year == TESTS[-1]][cols].to_numpy(float)
    for t in TESTS:
        tr, s = d[d.harvest_year.between(FIRST_TRAIN, t - 1)], settings[t]
        m = make(kind, s["params"]).fit(tr[cols].to_numpy(), tr.y - tr[s["anchor"]])
        out.append(importance(shap_values(m, kind, tr[cols].to_numpy(float), T)))
    return out


def main():
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    assert len(x) == 143
    b = year_blocks(x, np.random.default_rng(0))
    assert np.allclose(x.groupby("region").y.mean(), b.groupby("region").y.mean()) and not np.allclose(x.y, b.y)
    cols = ["harvest_year", *SOIL, *weather]
    raw = {"data": x, **{f"shuffled{i:02d}": shuffled(x, np.random.default_rng([7, i])) for i in range(19)},
           **{f"blocks{i:02d}": year_blocks(x, np.random.default_rng([17, i])) for i in range(19)},
           **{f"known{int(100 * s)}_{i}": synthetic(d, weather, s, np.random.default_rng([13, i, int(100 * s)])) for s in (0.6, 0.9) for i in range(3)}}
    sets = {n: add_history(v) for n, v in raw.items()}
    keys = [(n, k) for n in sets for k in MAIN]
    with Parallel(n_jobs=10) as run:
        chosen = dict(zip(keys, run(delayed(settings_for)(sets[n], cols, k) for n, k in keys)))
        jobs = [(n, k, r) for n, k in keys for r in [None, *region_draws(x, 30)]]
        res = run(delayed(explain)(sets[n], cols, k, chosen[n, k], r, ()) for n, k, r in jobs)
    vals = {q: [r for j, r in zip(jobs, res) if j[:2] == q] for q in keys}  # the first entry is the fit to all regions

    saved = pd.read_csv(OUT / "explain_stability.csv").query("method == 'shap'").set_index(["set", "model"]).top5_overlap
    rows, freq = [], []
    for (n, k), v in vals.items():
        imp = [importance(r["shap"]) for r in v]
        if (n, k) in saved.index:
            again = np.mean([agreement(a, b)["top5_overlap"] for a, b in itertools.combinations(imp[1:], 2)])
            assert abs(again - saved[n, k]) < 1e-5, (n, k, again, saved[n, k])
        lead = [j + 1 for j in top(imp[0][1:])]
        sign = np.array([direction(r["shap"], r["dist"]) for r in v])
        rows.append({"set": n, "model": k, **pairs(imp[1:]), "refit_vs_all": np.mean([jaccard(imp[0], i) for i in imp[1:]]),
                     "direction_kept": (sign[1:, lead] == sign[0, lead]).mean(), "top5_share": np.mean([np.sort(i[1:])[-5:].sum() / i[1:].sum() for i in imp[1:]])})
        tops = np.array([[j in top(i) for j in range(len(cols))] for i in imp[1:]]).mean(0)  # with the year, as in the plan
        freq += [{"set": n, "model": k, "factor": c, "top5_frequency": f} for c, f in zip(cols, tops)]
    pd.DataFrame(rows).to_csv(OUT / "panel_stability.csv", index=False, float_format="%.6g")
    pd.DataFrame(freq).to_csv(OUT / "panel_top5_frequency.csv", index=False, float_format="%.6g")

    rng, more = np.random.default_rng(23), []
    for k in MAIN:
        v = vals["data", k][0]["shap"]
        halves = [rng.permutation(len(v)) for _ in range(200)]
        more.append({"model": k, "measure": "split halves of the explained rows",
                     "jaccard": np.mean([jaccard(importance(v[h[:27]]), importance(v[h[27:]])) for h in halves])})
        more.append({"model": k, "measure": "more seasons, same rows", **pairs(later_models(sets["data"], cols, k, chosen["data", k]))})
        more.append({"model": k, "measure": "between test seasons", **pairs([importance(q) for q in np.split(v, len(TESTS))])})
    f = pd.read_csv(OUT / "explain_factors.csv").query("method == 'shap'")
    learners = [f[f.model == k].set_index("factor").importance_t_ha[cols].to_numpy() for k in ("rf", "ridge", "xgb")]
    more.append({"model": "rf, ridge, xgb", "measure": "three learners", **pairs(learners)})
    pd.DataFrame(more).to_csv(OUT / "panel_other_measures.csv", index=False, float_format="%.6g")

    p = pd.read_csv(OUT / "predictions_offset+0.csv")
    p["history_average"] = p[["all", "last5", "last1", "trend"]].mean(axis=1)
    e = p.drop(columns=["region", "harvest_year", "y"]).sub(p.y, axis=0)
    pd.DataFrame({"rmse": np.sqrt((e ** 2).mean()), "mean_error": e.mean()}).to_csv(OUT / "panel_mean_error.csv", float_format="%.6g")

    s = {int(t): q for t, q in json.loads((OUT / "explain_summary.json").read_text())["settings"]["data_rf"].items()}
    sv, iv = forest_values(sets["data"], cols, s, None)
    assert np.allclose(sv, vals["data", "rf"][0]["shap"], atol=1e-9)
    np.savez_compressed(OUT / "figure_data.npz", factors=np.array(cols), x=test_rows(sets["data"], cols), shap=sv, interactions=iv)


if __name__ == "__main__":
    main()
