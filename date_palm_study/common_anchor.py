"""Exploratory checks after the simulated review: common anchor, weather differences, influence of single regions and years.
Rules: last section of DEVIATIONS.md. Writes results/anchor_*.csv.

python date_palm_study/common_anchor.py
"""
import pandas as pd
import numpy as np
from joblib import Parallel, delayed

import models
from explain import MAIN, direction, explain, importance, shuffled
from models import HERE, SOIL, TESTS, add_history, evaluate, load, rmse, rolling, synthetic
from panel_comparison import OUT, jaccard, pairs, year_blocks
from thresholds import region_draws

FREE = models.ANCHORS


def settings(d, cols, kind, anchors):
    models.ANCHORS = anchors
    try:
        return rolling(d, cols, kind)[1]
    finally:
        models.ANCHORS = FREE


def scores(d, weather, kinds, anchors):
    models.ANCHORS = anchors
    try:
        return evaluate(d, weather, kinds)
    finally:
        models.ANCHORS = FREE


def differences(d, weather):
    """The weather of each year minus that of the year before in the same region."""
    w = pd.read_csv(HERE / "weather_anomalies.csv").sort_values(["region", "harvest_year"])
    assert (w.groupby("region").harvest_year.diff().dropna() == 1).all()
    w[weather] = w.groupby("region")[weather].diff()
    d = d.drop(columns=weather).merge(w[["region", "harvest_year", *weather]], on=["region", "harvest_year"], validate="1:1")
    assert d[weather].notna().all().all()
    return d


def main():
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    z = differences(x, weather)
    r = x.region.iloc[0]
    a, b = (q[q.region == r].set_index("harvest_year") for q in (x, z))
    assert len(x) == len(z) == 143 and np.isclose(b.dv_tmax[2005], a.dv_tmax[2005] - a.dv_tmax[2004]) and np.allclose(a.y, b.y)
    cols = ["harvest_year", *SOIL, *weather]

    # C. influence, from the saved predictions
    p = pd.read_csv(OUT / "predictions_offset+0.csv")
    m = ["last1", "rf_full", "rf_year", "rf_year_soil", "ridge_full", "ridge_year", "ridge_year_soil", "xgb_full", "svr_full"]
    keep = {"all rows": p.y.notna(), **{f"without {g}": p.region != g for g in p.region.unique()}, **{f"without {t}": p.harvest_year != t for t in TESTS}}
    e = (p.y - p.last1) ** 2
    pd.DataFrame([{"rows": n, "n": int(k.sum()), "share_of_last1_squared_error": e[~k].sum() / e.sum(), **{c: rmse(p.y[k], p[c][k]) for c in m}} for n, k in keep.items()]) \
        .to_csv(OUT / "anchor_influence.csv", index=False, float_format="%.6g")

    with Parallel(n_jobs=10) as run:
        # B. weather differences
        rows = []
        for name, q in (("weather", x), ("weather differences", z)):
            *_, used, out, rules = scores(q, weather, ("rf", "xgb", "ridge", "svr"), ("last1",))
            rows += [{"inputs": name, "method": k, **v, **({q: rules[k[:-5]][q] for q in ("skill", "weather_skill")} if k.endswith("_full") else {})} for k, v in out.items()]
        pd.DataFrame(rows).to_csv(OUT / "anchor_weather_differences.csv", index=False, float_format="%.6g")
        print(pd.DataFrame(rows)[["inputs", "method", "rmse", "skill", "weather_skill"]].to_string(), flush=True)

        def power(share, i, diff):
            g = synthetic(d, weather, share, np.random.default_rng([i, int(share * 100)]))
            q = scores(differences(g, weather) if diff else g, weather, MAIN, ("last1",))[4]
            return {"signal_share": share, "weather_differences": diff, **{k: q[k]["weather_skill"] for k in MAIN}, "either": any(q[k]["weather_skill"] for k in MAIN)}
        w = pd.DataFrame(run(delayed(power)(s, i, f) for s in (0.0, 0.6, 0.9) for i in range(24) for f in (False, True)))
        w.groupby(["signal_share", "weather_differences"]).mean().to_csv(OUT / "anchor_power.csv", float_format="%.4g")
        print(w.groupby(["signal_share", "weather_differences"]).mean(), flush=True)

        # A. common anchor and D. settings
        raw = {"data": x, **{f"shuffled{i:02d}": shuffled(x, np.random.default_rng([7, i])) for i in range(19)},
               **{f"blocks{i:02d}": year_blocks(x, np.random.default_rng([17, i])) for i in range(19)},
               **{f"known60_{i:02d}": synthetic(d, weather, 0.6, np.random.default_rng([13, i, 60])) for i in range(19)}}
        sets = {n: add_history(v) for n, v in raw.items()}
        stab, used = [], []
        for label, anchors in (("free", FREE), ("last1", ("last1",)), ("all", ("all",))):
            keys = [(n, k) for n in sets for k in MAIN]
            chosen = dict(zip(keys, run(delayed(settings)(sets[n], cols, k, anchors) for n, k in keys)))
            used += [{"anchor_rule": label, "set": n, "model": k, "test_year": t, "anchor": s["anchor"], "shrink": s["shrink"], **s["params"]} for (n, k), v in chosen.items() for t, s in v.items()]
            jobs = [(n, k, r) for n, k in keys for r in [None, *region_draws(x, 30)]]
            res = run(delayed(explain)(sets[n], cols, k, chosen[n, k], r, ()) for n, k, r in jobs)
            for q in keys:
                v = [r for j, r in zip(jobs, res) if j[:2] == q]
                imp = [importance(r["shap"]) for r in v]
                lead = np.argsort(-imp[0][1:], kind="stable")[:5] + 1
                sign = np.array([direction(r["shap"], r["dist"]) for r in v])
                known = [cols.index(c) for c in ("dv_tmax", "fl_rain")]
                stab.append({"anchor_rule": label, "set": q[0], "model": q[1], **pairs(imp[1:]), "refit_vs_all": np.mean([jaccard(imp[0], i) for i in imp[1:]]),
                             "direction_kept": (sign[1:, lead] == sign[0, lead]).mean(), "top5_share": np.mean([np.sort(i[1:])[-5:].sum() / i[1:].sum() for i in imp[1:]]),
                             "known_found": len(set(known) & set(lead)) if q[0].startswith("known") else np.nan,
                             "first_factor": cols[lead[0]]})
            pd.DataFrame(stab).to_csv(OUT / "anchor_stability.csv", index=False, float_format="%.6g")
            pd.DataFrame(used).to_csv(OUT / "anchor_settings.csv", index=False, float_format="%.6g")
            print(label, "done", flush=True)

    old = pd.read_csv(OUT / "panel_stability.csv").set_index(["set", "model"]).jaccard
    s = pd.DataFrame(stab)
    s["old_name"] = s.set.str.replace(r"(known60)_0(\d)$", r"\1_\2", regex=True)
    for q in s[s.anchor_rule == "free"].itertuples():  # the free version must repeat the earlier comparison
        if (q.old_name, q.model) in old.index:
            assert abs(old[q.old_name, q.model] - q.jaccard) < 1e-5, q
    print("repeats the earlier comparison")


if __name__ == "__main__":
    main()
