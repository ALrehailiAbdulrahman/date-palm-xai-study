"""Date palm models and explanation checks. The rules are in ANALYSIS_PLAN.md.

python date_palm_study/models.py --synthetic     made-up yields only: tests the code and the decision rule
python date_palm_study/models.py --real          real yields, results in results/ (plan not registered, see DEVIATIONS.md)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
TESTS = range(2007, 2012)
FIRST_TRAIN = 2001  # every training row has at least two earlier yields
SOIL = ["soil_ph", "soil_clay_pct", "soil_soc_g_kg"]
ANCHORS = ("all", "last5", "last1")
SHRINK = (0.25, 0.5, 1.0)
BASELINES = ("all", "last5", "last1", "trend")
GRID = {"rf": [{"min_samples_leaf": a, "max_features": b} for a in (3, 8) for b in (0.33, 1.0)],
        "xgb": [{"max_depth": a, "n_estimators": b} for a in (1, 2) for b in (50, 150)],
        "ridge": [{"alpha": a} for a in (1, 10, 100, 1000)],
        "svr": [{"C": a, "epsilon": 0.1} for a in (0.1, 0.3, 1, 3)]}


def make(kind, p):
    if kind == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1, **p)
    if kind == "xgb":
        return XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=5, random_state=42, n_jobs=1, **p)
    return make_pipeline(StandardScaler(), Ridge(**p) if kind == "ridge" else SVR(**p))


def load(offset=0):
    """Predictors for the study rows. offset moves the weather: +1 joins the weather of the following year."""
    w = pd.read_csv(HERE / "weather_anomalies.csv")
    w["harvest_year"] -= offset
    s = pd.read_csv(HERE / "soil_regions.csv")
    d = w[w.harvest_year.between(1999, 2011)].merge(s[["region", *SOIL]], on="region", validate="m:1")
    weather = [c for c in w.columns if c not in ("region", "harvest_year")]
    assert len(d) == 11 * 13 and d.notna().all().all()
    return d.sort_values(["region", "harvest_year"]).reset_index(drop=True), weather


def add_history(d):
    """Baselines for each row from earlier years of the same region only."""
    d = d.sort_values(["region", "harvest_year"]).reset_index(drop=True)
    for b in BASELINES:
        d[b] = np.nan
    for _, g in d.groupby("region"):
        y, t = g.y.to_numpy(), g.harvest_year.to_numpy()
        for i in range(1, len(g)):
            k = g.index[i]
            d.loc[k, "all"], d.loc[k, "last5"], d.loc[k, "last1"] = y[:i].mean(), y[max(0, i - 5):i].mean(), y[i - 1]
            d.loc[k, "trend"] = np.polyval(np.polyfit(t[:i] - t[i], y[:i], 1), 0) if i >= 3 else y[:i].mean()
    return d


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def tune(train, cols, kind):
    """Rolling validation on the last two training years. Ties go to the first option."""
    last = train.harvest_year.max()
    best = (np.inf, None)
    for a, p in itertools.product(ANCHORS, GRID[kind]):
        obs, anc, cor = [], [], []
        for v in (last - 1, last):
            tr, va = train[train.harvest_year < v], train[train.harvest_year == v]
            m = make(kind, p).fit(tr[cols], tr.y - tr[a])
            obs.append(va.y); anc.append(va[a]); cor.append(m.predict(va[cols]))
        obs, anc, cor = map(np.concatenate, (obs, anc, cor))
        for s in SHRINK:
            e = rmse(obs, anc + s * cor)
            if e < best[0] - 1e-12:
                best = (e, {"anchor": a, "shrink": s, "params": p})
    return best[1]


def rolling(d, cols, kind, settings=None):
    """One forecast per region for every test year, from a model fitted to earlier years."""
    pred, used = pd.Series(np.nan, index=d.index), {}
    for t in TESTS:
        tr, te = d[d.harvest_year.between(FIRST_TRAIN, t - 1)], d[d.harvest_year == t]
        s = settings[t] if settings else tune(tr, cols, kind)
        m = make(kind, s["params"]).fit(tr[cols], tr.y - tr[s["anchor"]])
        pred[te.index] = te[s["anchor"]] + s["shrink"] * m.predict(te[cols])
        used[t] = s
    return pred.dropna(), used


def compare(d, pred, ref, n=5000, seed=1):
    """RMSE(ref) - RMSE(pred), with a 97.5% interval (two main models) from resampling regions. Positive means pred is better."""
    e = pd.DataFrame({"r": d.region, "t": d.harvest_year, "a": (d.y - pred) ** 2, "b": (d.y - ref) ** 2}).loc[pred.index]
    A, B = (e.pivot(index="r", columns="t", values=c).to_numpy() for c in "ab")
    i = np.random.default_rng(seed).integers(0, len(A), (n, len(A)))
    diff = np.sqrt(B[i].mean((1, 2))) - np.sqrt(A[i].mean((1, 2)))
    lo, hi = np.percentile(diff, [1.25, 98.75])
    return {"gain": float(np.sqrt(B.mean()) - np.sqrt(A.mean())), "lo": float(lo), "hi": float(hi),
            "years_better": int((A.mean(0) < B.mean(0)).sum())}


def skill(d, pred, refs):
    """The skill rule: better than every reference, interval above zero and at least 4 of 5 years."""
    c = {k: compare(d, pred, r) for k, r in refs.items()}
    return all(x["lo"] > 0 and x["years_better"] >= 4 for x in c.values()), c


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"rmse": rmse(y, p), "rmse_pct": 100 * rmse(y, p) / y.mean(), "mae": float(np.abs(y - p).mean()),
            "mape_pct": float(100 * np.abs((y - p) / y).mean()), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def evaluate(d, weather, kinds=("rf", "xgb", "ridge", "svr")):
    """All models and baselines on the same 55 rows."""
    if "trend" not in d:  # checks.py passes its own histories
        d = add_history(d)
    full = ["harvest_year", *SOIL, *weather]
    test = d[d.harvest_year.isin(TESTS)]
    out = {"baseline_" + b: metrics(test.y, test[b]) for b in BASELINES}
    preds, used = {}, {}
    for k in kinds:
        for arm, cols in (("year", ["harvest_year"]), ("year_soil", ["harvest_year", *SOIL]), ("full", full)):
            preds[k, arm], used[k, arm] = rolling(d, cols, k)
            out[f"{k}_{arm}"] = metrics(test.y, preds[k, arm][test.index])
    rules = {}
    for k in kinds:
        beats_history, a = skill(d, preds[k, "full"], {b: d[b] for b in BASELINES})
        beats_control, b = skill(d, preds[k, "full"], {"year_soil": preds[k, "year_soil"]})
        rules[k] = {"skill": beats_history, "weather_skill": beats_history and beats_control, "comparisons": {**a, **b}}
    return d, preds, used, out, rules


def synthetic(d, weather, share, rng):
    """Made-up yields: region level, drift and noise. share is the part of yearly variance that comes from two known drivers."""
    d = d.copy()
    z = d[["dv_tmax", "fl_rain"]].to_numpy()
    sig = -(z - z.mean(0)) @ np.array([0.7, 0.5])
    sig = sig / sig.std()
    region = d.region.map({r: v for r, v in zip(d.region.unique(), rng.normal(6.5, 1.5, 11))})
    e = np.zeros(len(d))
    for _, g in d.groupby("region"):
        for a, b in zip(g.index[:-1], g.index[1:]):
            e[b] = 0.6 * e[a] + rng.normal()
    e /= e.std()
    d["y"] = (region + 0.8 * (np.sqrt(share) * sig + np.sqrt(1 - share) * e)).clip(lower=1)
    return d


def self_check():
    d, weather = load()
    d = synthetic(d, weather, 0.5, np.random.default_rng(0))
    h = add_history(d)
    g = h[h.region == "Qassim"].set_index("harvest_year")
    assert np.isclose(g["last1"][2007], g.y.loc[2006]) and np.isclose(g["last5"][2007], g.y.loc[2002:2006].mean()) and np.isclose(g["all"][2001], g.y.loc[1999:2000].mean())
    later = d.copy()
    later.loc[later.harvest_year >= 2008, "y"] += 100  # later yields must not change an earlier forecast
    cols = ["harvest_year", *SOIL, *weather]
    p1, p2 = rolling(h, cols, "ridge")[0], rolling(add_history(later), cols, "ridge")[0]
    first = h.harvest_year[p1.index] == 2007
    assert first.sum() == 11 and np.allclose(p1[first], p2[first])
    assert len(p1) == 55
    print("self-check passed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--real", action="store_true")
    a.add_argument("--sims", type=int, default=40)
    a = a.parse_args()
    self_check()
    if a.synthetic:
        from joblib import Parallel, delayed
        d, weather = load()

        def one(share, i):
            r = evaluate(synthetic(d, weather, share, np.random.default_rng([i, int(share * 100)])), weather, ("rf", "ridge"))[4]
            return {"signal_share": share, **{f"{k}_{q}": r[k][q] for k in r for q in ("skill", "weather_skill")}}
        r = pd.DataFrame(Parallel(n_jobs=8)(delayed(one)(s, i) for s in (0.0, 0.3, 0.6, 0.9) for i in range(a.sims)))
        for q in ("skill", "weather_skill"):
            r["either_" + q] = r["rf_" + q] | r["ridge_" + q]
        t = r.groupby("signal_share").mean()
        t.to_csv(HERE / "synthetic_rule_check.csv")
        print(t)
    if a.real:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
        for offset in (0, 1, -1):  # main run, other reading of the year label, wrong-season check
            d, weather = load(offset)
            d = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
            assert len(d) == 143
            d, preds, used, m, rules = evaluate(d, weather)
            pd.DataFrame(m).T.to_csv(out / f"metrics_offset{offset:+d}.csv", float_format="%.6g")
            test = d[d.harvest_year.isin(TESTS)]
            pd.concat([test[["region", "harvest_year", "y", *BASELINES]], *[p.rename("_".join(k)) for k, p in preds.items()]], axis=1) \
                .to_csv(out / f"predictions_offset{offset:+d}.csv", index=False, float_format="%.8g")
            (out / f"rules_offset{offset:+d}.json").write_text(json.dumps(
                {"rules": rules, "settings": {"_".join(k): v for k, v in used.items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
