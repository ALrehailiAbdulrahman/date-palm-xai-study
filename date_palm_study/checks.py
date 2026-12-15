"""The three remaining checks of ANALYSIS_PLAN.md: data jumps, leave-one-out and national nitrogen use. Choices are in DEVIATIONS.md.

python date_palm_study/checks.py --synthetic     made-up yields only: tests the code, writes nothing
python date_palm_study/checks.py --real          real yields, results in results/
"""
import argparse
import json
import zipfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from models import BASELINES, FIRST_TRAIN, GRID, HERE, SOIL, TESTS, add_history, evaluate, load, make, metrics, synthetic, tune

JUMPS = [("Al-Jouf", 1999), ("Al-Jouf", 2000), ("Tabuk", 2005)]


def is_jump(d):
    return pd.Series([k in JUMPS for k in zip(d.region, d.harvest_year)], index=d.index)


def without_jumps(d, keep_history):
    """keep_history: the jump years still count as earlier yields but are never a training target."""
    if keep_history:
        h = add_history(d)
        return h[~is_jump(h)]
    h = add_history(d[~is_jump(d)])
    return h[h.groupby("region").cumcount() >= 2]  # every training row needs two earlier yields


def nitrogen():
    """National agricultural use of nitrogen in tonnes, by calendar year (FAOSTAT)."""
    with zipfile.ZipFile(HERE.parent / "date_palm_raw" / "Inputs_FertilizersNutrient_E_Asia.zip") as z:
        f = pd.read_csv(z.open("Inputs_FertilizersNutrient_E_Asia.csv"), encoding="latin-1", low_memory=False)
    f = f[(f.Area == "Saudi Arabia") & (f["Item Code"] == 3102) & (f["Element Code"] == 5157)]
    assert len(f) == 1 and f.Unit.item() == "t"
    n = pd.Series({y: float(f[f"Y{y}"].item()) for y in range(1999, 2012)})
    assert n.notna().all()
    return n


def leave_one_out(d, cols, kind, k):
    """Predict row k from all other rows. Its yield is also removed from the histories of later training rows."""
    te = add_history(d).loc[[k]]
    tr = add_history(d.drop(index=k))
    tr = tr[tr.harvest_year >= FIRST_TRAIN]
    s = tune(tr, cols, kind)
    m = make(kind, s["params"]).fit(tr[cols], tr.y - tr[s["anchor"]])
    return float(te[s["anchor"]].item() + s["shrink"] * m.predict(te[cols])[0])


def run_loo(d, weather, kinds):
    h = add_history(d)
    assert (h.index == d.index).all() and (h.region == d.region).all()
    rows = h[h.harvest_year >= FIRST_TRAIN]
    arms = {"year": ["harvest_year"], "year_soil": ["harvest_year", *SOIL], "full": ["harvest_year", *SOIL, *weather]}
    jobs = [(k, a, i) for k in kinds for a in arms for i in rows.index]
    p = Parallel(n_jobs=10)(delayed(leave_one_out)(d, arms[a], k, i) for k, a, i in jobs)
    out = rows[["region", "harvest_year", "y", *BASELINES]].copy()
    for (k, a, i), v in zip(jobs, p):
        out.loc[i, f"{k}_{a}"] = v
    assert len(out) == 121 and out.notna().all().all()
    return out, pd.DataFrame({c: metrics(out.y, out[c]) for c in out.columns[3:]}).T


def self_check():
    d, weather = load()
    d = synthetic(d, weather, 0.5, np.random.default_rng(0))
    cols = ["harvest_year", *SOIL, *weather]
    k = d.index[(d.region == "Qassim") & (d.harvest_year == 2005)][0]
    changed = d.copy()
    changed.loc[k, "y"] += 100  # the held-out yield must not change its own prediction
    assert np.isclose(leave_one_out(d, cols, "ridge", k), leave_one_out(changed, cols, "ridge", k))
    a, b = without_jumps(d, False), without_jumps(d, True)
    assert not is_jump(a).any() and not is_jump(b).any()
    y = d.set_index(["region", "harvest_year"]).y
    last = lambda h: h.set_index(["region", "harvest_year"]).last1["Tabuk", 2006]
    assert np.isclose(last(a), y["Tabuk", 2004]) and np.isclose(last(b), y["Tabuk", 2005])
    for h in (a, b):
        assert h.harvest_year.isin(TESTS).sum() == 55 and h[h.harvest_year >= FIRST_TRAIN].notna().all().all()
    print("self-check passed")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--synthetic", action="store_true")
    a.add_argument("--real", action="store_true")
    a = a.parse_args()
    self_check()
    if not (a.synthetic or a.real):
        return
    d, weather = load()
    if a.real:
        y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
        d = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
        kinds = tuple(GRID)
    else:
        d, kinds = synthetic(d, weather, 0.5, np.random.default_rng(0)), ("ridge",)
    assert len(d) == 143
    runs = {"nojumps": (without_jumps(d, False), weather),
            "nojumps_keep_history": (without_jumps(d, True), weather),
            "nitrogen": (d.assign(nitrogen_t=d.harvest_year.map(nitrogen())), [*weather, "nitrogen_t"])}
    done = Parallel(n_jobs=3)(delayed(evaluate)(x, w, kinds) for x, w in runs.values())
    loo, loo_metrics = run_loo(d, weather, kinds)
    if not a.real:
        print(loo_metrics)
        return
    out = HERE / "results"
    for name, (h, preds, used, m, rules) in zip(runs, done):
        pd.DataFrame(m).T.to_csv(out / f"metrics_{name}.csv", float_format="%.6g")
        test = h[h.harvest_year.isin(TESTS)]
        pd.concat([test[["region", "harvest_year", "y", *BASELINES]], *[p.rename("_".join(k)) for k, p in preds.items()]], axis=1) \
            .to_csv(out / f"predictions_{name}.csv", index=False, float_format="%.8g")
        (out / f"rules_{name}.json").write_text(json.dumps(
            {"rules": rules, "settings": {"_".join(k): v for k, v in used.items()}}, indent=1, default=float))
    loo.to_csv(out / "predictions_loo.csv", index=False, float_format="%.8g")
    loo_metrics.to_csv(out / "metrics_loo.csv", float_format="%.6g")


if __name__ == "__main__":
    main()
