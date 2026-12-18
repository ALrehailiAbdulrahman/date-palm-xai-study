"""R1-01, R2-03, ED-02, R1-08, R1-40b: power of three date palm designs, and the climate-skill rule with and without the year-only control.

Designs, all with last year's yield as the anchor (the anchor all main models chose in the real test):
  levels   climate of the harvest year as input (the planned design)
  diff     change in climate from the year before as input (exploratory design of round 1)
  lag      climate of the harvest year and of the year before as input (new, post hoc; contains the change as a linear combination)
Rule v1: the paper's rule (beats the four baselines and the year-and-soil control).
Rule v2: v1 and also beats the year-only control (Check 2 of the paper).
Generated yields use the seeds of date_palm_study/common_anchor.py, so levels and diff with v1 must repeat results/anchor_power.csv.

  .venv/Scripts/python.exe revision_experiments/R1-01/power_designs.py [--jobs 6] [--quick]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import models
from common_anchor import differences, scores
from detectable_effect import with_effect
from explain import MAIN
from models import HERE, SOIL, load, skill, synthetic
OUT = Path(__file__).resolve().parent


def lagged(d, weather):
    w = pd.read_csv(HERE / "weather_anomalies.csv").sort_values(["region", "harvest_year"])
    assert (w.groupby("region").harvest_year.diff().dropna() == 1).all()
    lag = w.copy(); lag[weather] = w.groupby("region")[weather].shift(1)
    lag = lag.rename(columns={c: "L_" + c for c in weather}); lag["harvest_year"] += 0
    z = d.merge(lag[["region", "harvest_year", *["L_" + c for c in weather]]], on=["region", "harvest_year"], validate="1:1")
    assert z[["L_" + c for c in weather]].notna().all().all() and len(z) == len(d)
    return z, weather + ["L_" + c for c in weather]


def design(g, weather, name):
    if name == "levels":
        return g, weather
    if name == "diff":
        return differences(g, weather), weather
    return lagged(g, weather)


def run(g, weather, name, kinds=MAIN):
    q, cols = design(g, weather, name)
    d, preds, used, out, rules = scores(q, cols, kinds, ("last1",))
    res = {}
    for k in kinds:
        v1 = rules[k]["weather_skill"]
        v2 = v1 and skill(d, preds[k, "full"], {"year": preds[k, "year"]})[0]
        res[k] = (v1, v2)
    return res, out


def one_generated(d, weather, share, i, name):
    g = synthetic(d, weather, share, np.random.default_rng([i, int(share * 100)]))
    r, _ = run(g, weather, name)
    return {"kind": "generated", "size": share, "design": name, "run": i, **{f"{k}_v{v+1}": r[k][v] for k in MAIN for v in (0, 1)},
            "either_v1": any(r[k][0] for k in MAIN), "either_v2": any(r[k][1] for k in MAIN)}


def one_effect(x, weather, size, i, name):
    g = with_effect(x, weather, size, np.random.default_rng([31, i]))
    r, _ = run(g, weather, name)
    return {"kind": "added_effect", "size": size, "design": name, "run": i, **{f"{k}_v{v+1}": r[k][v] for k in MAIN for v in (0, 1)},
            "either_v1": any(r[k][0] for k in MAIN), "either_v2": any(r[k][1] for k in MAIN)}


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--jobs", type=int, default=6); a.add_argument("--quick", action="store_true"); a = a.parse_args()
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    n = 2 if a.quick else 24
    # real yields, all four models, every design
    real = []
    for name in (() if (OUT / "real_yields_designs.csv").exists() else ("levels", "diff", "lag")):  # the real-yield run is deterministic and was saved by an earlier start
        r, out = run(x, weather, name, ("rf", "xgb", "ridge", "svr"))
        for k, v in out.items():
            if k.endswith(("_full", "_year", "_year_soil")) or k.startswith("baseline"):
                real.append({"design": name, "method": k, "rmse": v["rmse"], **({"v1": r[k[:-5]][0], "v2": r[k[:-5]][1]} if k.endswith("_full") else {})})
        print(name, "real done", flush=True)
    if real:
        pd.DataFrame(real).to_csv(OUT / "real_yields_designs.csv", index=False, float_format="%.5g")
    jobs = [delayed(one_generated)(d, weather, s, i, nm) for s in (0.0, 0.6, 0.9) for i in range(12 if (s == 0.0 and not a.quick) else n) for nm in ("levels", "diff", "lag")]
    jobs += [delayed(one_effect)(x, weather, s, i, nm) for s in (0.25, 0.5, 1.0, 1.5) for i in range(n) for nm in ("levels", "diff", "lag")]
    res = pd.DataFrame(Parallel(n_jobs=a.jobs, verbose=5)(jobs))
    res.to_csv(OUT / "power_runs.csv", index=False)
    t = res.groupby(["kind", "size", "design"])[["rf_v1", "ridge_v1", "either_v1", "rf_v2", "ridge_v2", "either_v2"]].mean()
    t["runs"] = res.groupby(["kind", "size", "design"]).size()
    t.to_csv(OUT / "power_table.csv", float_format="%.3f"); print(t)
