"""R1-02, R1-03, R2-04, R2-05, R2-14: SHAP refits for real, shuffled (39) and known-driver (19 at 60%, 19 at 90%) date palm yields.

Stores, per anchor rule, set and model, the importance (t/ha) and the direction of every factor for the model fitted to all
regions (row 0) and for 30 refits on resampled regions (rows 1-30). The decision rules are applied in analyse_stability.py.
Same sets, seeds, tuning and refits as date_palm_study/common_anchor.py (the first 19 shuffled sets and the known-driver sets
at 60% are identical to those of that script).

  .venv/Scripts/python.exe revision_experiments/R1-02/run_stability_refits.py last1|free [--jobs 6] [--subsample]
--subsample: milder perturbation for R2-14: 9 of 11 regions drawn without replacement instead of a bootstrap of 11.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import models
from explain import MAIN, direction, explain, importance, shuffled
from models import HERE, SOIL, add_history, load, rolling, synthetic
from thresholds import region_draws

OUT = Path(__file__).resolve().parent
FREE = models.ANCHORS


def settings(d, cols, kind, anchors):
    models.ANCHORS = anchors
    try:
        return rolling(d, cols, kind)[1]
    finally:
        models.ANCHORS = FREE


def one(d, cols, kind, s, regions):
    r = explain(d, cols, kind, s, regions, ())
    return importance(r["shap"]), direction(r["shap"], r["dist"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("anchor", choices=["last1", "free"])
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--subsample", action="store_true")
    a = a.parse_args()
    anchors = FREE if a.anchor == "free" else ("last1",)
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    cols = ["harvest_year", *SOIL, *weather]
    n_shuf = 39
    raw = {"data": x, **{f"shuffled{i:02d}": shuffled(x, np.random.default_rng([7, i])) for i in range(n_shuf)}}
    if not a.subsample:
        raw |= {f"known60_{i:02d}": synthetic(d, weather, 0.6, np.random.default_rng([13, i, 60])) for i in range(19)}
        raw |= {f"known90_{i:02d}": synthetic(d, weather, 0.9, np.random.default_rng([13, i, 90])) for i in range(19)}
    else:
        raw = {k: v for k, v in raw.items() if k == "data" or int(k[-2:]) < 19}
    sets = {n: add_history(v) for n, v in raw.items()}
    if a.subsample:
        names = x.region.unique()
        draws = [np.random.default_rng([21, i]).choice(names, 9, replace=False) for i in range(30)]
    else:
        draws = region_draws(x, 30)
    keys = [(n, k) for n in sets for k in MAIN]
    t0 = time.time()
    with Parallel(n_jobs=a.jobs) as run:
        chosen = dict(zip(keys, run(delayed(settings)(sets[n], cols, k, anchors) for n, k in keys)))
        print("tuned", len(keys), "fits in", round(time.time() - t0), "s", flush=True)
        jobs = [(n, k, r) for n, k in keys for r in [None, *draws]]
        res = run(delayed(one)(sets[n], cols, k, chosen[n, k], r) for n, k, r in jobs)
    out = {}
    for q in keys:
        v = [r for j, r in zip(jobs, res) if j[:2] == q]
        out[f"{q[0]}|{q[1]}|imp"] = np.array([i for i, _ in v])
        out[f"{q[0]}|{q[1]}|dir"] = np.array([s for _, s in v])
        out[f"{q[0]}|{q[1]}|anchors"] = np.array([chosen[q][t]["anchor"] for t in models.TESTS])
    name = f"refits_{a.anchor}{'_subsample' if a.subsample else ''}.npz"
    np.savez_compressed(OUT / name, factors=np.array(cols), **out)
    print("saved", name, "in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
