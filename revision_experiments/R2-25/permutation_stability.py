"""R2-25, R1-41, R3-04g: is the instability of date palm rankings specific to SHAP? Permutation importance of the same models.

For the real yields and 19 shuffled sets (anchor fixed to last year's yield, as in the common-anchor comparison), models are tuned once per
set, then refitted on the same 30 resampled-region draws as the SHAP refits. For every refit and test year the importance of a factor is
the rise in squared error on the 11 test rows when that factor is permuted among the rows (5 permutations), pooled over the five test years.
Overlap = Jaccard index of the five leading factors (year excluded) between all pairs of refits.

  .venv/Scripts/python.exe revision_experiments/R2-25/permutation_stability.py [--jobs 4]
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import models
from explain import MAIN, shuffled
from models import HERE, SOIL, FIRST_TRAIN, TESTS, add_history, load, make, rolling
from thresholds import region_draws
OUT = Path(__file__).resolve().parent
FREE = models.ANCHORS
REP = 5

def settings(d, cols, kind):
    models.ANCHORS = ("last1",)
    try:
        return rolling(d, cols, kind)[1]
    finally:
        models.ANCHORS = FREE

def perm_importance(d, cols, kind, s, regions, seed):
    rng = np.random.default_rng(seed)
    se_base, se_perm = 0.0, np.zeros(len(cols)); n = 0
    for t in TESTS:
        tr, te = d[d.harvest_year.between(FIRST_TRAIN, t - 1)], d[d.harvest_year == t]
        st = s[t]
        f = tr if regions is None else pd.concat([tr[tr.region == r] for r in regions])
        m = make(kind, st["params"]).fit(f[cols].to_numpy(), f.y - f[st["anchor"]])
        T = te[cols].to_numpy(float); anchor = te[st["anchor"]].to_numpy(); y = te.y.to_numpy()
        pred = lambda M: anchor + st["shrink"] * m.predict(M)
        se_base += ((y - pred(T)) ** 2).sum()
        for j in range(len(cols)):
            M = np.vstack([np.where(np.arange(len(cols)) == j, T[rng.permutation(len(T))], T) for _ in range(REP)])
            P = np.tile(anchor, REP) + st["shrink"] * m.predict(M)
            se_perm[j] += ((np.tile(y, REP) - P) ** 2).sum() / REP
        n += len(te)
    return (se_perm - se_base) / n

def jaccard_top5(imp_rows):
    top = [set(np.argsort(-i[1:], kind="stable")[:5]) for i in imp_rows]
    return float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(top, 2)]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    cols = ["harvest_year", *SOIL, *weather]
    raw = {"data": x, **{f"shuffled{i:02d}": shuffled(x, np.random.default_rng([7, i])) for i in range(19)}}
    sets = {n: add_history(v) for n, v in raw.items()}; draws = region_draws(x, 30)
    keys = [(n, k) for n in sets for k in MAIN]
    with Parallel(n_jobs=a.jobs) as run:
        chosen = dict(zip(keys, run(delayed(settings)(sets[n], cols, k) for n, k in keys)))
        jobs = [(n, k, i) for n, k in keys for i in range(31)]
        res = run(delayed(perm_importance)(sets[n], cols, k, chosen[n, k], None if i == 0 else draws[i - 1], 1000 + i) for n, k, i in jobs)
    rows, store = [], {}
    for n, k in keys:
        imp = np.array([r for j, r in zip(jobs, res) if j[:2] == (n, k)]); store[f"{n}|{k}"] = imp
        rows.append({"set": n, "model": k, "overlap_top5": jaccard_top5(imp[1:]), "full_fit_top5": [cols[j + 1] for j in np.argsort(-imp[0][1:])[:5]]})
    np.savez_compressed(OUT / "perm_importance.npz", factors=np.array(cols), **store)
    t = pd.DataFrame(rows); t.to_csv(OUT / "permutation_overlap.csv", index=False)
    for k in MAIN:
        q = t[t.model == k]; real = float(q[q.set == "data"].overlap_top5.iloc[0]); sh = q[q.set != "data"].overlap_top5
        print(k, "real", round(real, 3), "shuffled median", round(sh.median(), 3), "range", round(sh.min(), 3), round(sh.max(), 3), "shuffled >= real:", int((sh >= real).sum()), "of", len(sh))
