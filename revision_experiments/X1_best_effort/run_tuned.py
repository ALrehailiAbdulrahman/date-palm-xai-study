"""X1: best-effort tuned arm for Study 1 (specification in SPEC.md, frozen before the run). Post hoc, exploratory.

For every panel and test season (same folds and test rows as run_external.py) the arm chooses, on the three last training
seasons only (rolling origin), among 39 candidates: anchor {hist3, linear_trend, persistence} x (no correction | learner
{hgb_frozen, hgb_reg, ridge} x lag features {no, yes} x multiplier {0.5, 1}). The chosen candidate is refitted on the whole
training history and applied once to the test season. Nothing is fitted or selected on test rows.

  .venv/Scripts/python.exe revision_experiments/X1_best_effort/run_tuned.py --jobs 5            # the 39 panels
  .venv/Scripts/python.exe revision_experiments/X1_best_effort/run_tuned.py --debug wheat:DE    # debugging, development country only
Output: preds/<crop>_<CC>.csv (adm_id, harvest_year, yield_t_ha, tuned, tuned_choice, tuned_inner_rmse, tuned_inner_seasons).
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rerun_39_panels"))
import numpy as np
import pandas as pd
from research import study
from research.development20261006.model_extension import run_enriched as enr
from research.external20261007 import run_external as ext

HERE = Path(__file__).resolve().parent
CONTROL = os.environ.get("X1_ARM") == "control"  # tuned control arm: season year and lag features only (SPEC.md addendum)
OUT = HERE / ("preds_control" if CONTROL else "preds")
BASE3 = study.BASELINES
EXTRA = [] if CONTROL else ext.ARMS["enriched"][1]
INPUTS = "time" if CONTROL else ext.ARMS["enriched"][0]
ANCHORS = ("hist3", "linear_trend", "persistence")
LEARNERS = {
    "hgb_frozen": {"algorithm": "hgb", "params": {"max_iter": 200, "max_leaf_nodes": 15, "learning_rate": 0.05, "min_samples_leaf": 20, "l2_regularization": 10.0}, "seed": 42},
    "hgb_reg": {"algorithm": "hgb", "params": {"max_iter": 200, "max_leaf_nodes": 7, "learning_rate": 0.05, "min_samples_leaf": 50, "l2_regularization": 20.0}, "seed": 42},
    "ridge": {"algorithm": "ridge", "params": {"alpha": 100.0}, "seed": 42},
}
KS = (0.5, 1.0)
N_INNER, MIN_VAL_ROWS = 3, 10
LAG = ["lag1_dev", "lag2_dev"]


def lookup(history):
    return dict(zip(zip(history.adm_id, history.harvest_year), history.yield_t_ha))


def lagged(rows, lk, years):
    return np.array([lk.get((a, y - years), np.nan) for a, y in zip(rows.adm_id, rows.harvest_year)])


def context(history, climate, rows, recipe):
    """Everything that does not depend on anchor or learner, for fitting on `history` and predicting `rows`."""
    state, stats = study.fit_transform_state(climate), study.fit_history(history)
    extra, lk = enr.fit_extra_imputer(history, EXTRA), lookup(history)

    def design(frame):
        x = pd.concat([study.transform_frame(frame, state, recipe["weather_representation"], INPUTS), enr.extra_transform(frame, extra)], axis=1)
        mu = np.array([stats[a]["mean"] for a in frame.adm_id])
        for name, yrs in zip(LAG, (1, 2)):
            x[name] = np.nan_to_num(lagged(frame, lk, yrs) - mu, nan=0.0)
        return x

    def anchors(frame):
        b = {k: study.history_predict(stats, frame, k) for k in BASE3}
        hist3 = np.mean([b[k] for k in BASE3], axis=0)
        prev = lagged(frame, lk, 1)
        return {"hist3": hist3, "linear_trend": b["linear_trend"], "persistence": np.where(np.isfinite(prev), prev, hist3)}

    return {"X_h": design(history), "X_r": design(rows), "A_h": anchors(history), "A_r": anchors(rows), "y_h": history.yield_t_ha.to_numpy()}


def correction(ctx, anchor, learner, lag):
    cols = [c for c in ctx["X_h"].columns if lag or c not in LAG]
    est = study.make_estimator(LEARNERS[learner])
    est.fit(ctx["X_h"][cols], ctx["y_h"] - ctx["A_h"][anchor])
    return np.asarray(est.predict(ctx["X_r"][cols]))


def all_candidates(ctx):
    """prediction of every candidate on the rows of ctx, in the order used for ties."""
    out = {}
    for a in ANCHORS:
        out[(a, "none", 0, 0.0)] = ctx["A_r"][a]
        for learner in LEARNERS:
            for lag in (0, 1):
                corr = correction(ctx, a, learner, lag)
                for k in KS:
                    out[(a, learner, lag, k)] = ctx["A_r"][a] + k * corr
    return out


def choose(history, climate, recipe):
    """Selection on the last N_INNER seasons of the training history. Returns candidate key, inner RMSE, seasons used."""
    sq, used = None, 0
    for v in sorted(history.harvest_year.unique())[-N_INNER:]:
        hv, cv = history[history.harvest_year < v], climate[climate.harvest_year < v]
        if hv.empty:
            continue
        tv = history[(history.harvest_year == v) & history.adm_id.isin(hv.adm_id.unique())]
        if len(tv) < MIN_VAL_ROWS:
            continue
        preds = all_candidates(context(hv, cv, tv, recipe))
        e = {k: (p - tv.yield_t_ha.to_numpy()) ** 2 for k, p in preds.items()}
        sq = e if sq is None else {k: np.concatenate([sq[k], e[k]]) for k in sq}
        used += 1
    if sq is None:
        return ("hist3", "none", 0, 0.0), np.nan, 0
    score = {k: float(np.sqrt(v.mean())) for k, v in sq.items()}
    best = min(score, key=score.get)  # first minimum in insertion order
    return best, score[best], used


def predict_choice(history, climate, test, recipe, key):
    a, learner, lag, k = key
    ctx = context(history, climate, test, recipe)
    if learner == "none":
        return ctx["A_r"][a]
    return ctx["A_r"][a] + k * correction(ctx, a, learner, lag)


def run_panel(crop, cc, out_dir=OUT):
    path = out_dir / f"{crop}_{cc}.csv"
    if path.exists():
        return f"{crop}_{cc}: kept"
    t0 = time.time()
    recipe, _ = ext.frozen_recipe()
    frame, _ = ext.load_panel(crop, cc, 0)
    folds = ext.make_folds(frame)
    ok, _ = ext.inclusion(folds)
    assert ok
    parts = []
    for year, (history, test, climate, _) in folds:
        assert history.harvest_year.max() < year and test.harvest_year.eq(year).all()
        key, rmse, used = choose(history, climate, recipe)
        out = test[["adm_id", "harvest_year", "yield_t_ha"]].copy()
        out["tuned"] = predict_choice(history, climate, test, recipe, key)
        out["tuned_choice"] = "|".join(str(x) for x in key)
        out["tuned_inner_rmse"], out["tuned_inner_seasons"] = rmse, used
        assert np.isfinite(out.tuned).all()
        parts.append(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False, float_format="%.9g")
    return f"{crop}_{cc}: done in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=5)
    a.add_argument("--debug", help="crop:CC of the development country, written to preds_debug/")
    a = a.parse_args()
    if a.debug:
        crop, cc = a.debug.split(":")
        assert (crop, cc) == ("wheat", "DE"), "debugging is allowed on the development country only"
        print(run_panel(crop, cc, HERE / "preds_debug"), flush=True)
        sys.exit()
    OUT.mkdir(exist_ok=True)
    status = json.loads((ext.RESULTS / "panel_status.json").read_text(encoding="utf-8"))
    panels = sorted(tuple(s["panel"].split("_")) for s in status if s["status"] == "ok" and "_shift" not in s["panel"])
    assert len(panels) == 39, len(panels)
    sizes = {p: next(s["test_rows"] for s in status if s["panel"] == "_".join(p)) for p in panels}
    print(len(panels), "panels", flush=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for f in as_completed([pool.submit(run_panel, *p) for p in sorted(panels, key=lambda p: -sizes[p])]):
            print(f.result(), flush=True)
