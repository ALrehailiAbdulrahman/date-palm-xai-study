"""R1-06, R1-07, R2-02, R1-40d: Study 1 variants on the 39 external panels. Post hoc, not part of the frozen protocol.

For every panel and test season (same folds, rows and frozen learner settings as run_external.py):
  baselines: long-run mean, recent-five mean, linear trend, history ensemble (as in the paper), persistence (last year's yield),
             the baseline chosen on the three seasons before the test season (training-selected, with and without persistence)
  models:    time-only, weather-soil and full model with anchor in {long-run mean (frozen), linear trend, history ensemble}
             and correction multiplier k in {0.5 (frozen), 1.0, tuned on the last training season from {0.25, 0.5, 0.75, 1}}
Fits nothing on test rows. Output: preds/<crop>_<CC>.csv.

  .venv/Scripts/python.exe revision_experiments/R1-06/run_variants.py --jobs 5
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

OUT = Path(__file__).resolve().parent / "preds"
KGRID = (0.25, 0.5, 0.75, 1.0)
ANCHORS = ("historical_mean", "linear_trend", "hist3")
BASE3 = study.BASELINES


def anchor_vec(stats, frame, kind):
    if kind == "hist3":
        return np.mean([study.history_predict(stats, frame, b) for b in BASE3], axis=0)
    return study.history_predict(stats, frame, kind)


def fit_anchor(history, climate, recipe, inputs, columns, anchor):
    state, stats = study.fit_transform_state(climate), study.fit_history(history)
    extra = enr.fit_extra_imputer(history, columns)
    x = pd.concat([study.transform_frame(history, state, recipe["weather_representation"], inputs), enr.extra_transform(history, extra)], axis=1)
    est = study.make_estimator(recipe)
    est.fit(x, history.yield_t_ha.to_numpy() - anchor_vec(stats, history, anchor))
    return {"transformer": state, "history": stats, "extra_imputer": extra, "estimator": est, "inputs": inputs, "feature_names": list(x.columns)}


def correction(fit, rows, recipe):
    return np.asarray(fit["estimator"].predict(ext.design(rows, fit, recipe)))


def last_year(history, rows):
    prev = history.set_index(["adm_id", "harvest_year"]).yield_t_ha
    return np.array([prev.get((a, y - 1), np.nan) for a, y in zip(rows.adm_id, rows.harvest_year)])


def baseline_errors(history, year):
    """Squared errors of the baselines for one earlier season, using only the seasons before it."""
    h, rows = history[history.harvest_year < year], history[history.harvest_year == year]
    rows = rows[rows.adm_id.isin(h.adm_id.unique())]
    if rows.empty:
        return None
    stats = study.fit_history(h)
    pred = {b: study.history_predict(stats, rows, b) for b in BASE3}
    pred["persistence"] = last_year(history, rows)
    ok = np.isfinite(pred["persistence"])
    return {b: (v[ok] - rows.yield_t_ha.to_numpy()[ok]) ** 2 for b, v in pred.items()}


def training_selected(history, year, with_persistence):
    cands = [*BASE3, "persistence"] if with_persistence else list(BASE3)
    errs = [e for e in (baseline_errors(history, y) for y in sorted(history.harvest_year.unique())[-3:]) if e]
    if not errs:
        return "historical_mean"
    return min(cands, key=lambda b: np.concatenate([e[b] for e in errs]).mean())


def run_panel(crop, cc):
    path = OUT / f"{crop}_{cc}.csv"
    if path.exists():
        return f"{crop}_{cc}: kept"
    t0 = time.time()
    recipe, mult = ext.frozen_recipe()
    frame, _ = ext.load_panel(crop, cc, 0)
    folds = ext.make_folds(frame)
    ok, _ = ext.inclusion(folds)
    assert ok
    parts = []
    for year, (history, test, climate, _) in folds:
        stats = study.fit_history(history)
        out = test[["adm_id", "harvest_year", "yield_t_ha"]].copy()
        for b in BASE3:
            out[b] = study.history_predict(stats, test, b)
        out["hist3"] = out[list(BASE3)].mean(axis=1)
        out["persistence"] = last_year(history, test)
        for tag, flag in (("trainsel3", False), ("trainsel4", True)):
            pick = training_selected(history, year, flag)
            out[tag] = out["persistence"] if pick == "persistence" else out[pick]
            out[tag + "_choice"] = pick
        last = history.harvest_year.max()
        hv, cv = history[history.harvest_year < last], climate[climate.harvest_year < last]
        tv = history[(history.harvest_year == last) & history.adm_id.isin(hv.adm_id.unique())]
        for anchor in ANCHORS:
            for arm, (inputs, columns) in ext.ARMS.items():
                fit = fit_anchor(history, climate, recipe, inputs, columns, anchor)
                base_t, corr_t = anchor_vec(fit["history"], test, anchor), correction(fit, test, recipe)
                if len(tv) >= 10:  # k tuned on the last training season, with models fitted to the seasons before it
                    fv = fit_anchor(hv, cv, recipe, inputs, columns, anchor)
                    err = {k: np.sqrt(np.mean((tv.yield_t_ha.to_numpy() - anchor_vec(fv["history"], tv, anchor) - k * correction(fv, tv, recipe)) ** 2)) for k in KGRID}
                    kt = min(err, key=err.get)
                else:
                    kt = mult
                stem = f"{arm}__{anchor}"
                out[f"{stem}__k0.5"], out[f"{stem}__k1"], out[f"{stem}__ktuned"] = base_t + 0.5 * corr_t, base_t + corr_t, base_t + kt * corr_t
                out[f"{stem}__kchosen"] = kt
        parts.append(out)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False, float_format="%.9g")
    return f"{crop}_{cc}: done in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=5)
    a.add_argument("--only", nargs="*")
    a = a.parse_args()
    OUT.mkdir(exist_ok=True)
    status = json.loads((ext.RESULTS / "panel_status.json").read_text(encoding="utf-8"))
    panels = sorted(tuple(s["panel"].split("_")) for s in status if s["status"] == "ok" and "_shift" not in s["panel"])
    if a.only:
        panels = [tuple(p.split(":")) for p in a.only]
    print(len(panels), "panels", flush=True)
    # big panels first so that the long jobs do not end up last
    sizes = {p: next(s["test_rows"] for s in status if s["panel"] == "_".join(p)) for p in panels} if not a.only else {p: 0 for p in panels}
    order = sorted(panels, key=lambda p: -sizes[p])
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for f in as_completed([pool.submit(run_panel, *p) for p in order]):
            print(f.result(), flush=True)
