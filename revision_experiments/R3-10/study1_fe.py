"""R3-10, R2-24, ED-09 (experiment 6): panel fixed-effects regression comparator for Study 1 (39 panels).

For every panel and external test season (same folds, rows and training data as the frozen model, nothing fitted on test rows):
  fe_trend          yield = region fixed effect + common linear trend (years since 2004, as the time input of the paper)
  fe_trend_weather  the same plus the weather anomalies of the model (county-standardized, as in the frozen specification), ridge penalty chosen by
                    leave-one-out inside the training rows (RidgeCV on the within-region data; the weather inputs only, no satellite or soil input)
Test rows of regions without training history are dropped, as for the history baselines. Fixed effects are removed by region means, so panels
with thousands of regions stay cheap.
Comparison with the frozen full model and with the history baselines uses the paper's estimator (log RMSE ratio per panel, jackknife over seasons,
DerSimonian-Laird random effects), see revision_experiments/R1-05/s1_lib.py and analyze_s1.py.

  .venv/Scripts/python.exe revision_experiments/R3-10/study1_fe.py --jobs 5
Writes fe_preds/<panel>.csv and study1_fe_effects.csv here.
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rerun_39_panels"))
sys.path.insert(0, str(ROOT / "revision_experiments/R1-05"))
from research import study
from research.external20261007 import run_external as ext
import s1_lib as L

OUT = Path(__file__).resolve().parent
EXT = ROOT / "rerun_39_panels/research/external20261007/results"
PRED = ROOT / "revision_experiments/R1-06/preds"


def within(x, groups):
    m = x.groupby(groups.to_numpy()).transform("mean")
    return x - m, m


def fit_predict(history, test, climate, recipe):
    state = study.fit_transform_state(climate)
    xh = study.transform_frame(history, state, recipe["weather_representation"], "time_weather")
    xt = study.transform_frame(test, state, recipe["weather_representation"], "time_weather")
    weather = [c for c in xh.columns if c != "time_year"]
    xh[weather], xt[weather] = xh[weather].fillna(0.0), xt[weather].fillna(0.0)
    g = history.adm_id.reset_index(drop=True); xh = xh.reset_index(drop=True)
    y = pd.Series(history.yield_t_ha.to_numpy())
    yd, ym = within(y, g)
    xd, xm = within(xh, g)
    seen = test.adm_id.isin(set(history.adm_id)).to_numpy()
    k = pd.Series(history.adm_id.to_numpy())
    ymean, xmean = y.groupby(k).mean(), xh.groupby(k.to_numpy()).mean()
    ids = test.adm_id.to_numpy()
    out = {}
    for name, cols in (("fe_trend", ["time_year"]), ("fe_trend_weather", ["time_year", *weather])):
        if name == "fe_trend":
            b = float((xd.time_year * yd).sum() / (xd.time_year ** 2).sum()); coef = np.array([b])
        else:
            sd = xd[cols].std(ddof=0).replace(0, 1.0)
            r = RidgeCV(alphas=(0.1, 1, 10, 100, 1000), fit_intercept=False).fit(xd[cols] / sd, yd)
            coef = r.coef_ / sd.to_numpy()
        pred = np.full(len(test), np.nan)
        xt_c = xt[cols].reset_index(drop=True)
        mu_x = xmean.reindex(ids)[cols].to_numpy()
        mu_y = ymean.reindex(ids).to_numpy()
        pred[seen] = (mu_y + (xt_c.to_numpy() - mu_x) @ coef)[seen]
        out[name] = pred
    return out


def run_panel(crop, cc):
    path = OUT / "fe_preds" / f"{crop}_{cc}.csv"
    if path.exists():
        return f"{crop}_{cc}: kept"
    recipe, _ = ext.frozen_recipe()
    frame, _ = ext.load_panel(crop, cc, 0)
    parts = []
    for year, (history, test, climate, _) in ext.make_folds(frame):
        o = test[["adm_id", "harvest_year"]].copy().reset_index(drop=True)
        for k, v in fit_predict(history, test, climate, recipe).items():
            o[k] = v
        parts.append(o)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False, float_format="%.9g")
    return f"{crop}_{cc}: done"


def analyse():
    status = json.loads((EXT / "panel_status.json").read_text(encoding="utf-8"))
    info = {s["panel"]: s for s in status if s["status"] == "ok" and "_shift" not in s["panel"]}
    panels = sorted(info); assert len(panels) == 39
    tier1 = {p for p in panels if p.startswith("wheat") and info[p]["tier"] == "tier1"}
    data = {}
    for p in panels:
        v = pd.read_csv(PRED / f"{p}.csv", dtype={"adm_id": str})
        s = pd.read_csv(EXT / "predictions" / f"{p}.csv", dtype={"adm_id": str})
        f = pd.read_csv(OUT / "fe_preds" / f"{p}.csv", dtype={"adm_id": str})
        m = v.merge(s[["adm_id", "harvest_year", "time", "orig", "enriched"]], on=["adm_id", "harvest_year"], validate="1:1").merge(f, on=["adm_id", "harvest_year"], validate="1:1")
        assert len(m) == len(v)
        best = min(("historical_mean", "recent5_mean", "linear_trend"), key=lambda c: ((m[c] - m.yield_t_ha) ** 2).mean())
        m["best3"] = m[best]
        data[p] = m
    rows = []
    for label, a, b in (("FE + trend vs. best history baseline (hindsight)", "fe_trend", "best3"), ("FE + trend + weather vs. best history baseline (hindsight)", "fe_trend_weather", "best3"),
                        ("FE + trend + weather vs. FE + trend", "fe_trend_weather", "fe_trend"), ("Frozen full model vs. FE + trend", "enriched", "fe_trend"),
                        ("Frozen full model vs. FE + trend + weather", "enriched", "fe_trend_weather"), ("FE + trend vs. time-only control", "fe_trend", "time"),
                        ("FE + trend vs. linear trend of each region", "fe_trend", "linear_trend")):
        eff = []
        for p in panels:
            th, se, ps, n = L.panel_effect(data[p], a, b)
            eff.append({"panel": p, "effect": th, "se": se, "n": n})
        t = pd.DataFrame(eff)
        mu, lo, hi = L.pct(*L.est_dl(t.effect, t.se))
        rows.append({"comparison": label, "panels": len(t), "wins": int((t.effect < 0).sum()), "wins_tier1_wheat": int((t[t.panel.isin(tier1)].effect < 0).sum()), "rmse_change_pct": mu, "lo": lo, "hi": hi})
        print(label, f"{mu:+.1f} ({lo:+.1f} to {hi:+.1f})", "wins", int((t.effect < 0).sum()), "/", len(t), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "study1_fe_effects.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--jobs", type=int, default=5); a.add_argument("--analyse-only", action="store_true"); a = a.parse_args()
    (OUT / "fe_preds").mkdir(exist_ok=True)
    if not a.analyse_only:
        status = json.loads((EXT / "panel_status.json").read_text(encoding="utf-8"))
        panels = sorted(tuple(s["panel"].split("_")) for s in status if s["status"] == "ok" and "_shift" not in s["panel"])
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for f in as_completed([pool.submit(run_panel, *p) for p in panels]):
                print(f.result(), flush=True)
    analyse()
