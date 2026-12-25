"""X2: equivalence (TOST) and non-inferiority tests for the Study 1 pooled comparisons. Post hoc; margins in MARGINS.md.

Reuses the panel effects and estimators of R1-05 (s1_lib.py). Needs revision_experiments/R1-06/preds.
  .venv/Scripts/python.exe revision_experiments/X2_equivalence/equivalence.py
Writes equivalence_table.csv and equivalence_summary.json next to this file.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "revision_experiments/R1-05"))
import s1_lib as L

DELTAS = (0.05, 0.03)  # fixed in MARGINS.md before running
EXT = ROOT / "rerun_39_panels/research/external20261007/results"
PRED = ROOT / "revision_experiments/R1-06/preds"
status = json.loads((EXT / "panel_status.json").read_text(encoding="utf-8"))
info = {s["panel"]: s for s in status if s["status"] == "ok" and "_shift" not in s["panel"]}
panels = sorted(info)
assert len(panels) == 39, len(panels)

data = {}
for p in panels:  # same construction as R1-05/analyze_s1.py
    v = pd.read_csv(PRED / f"{p}.csv", dtype={"adm_id": str})
    s = pd.read_csv(EXT / "predictions" / f"{p}.csv", dtype={"adm_id": str})
    m = v.merge(s[["adm_id", "harvest_year", "time", "orig", "enriched", "enriched_h3"]], on=["adm_id", "harvest_year"], validate="1:1")
    assert len(m) == len(s) == len(v)
    best = min(("historical_mean", "recent5_mean", "linear_trend"), key=lambda c: ((m[c] - m.yield_t_ha) ** 2).mean())
    m["best3"] = m[best]
    p4 = ("historical_mean", "recent5_mean", "linear_trend", "persistence")
    ok = np.isfinite(m.persistence)
    best4 = min(p4, key=lambda c: ((m.loc[ok, c] - m.loc[ok, "yield_t_ha"]) ** 2).mean())
    m["best4"] = m[best4]
    data[p] = m

COMPARISONS = [
    ("H2: full vs best history baseline, hindsight", "enriched", "best3"),
    ("Full vs history baseline chosen on training seasons", "enriched", "trainsel3"),
    ("Full vs baseline chosen on training seasons, incl. persistence", "enriched", "trainsel4"),
    ("Full vs persistence", "enriched", "persistence"),
    ("H1b: full vs time-only control", "enriched", "time"),
]


def effects(model, ref):
    rows = []
    for p in panels:
        th, se, _, n = L.panel_effect(data[p], model, ref)
        rows.append({"panel": p, "country": info[p]["country"], "effect": th, "se": se, "n": n})
    return pd.DataFrame(rows)


def ci90(t):
    """90% intervals (log RMSE ratio) by estimator. Same estimators as R1-05 with the 95% quantile of the same reference law."""
    y, se, c = t.effect.to_numpy(), t.se.to_numpy(), t.country
    out = {}
    r = L.dl(y, se); out["RE (DerSimonian-Laird)"] = (r["mu"], r["mu"] - 1.645 * r["se"], r["mu"] + 1.645 * r["se"])
    mu, lo, hi = L.est_country_rve(y, se, c); C = c.nunique()
    f = stats.t.ppf(0.95, C - 1) / stats.t.ppf(0.975, C - 1)
    out["RE, country-clustered (primary)"] = (mu, mu - f * (mu - lo), mu + f * (hi - mu))
    mu, lo, hi, _ = L.est_threelevel(y, se, c)
    out["Three-level (panel in country)"] = (mu, mu - f * (mu - lo), mu + f * (hi - mu))
    rng = np.random.default_rng(42); cs = np.unique(c.to_numpy()); idx = {g: np.where(c.to_numpy() == g)[0] for g in cs}; bs = []
    for _ in range(2000):
        pick = np.concatenate([idx[g] for g in rng.choice(cs, len(cs))]); bs.append(L.dl(y[pick], se[pick])["mu"])
    out["Country bootstrap"] = (L.dl(y, se)["mu"], *np.percentile(bs, [5, 95]))
    return out


def verdict(lo, hi, d):
    up, dn = np.log(1 + d), np.log(1 / (1 + d))
    if lo > dn and hi < up: return "equivalent"
    if lo > up: return "inferior (model worse)"
    if hi < dn: return "superior (model better)"
    return "inconclusive"


pct = lambda v: 100 * (np.exp(v) - 1)
rows = []
# added after MARGINS.md was written, same margins: effects stored by the rerun (not recomputed here)
E8 = pd.read_csv(ROOT / "rerun_39_panels/research/robustness20261008/results/checks/e8_panel_log_ratios.csv")
ts = E8[E8.comparison == "enriched vs time_soil"].rename(columns={"log_ratio": "effect", "se_year_jackknife": "se"})
assert len(ts) == 39
_a, _b, _c = L.pct(*L.est_dl(ts.effect, ts.se)); assert abs(_a - 1.1) < 0.06 and abs(_b + 1.5) < 0.06 and abs(_c - 3.7) < 0.06, (_a, _b, _c)
tables = [(name, effects(m, r)) for name, m, r in COMPARISONS] + [("Full vs time-and-soil control", ts[["panel_dummy" if False else "country", "effect", "se"]].reset_index(drop=True))]
for name, t in tables:
    for est, (mu, lo, hi) in ci90(t).items():
        row = {"comparison": name, "estimator": est, "panels": len(t), "effect_pct": pct(mu), "ci90_lo_pct": pct(lo), "ci90_hi_pct": pct(hi)}
        for d in DELTAS:
            row[f"verdict_{int(d*100)}pct"] = verdict(lo, hi, d)
            row[f"non_inferior_{int(d*100)}pct"] = bool(hi < np.log(1 + d))
        rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(OUT / "equivalence_table.csv", index=False, float_format="%.6g")  # full precision: the paper rounds once
prim = res[res.estimator == "RE, country-clustered (primary)"]
print(prim.drop(columns="estimator").to_string(index=False))
print("\nAll estimators:"); print(res[["comparison", "estimator", "effect_pct", "ci90_lo_pct", "ci90_hi_pct", "verdict_5pct", "verdict_3pct"]].to_string(index=False))
summary = {"deltas": DELTAS, "primary": prim.drop(columns="estimator").to_dict("records"),
           "agreement_across_estimators_5pct": {n: sorted(set(g.verdict_5pct)) for n, g in res.groupby("comparison")}}
(OUT / "equivalence_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")

# self-check: the 95% DL interval must reproduce Table 2 / SS23 (H2 hindsight +5.6, +2.2 to +9.1)
t = effects("enriched", "best3"); mu, lo, hi = L.est_dl(t.effect, t.se); a, b, c_ = L.pct(mu, lo, hi)
assert abs(a - 5.6) < 0.06 and abs(b - 2.2) < 0.06 and abs(c_ - 9.1) < 0.06, (a, b, c_)
print("\nself-check ok: H2 RE reproduces +5.6 (+2.2 to +9.1)")
