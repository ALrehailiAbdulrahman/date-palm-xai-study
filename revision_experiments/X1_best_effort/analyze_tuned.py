"""X1 analysis: tuned arm against baselines and the frozen model over the 39 panels. Post hoc, exploratory; comparisons fixed in SPEC.md.

Needs preds/ from run_tuned.py. Reuses the estimators of R1-05 (s1_lib.py) and the equivalence rule of X2 (margins 5% and 3%).
  .venv/Scripts/python.exe revision_experiments/X1_best_effort/analyze_tuned.py
Writes tuned_vs_references.csv, tuned_by_crop.csv, tuned_choices.csv, tuned_bias.json, summary.json next to this file.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "revision_experiments/R1-05"))
import s1_lib as L

EXT = ROOT / "rerun_39_panels/research/external20261007/results"
PRED6 = ROOT / "revision_experiments/R1-06/preds"
status = json.loads((EXT / "panel_status.json").read_text(encoding="utf-8"))
info = {s["panel"]: s for s in status if s["status"] == "ok" and "_shift" not in s["panel"]}
panels = sorted(info)
assert len(panels) == 39 and all((HERE / "preds" / f"{p}.csv").exists() for p in panels), "run_tuned.py has not finished"
T1W = {p for p in panels if p.startswith("wheat") and info[p]["tier"] == "tier1"}
assert len(T1W) == 15

CTRL = HERE / "preds_control"  # tuned control arm without weather, soil or satellite inputs (SPEC.md addendum)
HAS_CTRL = all((CTRL / f"{p}.csv").exists() for p in panels)
data = {}
for p in panels:
    v = pd.read_csv(PRED6 / f"{p}.csv", dtype={"adm_id": str})
    s = pd.read_csv(EXT / "predictions" / f"{p}.csv", dtype={"adm_id": str})
    m = v.merge(s[["adm_id", "harvest_year", "time", "orig", "enriched"]], on=["adm_id", "harvest_year"], validate="1:1")
    t = pd.read_csv(HERE / "preds" / f"{p}.csv", dtype={"adm_id": str})
    m = m.merge(t[["adm_id", "harvest_year", "tuned", "tuned_choice"]], on=["adm_id", "harvest_year"], validate="1:1")
    assert len(m) == len(v) == len(t)
    if HAS_CTRL:
        c = pd.read_csv(CTRL / f"{p}.csv", dtype={"adm_id": str}).rename(columns={"tuned": "tuned_ctrl", "tuned_choice": "ctrl_choice"})
        m = m.merge(c[["adm_id", "harvest_year", "tuned_ctrl", "ctrl_choice"]], on=["adm_id", "harvest_year"], validate="1:1")
        assert len(m) == len(v)
    best = min(("historical_mean", "recent5_mean", "linear_trend"), key=lambda c: ((m[c] - m.yield_t_ha) ** 2).mean())
    m["best3"] = m[best]
    data[p] = m

pct = lambda v: 100 * (np.exp(v) - 1)


def effects(model, ref, subset=None):
    rows = []
    for p in (subset or panels):
        th, se, _, n = L.panel_effect(data[p], model, ref)
        rows.append({"panel": p, "crop": info[p]["crop"], "country": info[p]["country"], "t1w": p in T1W, "effect": th, "se": se, "n": n})
    return pd.DataFrame(rows)


def interval90(t):
    y, se, c = t.effect.to_numpy(), t.se.to_numpy(), t.country
    mu, lo, hi = L.est_country_rve(y, se, c); C = c.nunique(); f = stats.t.ppf(0.95, C - 1) / stats.t.ppf(0.975, C - 1)
    return mu - f * (mu - lo), mu + f * (hi - mu)


def verdict(lo, hi, d):
    up, dn = np.log(1 + d), np.log(1 / (1 + d))
    if lo > dn and hi < up: return "equivalent"
    if lo > up: return "inferior (tuned worse)"
    if hi < dn: return "superior (tuned better)"
    return "inconclusive"


def row(label, model, ref, subset=None):
    t = effects(model, ref, subset)
    w = int((t[t.t1w].effect < 0).sum()) if t.t1w.any() else np.nan
    mu, lo, hi = L.est_dl(t.effect, t.se); crv = L.est_country_rve(t.effect, t.se, t.country); l90, h90 = interval90(t)
    thr = L.est_threelevel(t.effect, t.se, t.country)[:3]
    r = {"comparison": label, "panels": len(t), "wins_all": int((t.effect < 0).sum()), "wins_tier1_wheat": f"{w}/{int(t.t1w.sum())}" if t.t1w.any() else "",
         "RE": L.pct(mu, lo, hi), "RE_country_clustered": L.pct(*crv), "three_level": L.pct(*thr), "ci90_lo": float(pct(l90)), "ci90_hi": float(pct(h90)),
         "verdict_5pct": verdict(l90, h90, 0.05), "verdict_3pct": verdict(l90, h90, 0.03)}
    return r


COMP = [("PRIMARY: tuned vs baseline chosen on training seasons (history + persistence)", "tuned", "trainsel4"),
        ("Tuned vs baseline chosen on training seasons (history only)", "tuned", "trainsel3"),
        ("Tuned vs best history baseline, hindsight (H2)", "tuned", "best3"),
        ("Tuned vs persistence", "tuned", "persistence"),
        ("Tuned vs long-run-mean anchor (H1)", "tuned", "historical_mean"),
        ("Tuned vs time-only control (frozen settings)", "tuned", "time"),
        ("Tuned vs frozen full model", "tuned", "enriched"),
        ("Frozen full model vs baseline chosen on training seasons (reference, R1-06)", "enriched", "trainsel4")]
if HAS_CTRL:
    COMP += [("WEATHER SKILL (primary): tuned vs tuned control without weather, soil, satellite", "tuned", "tuned_ctrl"),
             ("Tuned control vs baseline chosen on training seasons (history + persistence)", "tuned_ctrl", "trainsel4"),
             ("Tuned control vs best history baseline, hindsight (H2)", "tuned_ctrl", "best3"),
             ("Tuned control vs persistence", "tuned_ctrl", "persistence")]
rows = [row(*c) for c in COMP]
fmt = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"
res = pd.DataFrame(rows)
out = res.copy()
for c in ("RE", "RE_country_clustered", "three_level"): out[c] = out[c].map(fmt)
out.to_csv(HERE / "tuned_vs_references.csv", index=False, float_format="%.2f")
print(out[["comparison", "wins_all", "wins_tier1_wheat", "RE", "RE_country_clustered", "verdict_5pct", "verdict_3pct"]].to_string(index=False))

# by crop for the primary and the hindsight comparison
cr = []
for crop in ("wheat", "maize"):
    sub = [p for p in panels if info[p]["crop"] == crop]
    for label, m, r in COMP[:3] + (COMP[8:9] if HAS_CTRL else []):
        o = row(label, m, r, sub); o["crop"] = crop; cr.append(o)
cd = pd.DataFrame(cr); cd2 = cd.copy()
for c in ("RE", "RE_country_clustered", "three_level"): cd2[c] = cd2[c].map(fmt)
cd2[["crop", "comparison", "panels", "wins_all", "RE", "RE_country_clustered"]].to_csv(HERE / "tuned_by_crop.csv", index=False)
print("\nBy crop:"); print(cd2[["crop", "comparison", "panels", "wins_all", "RE"]].to_string(index=False))

# what the arm chose: one choice per panel and test season
ch = pd.concat([data[p][["harvest_year", "tuned_choice"]].drop_duplicates().assign(panel=p) for p in panels])
assert not ch.duplicated(["panel", "harvest_year"]).any()
ch[["anchor", "learner", "lag", "k"]] = ch.tuned_choice.str.split("|", expand=True)
shares = {c: ch[c].value_counts(normalize=True).round(3).to_dict() for c in ("anchor", "learner", "lag", "k")}
if HAS_CTRL:
    cc_ = pd.concat([data[p][["harvest_year", "ctrl_choice"]].drop_duplicates().assign(panel=p) for p in panels])
    cc_[["anchor", "learner", "lag", "k"]] = cc_.ctrl_choice.str.split("|", expand=True)
    shares["control_choices"] = {c: cc_[c].value_counts(normalize=True).round(3).to_dict() for c in ("anchor", "learner", "lag", "k")}
shares["no_correction"] = float((ch.learner == "none").mean()); shares["folds"] = int(len(ch))
ch.to_csv(HERE / "tuned_choices.csv", index=False)
print("\nchoices:", json.dumps(shares))

# bias: mean error as percent of mean yield, median over panels
bias = {}
for c in ("tuned", "enriched", "trainsel4", "persistence", "historical_mean") + (("tuned_ctrl",) if HAS_CTRL else ()):
    b = [100 * (data[p][c] - data[p].yield_t_ha).dropna().mean() / data[p].yield_t_ha.mean() for p in panels]
    bias[c] = {"median_mean_error_pct": float(np.median(b)), "negative_panels": int(np.sum(np.array(b) < 0))}
(HERE / "tuned_bias.json").write_text(json.dumps(bias, indent=1)); print("bias:", json.dumps(bias))
# self-check: the reference row must reproduce the paper's value (R1-06 table: full vs training-selected incl. persistence)
ref = res[res.comparison.str.startswith("Frozen full")].iloc[0].RE
print("\nreference RE (frozen vs trainsel4):", fmt(ref))
(HERE / "summary.json").write_text(json.dumps({"shares": shares, "bias": bias, "primary": rows[0], "comparisons": rows}, indent=1, default=float))
