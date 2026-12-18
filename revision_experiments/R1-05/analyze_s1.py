"""R1-05, R1-06, R1-07, R2-02, R1-40d, R3-06: Study 1 pooling alternatives, baseline variants and anchor/multiplier sensitivity.

Needs revision_experiments/R1-06/preds (run_variants.py). Writes tables to revision_experiments/R1-05/ and R1-06/.
  .venv/Scripts/python.exe revision_experiments/R1-05/analyze_s1.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_lib as L

EXT = ROOT / "rerun_39_panels/research/external20261007/results"
PRED = ROOT / "revision_experiments/R1-06/preds"
O5, O6 = ROOT / "revision_experiments/R1-05", ROOT / "revision_experiments/R1-06"
status = json.loads((EXT / "panel_status.json").read_text(encoding="utf-8"))
info = {s["panel"]: s for s in status if s["status"] == "ok" and "_shift" not in s["panel"]}
import os
panels = sorted(info)
assert len(panels) == 39, len(panels)
if os.environ.get("PARTIAL"):  # debugging run on the panels that are finished (not for results)
    panels = [p for p in panels if (PRED / f"{p}.csv").exists()]; O5 = O6 = ROOT / "revision_experiments/R1-05/partial"; O5.mkdir(exist_ok=True)
else:
    assert len(panels) == 39
TIER1_WHEAT = {p for p in panels if p.startswith("wheat") and info[p]["tier"] == "tier1"}
assert os.environ.get("PARTIAL") or len(TIER1_WHEAT) == 15

data = {}
for p in panels:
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

def effects(model, ref, subset=None):
    rows, pseudo = [], {}
    for p in (subset or panels):
        th, se, ps, n = L.panel_effect(data[p], model, ref)
        rows.append({"panel": p, "crop": info[p]["crop"], "country": info[p]["country"], "tier1_wheat": p in TIER1_WHEAT, "effect": th, "se": se, "n": n})
        pseudo[p] = ps
    return pd.DataFrame(rows), pseudo

def pooled(model, ref, subset=None, all_estimators=False):
    t, pseudo = effects(model, ref, subset)
    out = {"model": model, "reference": ref, "panels": len(t)}
    w, n, ps = L.sign_test(t[t.tier1_wheat].effect) if t.tier1_wheat.sum() else (np.nan,) * 3
    out |= {"wins_t1w": f"{w}/{n}", "sign_p_t1w": ps, "wins_all": int((t.effect < 0).sum())}
    est = {"RE": L.est_dl(t.effect, t.se)}
    if all_estimators:
        est |= {"RE + Hartung-Knapp": L.est_hk(t.effect, t.se), "Unweighted mean": L.est_unweighted(t.effect),
                "RE, country-clustered": L.est_country_rve(t.effect, t.se, t.country), "RE, country and season clustered": L.est_twoway_rve(t.effect, t.se, t.country, pseudo, t.panel),
                "Country bootstrap": L.est_country_bootstrap(t.effect, t.se, t.country)}
        m3 = L.est_threelevel(t.effect, t.se, t.country); est["Three-level (panel in country)"] = m3[:3]; out["tau_country"], out["tau_panel"] = m3[3]["tau_country"], m3[3]["tau_panel"]
        out["tau_dl"] = float(np.sqrt(L.dl(t.effect, t.se)["tau2"]))
    for k, (mu, lo, hi) in est.items():
        a, b, c = L.pct(mu, lo, hi); out[k] = (a, b, c)
    return out

# ---- 0. reproduction of Table 2 ----
TABLE2 = [("H1: full vs long-run-mean anchor", "enriched", "historical_mean"), ("H1b: full vs time-only control", "enriched", "time"),
          ("H2: full vs best history baseline (hindsight)", "enriched", "best3"), ("H3: full vs weather-soil model", "enriched", "orig"),
          ("H5: recombined vs history ensemble", "enriched_h3", "hist3"), ("Full vs recent-five mean", "enriched", "recent5_mean"),
          ("Full vs linear trend", "enriched", "linear_trend"), ("Full vs history ensemble", "enriched", "hist3")]
rows = []
for name, m, r in TABLE2:
    o = pooled(m, r, all_estimators=True); o["comparison"] = name; rows.append(o)
est_cols = ["RE", "RE + Hartung-Knapp", "Unweighted mean", "RE, country-clustered", "RE, country and season clustered", "Country bootstrap", "Three-level (panel in country)"]
t5 = pd.DataFrame(rows)
def fmt(v): return f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"
out5 = t5[["comparison", "wins_t1w", "wins_all", "tau_dl", "tau_country", "tau_panel", *est_cols]].copy()
for c in est_cols: out5[c] = out5[c].map(fmt)
out5.to_csv(O5 / "pooling_alternatives.csv", index=False, float_format="%.3f"); print(out5.to_string(index=False))
t5.to_pickle(O5 / "pooling_alternatives.pkl")
# panels per country
cc = pd.Series({p: info[p]["country"] for p in panels}); print("countries", cc.nunique(), "with both crops", int((cc.groupby(cc).size() == 2).sum()))

# ---- 1. persistence and training-selected baselines (identical rows: rows with last year's yield) ----
rows = []
for label, m, r in (("Full model vs best history baseline, hindsight (paper H2)", "enriched", "best3"),
                    ("Full model vs baseline chosen on the three seasons before each test season (history baselines)", "enriched", "trainsel3"),
                    ("Full model vs persistence", "enriched", "persistence"),
                    ("Full model vs best of four incl. persistence, hindsight", "enriched", "best4"),
                    ("Full model vs baseline chosen on training seasons (four, incl. persistence)", "enriched", "trainsel4"),
                    ("Persistence vs best history baseline (hindsight)", "persistence", "best3"),
                    ("Persistence vs long-run mean", "persistence", "historical_mean"),
                    ("Recombined model vs persistence", "enriched_h3", "persistence"),
                    ("Time-only control vs persistence", "time", "persistence")):
    o = pooled(m, r, all_estimators=False); o["comparison"] = label; rows.append(o)
t7 = pd.DataFrame(rows)
t7["RE"] = t7["RE"].map(fmt)
t7[["comparison", "wins_t1w", "sign_p_t1w", "wins_all", "RE"]].to_csv(O6 / "baselines_persistence_trainsel.csv", index=False, float_format="%.3f")
print(t7[["comparison", "wins_t1w", "wins_all", "RE"]].to_string(index=False))
share = {p: float(np.isfinite(data[p].persistence).mean()) for p in panels}
print("rows with last year's yield: min share", min(share.values()), "overall", np.mean(list(share.values())))
choice = pd.concat([data[p][["trainsel3_choice", "trainsel4_choice"]].assign(panel=p) for p in panels])
print(choice.trainsel3_choice.value_counts(normalize=True).round(3).to_dict(), choice.trainsel4_choice.value_counts(normalize=True).round(3).to_dict())
(O6 / "trainsel_choice_counts.json").write_text(json.dumps({"trainsel3": choice.trainsel3_choice.value_counts().to_dict(), "trainsel4": choice.trainsel4_choice.value_counts().to_dict(), "rows_with_last_year_share_min": min(share.values()), "rows_with_last_year_share_mean": float(np.mean(list(share.values())))}, indent=1))

# ---- 2. sensitivity to anchor and multiplier ----
base_of = {"historical_mean": "historical_mean", "linear_trend": "linear_trend", "hist3": "hist3"}
rows = []
for anchor in ("historical_mean", "linear_trend", "hist3"):
    for k in ("k0.5", "k1", "ktuned"):
        full, ws, tm = (f"{a}__{anchor}__{k}" for a in ("enriched", "orig", "time"))
        for lab, ref in (("own anchor baseline", base_of[anchor]), ("best history baseline, hindsight", "best3"), ("history baseline chosen on training seasons", "trainsel3"),
                         ("persistence", "persistence"), ("time-only control (same anchor and k)", tm), ("weather-soil model (same anchor and k)", ws)):
            o = pooled(full, ref); o |= {"anchor": anchor, "multiplier": k, "versus": lab}; rows.append(o)
t6 = pd.DataFrame(rows); t6["RE_text"] = t6["RE"].map(fmt)
t6.drop(columns=["RE"]).to_csv(O6 / "anchor_multiplier_sensitivity.csv", index=False, float_format="%.3f")
print(t6[["anchor", "multiplier", "versus", "wins_t1w", "wins_all", "RE_text"]].to_string(index=False))
kc = pd.concat([data[p][[c for c in data[p] if c.endswith("kchosen")]].drop_duplicates().assign(panel=p) for p in panels])
print("k chosen shares:", {c: kc[c].value_counts(normalize=True).round(2).to_dict() for c in kc if c.endswith("kchosen")})
# mean error (bias) of the frozen and the alternative settings, median over panels, % of mean yield
bias = {}
for key in ("enriched__historical_mean__k0.5", "enriched__historical_mean__k1", "enriched__historical_mean__ktuned", "enriched__linear_trend__k0.5", "enriched__linear_trend__ktuned", "enriched__hist3__k0.5", "enriched__hist3__ktuned"):
    b = [100 * (data[p][key] - data[p].yield_t_ha).mean() / data[p].yield_t_ha.mean() for p in panels]
    bias[key] = {"median_mean_error_pct": float(np.median(b)), "negative_panels": int(np.sum(np.array(b) < 0))}
print(json.dumps(bias, indent=1)); (O6 / "bias_by_setting.json").write_text(json.dumps(bias, indent=1))

# ---- 3. crop subgroups for the paper's H2 and H1b ----
rows = []
for crop in ("wheat", "maize"):
    sub = [p for p in panels if info[p]["crop"] == crop]
    for name, m, r in TABLE2[:5]:
        o = pooled(m, r, subset=sub); o |= {"crop": crop, "comparison": name}; rows.append(o)
t8 = pd.DataFrame(rows); t8["RE"] = t8["RE"].map(fmt); t8[["crop", "comparison", "panels", "wins_all", "RE"]].to_csv(O5 / "by_crop.csv", index=False)
print(t8[["crop", "comparison", "panels", "wins_all", "RE"]].to_string(index=False))
