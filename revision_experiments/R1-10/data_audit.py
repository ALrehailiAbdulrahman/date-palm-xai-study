"""R1-10, R3-07, R3-11, R2-26: what do the date palm statistics look like? Zero changes, rounding, FEWS NET flags, series figure."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
S2 = ROOT / "date_palm_study"
y = pd.read_csv(S2 / "regional_yield.csv")
y = y[y.large_enough & y.harvest_year.between(1999, 2011)].sort_values(["region", "harvest_year"]).reset_index(drop=True)
assert len(y) == 143 and y.region.nunique() == 11
g = y.groupby("region")
y["d_yield"] = g.yield_t_ha.diff(); y["d_pct"] = 100 * g.yield_t_ha.pct_change(); y["d_area"] = g.area_ha.diff(); y["d_prod"] = g.production_t.diff()
ch = y.dropna(subset=["d_pct"])
res = {"region_years": len(y), "year_to_year_changes": len(ch)}
for thr in (0.0, 0.5, 1.0, 2.0):
    res[f"share_abs_change_le_{thr}pct"] = float((ch.d_pct.abs() <= thr + 1e-9).mean())
res["n_exact_zero_yield_change"] = int((ch.d_yield.abs() < 1e-9).sum())
res["n_identical_production"] = int((ch.d_prod == 0).sum())
res["n_identical_area"] = int((ch.d_area == 0).sum())
res["share_area_changed_but_yield_within_0.5pct"] = float(((ch.d_area != 0) & (ch.d_pct.abs() <= 0.5)).sum() / max((ch.d_area != 0).sum(), 1))
res["share_production_multiple_of_10t"] = float((y.production_t.round(3) % 10 == 0).mean())
res["share_area_multiple_of_10ha"] = float((y.area_ha % 10 == 0).mean())
res["median_abs_change_pct"] = float(ch.d_pct.abs().median())
res["n_abs_change_gt_40pct"] = int((ch.d_pct.abs() > 40).sum())
res["lag1_autocorr_of_yield_within_region_mean"] = float(np.mean([r.yield_t_ha.autocorr(1) for _, r in y.groupby("region")]))
res["lag1_autocorr_of_changes_within_region_mean"] = float(np.nanmean([r.d_yield.autocorr(1) for _, r in y.groupby("region")]))
res["yield_range"] = [float(y.yield_t_ha.min()), float(y.yield_t_ha.max())]
# FEWS NET metadata for the date rows
f = pd.read_csv(ROOT / "date_palm_raw/fewsnet_saudi_crops.csv", low_memory=False)
d = f[f["product"].str.contains("Date", na=False)]
meta = {c: sorted(map(str, d[c].dropna().unique())) for c in ("status", "collection_status", "document_type", "data_usage_policy", "collection_schedule", "indicator")}
meta["rows"] = int(len(d)); meta["columns_with_any_estimation_flag"] = [c for c in d.columns if "estimat" in c.lower() or "imput" in c.lower() or "flag" in c.lower()]
res["fewsnet_date_rows_metadata"] = meta
# census year: change of area from 1998 to 1999 in all 13 regions (rows not used in the study)
full = pd.read_csv(S2 / "regional_yield.csv")
a98 = full[full.harvest_year.isin([1998, 1999])].pivot(index="region", columns="harvest_year", values="area_ha").dropna()
res["area_1999_over_1998_all_regions"] = float(a98[1999].sum() / a98[1998].sum())
(OUT / "data_audit.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)[:2500])
big = ch[ch.d_pct.abs() > 40][["region", "harvest_year", "d_pct"]]
big.to_csv(OUT / "jumps_gt40pct.csv", index=False, float_format="%.1f"); print(big)
# figure: yield and area series
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
cm = plt.get_cmap("tab20")
for i, (r, q) in enumerate(y.groupby("region")):
    ax[0].plot(q.harvest_year, q.yield_t_ha, "-o", ms=2.5, lw=1, color=cm(i), label=r)
    ax[1].plot(q.harvest_year, q.area_ha / 1000, "-o", ms=2.5, lw=1, color=cm(i))
for _, r in ch[ch.d_pct.abs() > 40].iterrows():
    v = y[(y.region == r.region) & (y.harvest_year == r.harvest_year)].iloc[0]
    ax[0].plot(v.harvest_year, v.yield_t_ha, "o", mfc="none", mec="k", ms=8)
ax[0].axvspan(2006.5, 2011.5, color="0.9", zorder=0); ax[1].axvspan(2006.5, 2011.5, color="0.9", zorder=0)
ax[0].set_ylabel("Yield (t/ha)"); ax[1].set_ylabel("Harvested area (1,000 ha)"); ax[0].set_xlabel("Harvest year"); ax[1].set_xlabel("Harvest year")
ax[0].set_title("a  Yield; circles: changes above 40%", loc="left", fontsize=9); ax[1].set_title("b  Harvested area; gray: test years", loc="left", fontsize=9)
ax[0].legend(fontsize=6, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2))
for a in ax: a.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(OUT / "study2_series.pdf", bbox_inches="tight"); print("figure ok")
