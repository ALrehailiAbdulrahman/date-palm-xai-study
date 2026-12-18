"""R2-01, R3-01, ED-04: normalized RMSE of the frozen model and baselines on the 39 panels, to set beside the medians published for CY-Bench (Kallenberg et al., arXiv 2611.19330, Table 1)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2] / "rerun_39_panels/research/external20261007/results"
s = pd.read_csv(R / "summary_panels.csv"); s = s[s.season_shift == 0]
assert len(s) == 39
cols = {"trend": "rmse_linear_trend", "long-run mean": "rmse_historical_mean", "recent-five mean": "rmse_recent5_mean", "history ensemble": "rmse_hist3", "best of three (hindsight)": "rmse_best3", "full model": "rmse_enriched", "weather-soil model": "rmse_orig", "time-only control": "rmse_time", "recombined": "rmse_enriched_h3"}
rows = []
for crop, g in list(s.groupby("crop")) + [("all", s)]:
    for k, c in cols.items():
        n = 100 * g[c] / g.mean_yield
        rows.append({"crop": crop, "method": k, "panels": len(g), "median_nrmse_pct": n.median(), "q1": n.quantile(.25), "q3": n.quantile(.75)})
    d = 100 * (1 - g.rmse_enriched / g.rmse_linear_trend)
    rows.append({"crop": crop, "method": "full model: reduction vs trend (median %)", "panels": len(g), "median_nrmse_pct": d.median(), "q1": d.quantile(.25), "q3": d.quantile(.75)})
    rows.append({"crop": crop, "method": "full model beats trend (panels)", "panels": len(g), "median_nrmse_pct": int((g.rmse_enriched < g.rmse_linear_trend).sum()), "q1": np.nan, "q3": np.nan})
t = pd.DataFrame(rows); t.to_csv(Path(__file__).with_name("nrmse_medians.csv"), index=False, float_format="%.2f"); print(t.round(1).to_string(index=False))
