"""R1-09, R1-31: break points of the Random Forest SHAP values without soil variables, with a test of the two-segment line against
a straight line and flags for boundary solutions. Reads only saved arrays (date_palm_study/results).

Test: supremum over the 81 candidate breaks (10th to 90th percentile of x) of the F statistic for the extra hinge term, with the
null distribution from 5,000 permutations of the straight-line residuals (a Davies-type test; the 55 rows are not independent, so
p values are descriptive). Boundary: best break in the first or last 5% of the search grid, or outside the 5th-95th percentile range of the refits.
"""
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2] / "date_palm_study/results"
z = np.load(R / "figure_data.npz"); ref = np.load(R / "explain_refits.npz")
cols = list(z["factors"]); X, S, RS = z["x"], z["shap"], ref["rf_shap"]
old = pd.read_csv(R / "thresholds.csv").set_index("factor")
SOIL = {"soil_ph", "soil_clay_pct", "soil_soc_g_kg"}
rng = np.random.default_rng(2026)

def fits(x, y):
    grid = np.linspace(*np.percentile(x, [10, 90]), 81); one = np.ones_like(x)
    A0 = np.column_stack([one, x]); b0 = np.linalg.lstsq(A0, y, rcond=None)[0]; r0 = y - A0 @ b0; sse0 = float(r0 @ r0)
    sse = []
    for b in grid:
        A = np.column_stack([one, x, np.maximum(x - b, 0)]); r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; sse.append(float(r @ r))
    sse = np.array(sse); n = len(x)
    F = (sse0 - sse) / (sse / (n - 3))
    return grid, F, sse0, A0 @ b0, r0

def sup_f_p(x, y, B=5000):
    grid, F, sse0, fit0, r0 = fits(x, y)
    obs = F.max(); k = int(F.argmax())
    null = np.array([fits(x, fit0 + rng.permutation(r0))[1].max() for _ in range(B)])
    return grid[k], obs, float((1 + (null >= obs).sum()) / (B + 1)), k, len(grid)

rows = []
for j, c in enumerate(cols):
    if c == "harvest_year":
        continue
    x, y = X[:, j], S[:, j]
    b, F, p, k, n = sup_f_p(x, y)
    r = np.array([fits(x, RS[i][:, j])[0][int(fits(x, RS[i][:, j])[1].argmax())] for i in range(len(RS))])
    lo, hi = np.percentile(r, [5, 95])
    rows.append({"factor": c, "soil": c in SOIL, "distinct_x_values": int(len(np.unique(np.round(x, 8)))), "break_point": b, "p05": lo, "p95": hi,
                 "supF": F, "p_vs_line": p, "best_break_in_edge_5pct_of_grid": bool(k < 0.05 * n or k > 0.95 * n),
                 "point_outside_refit_range": bool(b < lo - 1e-9 or b > hi + 1e-9), "range_share": (hi - lo) / np.ptp(x),
                 "refits_with_break_at_grid_edge": float(np.mean([(lambda g, F_: F_.argmax() in (0, len(g) - 1))(*fits(x, RS[i][:, j])[:2]) for i in range(len(RS))])),
                 "established_in_paper": bool(old.established.get(c, False))})
t = pd.DataFrame(rows)
cl = t[~t.soil]
# Holm adjustment across the 11 climate variables
order = np.argsort(cl.p_vs_line.to_numpy()); m = len(cl); adj = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * cl.p_vs_line.to_numpy()[i]); adj[i] = min(1, run)
t.loc[cl.index, "p_holm"] = adj
t.to_csv(Path(__file__).with_name("thresholds_revisited.csv"), index=False, float_format="%.4g")
print(t.round(3).to_string(index=False))
print("soil variables with <=11 distinct values:", t[t.soil].distinct_x_values.tolist())
print("climate variables with p<0.05 vs line:", cl[cl.p_vs_line < 0.05].factor.tolist(), "after Holm:", t[(t.p_holm < 0.05)].factor.tolist())
print("boundary or outside range:", t[~t.soil & (t.best_break_in_edge_5pct_of_grid | t.point_outside_refit_range)].factor.tolist())
