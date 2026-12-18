"""R1-03: Figure 5 (share of refits with each factor among the five leading SHAP factors) with last year's yield as the anchor of ALL sets
and 39 sets of shuffled yields. Same plotting code as date_palm_study/figures.py::stability. Input: revision_experiments/R1-02/refits_last1.npz.
Writes figure_stability_fixed_anchor.pdf/.png here; the original figure is not touched."""
import inspect, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import figures as f
z = np.load(ROOT / "revision_experiments/R1-02/refits_last1.npz", allow_pickle=True)
F = [str(c) for c in z["factors"]]
sets = sorted({k.split("|")[0] for k in z.files if "|imp" in k})
rows, rank = [], []
for m in ("rf", "ridge"):
    for n in sets:
        if n != "data" and not n.startswith("shuffled"):
            continue
        imp = z[f"{n}|{m}|imp"][1:]
        top = np.zeros(imp.shape, bool)
        np.put_along_axis(top, np.argsort(-imp, axis=1, kind="stable")[:, :5], True, axis=1)
        rows += [dict(model=m, set=n, factor=c, top5_frequency=top[:, i].mean()) for i, c in enumerate(F)]
q = pd.DataFrame(rows)
full = z["data|rf|imp"][0]
fac = pd.DataFrame({"model": "rf", "factor": F, "rank": pd.Series(-full).rank(method="first").astype(int)})
src = inspect.getsource(f.stability)
src = src.replace('q = pd.read_csv(OUT / "panel_top5_frequency.csv")', "q = QQ").replace("Range over 19 sets of shuffled yields", "Range over 39 sets of shuffled yields")
ns = dict(vars(f)); ns["QQ"] = q
exec(src, ns)
out = Path(__file__).resolve().parent
ns["save"] = lambda fig, name: (fig.savefig(out / "figure_stability_fixed_anchor.pdf", bbox_inches="tight"), fig.savefig(out / "figure_stability_fixed_anchor.png", dpi=110, bbox_inches="tight"), f.plt.close(fig))
ns["stability"](fac)
print("written")
