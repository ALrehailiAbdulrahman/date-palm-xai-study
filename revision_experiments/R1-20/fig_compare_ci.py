"""R1-20: Figure 6 (overlap between refits, both studies) with a 95% interval for the real date palm yields.
Same code as date_palm_study/figures.py::panels (last year's yield as common anchor); only an error bar is added to the real-yield marker of
panel b. The interval is the bootstrap over the 30 refits from revision_experiments/R1-02/overlap_last1.csv (year excluded).
Writes figure_compare_ci.pdf here; the original figure is not touched."""
import inspect, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import figures as f
src = inspect.getsource(f.panels)
hook = "    for ax, chance, t in zip(axes, (0.04, 0.232)"
assert src.count(hook) == 1
add = '''    iv = pd.read_csv(IV)
    iv = iv[(iv.kind == "data") & iv.year_excluded]
    for m, c, dx in (("rf", BLUE, -0.18), ("ridge", ORANGE, 0.18)):
        q = iv[iv.model == m].iloc[0]
        axes[1].vlines(dx, q.boot_lo, q.boot_hi, color=c, lw=1.6, zorder=0)
'''
ns = dict(vars(f)); ns["IV"] = ROOT / "revision_experiments/R1-02/overlap_last1.csv"
exec(src.replace(hook, add + hook), ns)
out = Path(__file__).resolve().parent
ns["save"] = lambda fig, name: (fig.savefig(out / "figure_compare_ci.pdf", bbox_inches="tight"), fig.savefig(out / "figure_compare_ci.png", dpi=110, bbox_inches="tight"), f.plt.close(fig))
ns["panels"]("anchor_stability.csv", "x", "anchor_rule == 'last1'")
print("written")
