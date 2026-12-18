"""R1-19: Figure S2 (SHAP interactions of Random Forest) in t/ha like the main text. Same code as date_palm_study/figures.py::interaction,
with the factor 1000 and the unit label changed. Writes figure_3_interactions_tha.pdf here; the original figure is not touched."""
import inspect, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import figures as f
src = inspect.getsource(f.interaction).replace(" * 1000", "").replace("(kg/ha)", "(t/ha)")
assert "1000" not in src and "kg/ha" not in src
ns = dict(vars(f))
exec(src, ns)
out = Path(__file__).resolve().parent
def save(fig, name):
    fig.savefig(out / f"figure_{name}_tha.pdf", bbox_inches="tight"); f.plt.close(fig)
ns["save"] = save
z = np.load(f.OUT / "figure_data.npz", allow_pickle=True)
ns["interaction"](z)
print("written", out / "figure_3_interactions_tha.pdf")
