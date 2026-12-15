"""Figures for the date palm results. Run explain.py, thresholds.py and panel_comparison.py on real yields first.

python date_palm_study/figures.py      writes results/figure_*.png (300 dpi) and .pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import HERE

OUT, PANELS = HERE / "results", HERE.parent / "replication_package/research/reference20261013/results/summary"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c9c9c9", "#191919", "#595959"
NAMES = dict(harvest_year="Harvest year", soil_ph="Soil pH", soil_clay_pct="Soil clay", soil_soc_g_kg="Soil organic carbon", fl_tmean="Mean temp., Mar–Apr",
             fl_rain="Rain, Mar–Apr", fl_wind="Wind, Mar–Apr", fs_tmax="Max. temp., May–Jun", fs_vpd="VPD, May–Jun", dv_tmax="Max. temp., Jul–Aug",
             dv_vpd="VPD, Jul–Aug", dv_rad="Solar radiation, Jul–Aug", rp_tmean="Mean temp., Sep–Oct", rp_rh="Humidity, Sep–Oct", rp_rain="Rain, Sep–Oct")
plt.rcParams.update({"font.family": "Calibri", "font.size": 9.5, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"figure_{name}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def stability(f):
    q = pd.read_csv(OUT / "panel_top5_frequency.csv")
    order = f[f.model == "rf"].sort_values("rank").factor.tolist()[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 4.1), sharey=True, layout="constrained")
    for ax, m, t in zip(axes, ("rf", "ridge"), ("a  Random Forest", "b  Ridge regression")):
        a = q[q.model == m]
        real = a[a.set == "data"].set_index("factor").top5_frequency[order] * 100
        shuf = a[a.set.str.startswith("shuffled")].groupby("factor").top5_frequency.agg(["min", "max"]).loc[order] * 100
        y = np.arange(len(order))
        ax.hlines(y, shuf["min"], shuf["max"], color=GREY, lw=6, label="Range over 19 sets of shuffled yields")
        ax.plot(real, y, "o", ms=7, color=BLUE, mec="white", mew=1.2, label="Real yields")
        ax.vlines(80, -0.6, len(order) - 0.4, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=0)
        ax.text(80, len(order) - 0.35, "rule: 80%", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.set(xlim=(-3, 103), ylim=(-0.6, len(order) + 0.3), yticks=y, yticklabels=[NAMES[c] for c in order], xlabel="Refits with the factor in the top five (%)")
        ax.set_title(t, pad=8)
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "1_stability")


def dependence(f, z):
    cols = list(z["factors"])
    refits = np.load(OUT / "explain_refits.npz")["rf_shap"]
    th = pd.read_csv(OUT / "thresholds.csv").set_index("factor")
    lead = [c for c in f[f.model == "rf"].sort_values("rank").factor if c != "harvest_year" and not c.startswith("soil")][:4]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), sharey=True, layout="constrained")
    for ax, c, s in zip(axes.flat, lead, "abcd"):
        j = cols.index(c)
        x, lo, hi = z["x"][:, j], *np.percentile(refits[:, :, j], [5, 95], axis=0)
        ax.axvspan(th.p05[c], th.p95[c], color=ORANGE, alpha=0.13, lw=0, label="Break point, 5th to 95th percentile over refits")
        ax.axhline(0, color="#b5b5b5", lw=0.8, zorder=0)
        ax.vlines(x, lo, hi, color=GREY, lw=1.6, label="5th to 95th percentile over 30 refits")
        ax.plot(x, z["shap"][:, j], "o", ms=5, color=BLUE, mec="white", mew=0.8, label="Model fitted to all regions")
        ax.set_title(f"{s}  {NAMES[c]}")
        ax.tick_params(axis="y", labelcolor=MUTED)
    fig.supxlabel("Departure from the region's 1984–1998 mean (standard deviations)", fontsize=9.5)
    fig.supylabel("SHAP value (t/ha)", fontsize=9.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, fontsize=8.8)
    save(fig, "2_dependence")


def interaction(z):
    cols, i = list(z["factors"]), pd.read_csv(OUT / "interactions.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), width_ratios=[1, 1.15], layout="constrained")
    y = np.arange(len(i))[::-1]
    a.hlines(y, i.p05 * 1000, i.p95 * 1000, color=GREY, lw=6, label="5th to 95th percentile\nover 30 refits")
    a.plot(i.strength_t_ha * 1000, y, "o", ms=7, color=BLUE, mec="white", mew=1.2, label="Model fitted to all regions")
    a.set(yticks=y, yticklabels=[" ×\n".join(NAMES[c] for c in p.split(" x ")) for p in i.pair], xlabel="Interaction strength (kg/ha)", xlim=(0, None), ylim=(-0.6, 2.5))
    a.tick_params(axis="y", length=0)
    a.set_title("a  Three strongest pairs")
    a.legend(loc="upper center", bbox_to_anchor=(0.3, -0.24), fontsize=8.5)
    p, q = (cols.index(c) for c in i.pair[0].split(" x "))
    warm = z["x"][:, q] > np.median(z["x"][:, q])
    v = (z["interactions"][:, p, q] + z["interactions"][:, q, p]) * 1000
    b.axhline(0, color="#b5b5b5", lw=0.8, zorder=0)
    for k, c, m, t in ((~warm, BLUE, "o", "at or below its median"), (warm, ORANGE, "^", "above its median")):
        b.plot(z["x"][k, p], v[k], m, ms=5.5, color=c, mec="white", mew=0.8, label=f"Sep–Oct temperature {t}")
    b.set(xlabel="Max. temp., Jul–Aug (standard deviations)", ylabel="SHAP interaction value (kg/ha)")
    b.tick_params(axis="y", labelcolor=MUTED)
    b.set_title("b  The strongest pair")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=8.5)
    save(fig, "3_interactions")


def panels(source="panel_stability.csv", name="4_panels", query="model == model"):
    """Overlap between refits: 39 wheat and maize panels beside date palm, each with its own chance level."""
    r, n = pd.read_csv(PANELS / "reference_panels.csv"), pd.read_csv(PANELS / "amendment_panels.csv")
    ours = pd.read_csv(OUT / source).query(query)
    key = ["Real yields", "Shuffled\nwithin\nregions", "No signal,\nshared years\nkept", "Known\ndrivers,\n60% signal"]
    first = [r[r.condition == "real"], r[r.condition == "permuted"], n, r[(r.condition == "positive") & (r.scenario == "five") & (r.share == 0.6)]]
    assert [len(g) for g in first] == [39] * 4
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), sharey=True, width_ratios=[1, 1.25], layout="constrained")
    rng = np.random.default_rng(0)
    for k, g in enumerate(first):
        axes[0].plot(k + rng.uniform(-0.17, 0.17, 39), g.top5_between_refits, "o", ms=3.5, color="#a3a3a3", mec="none", alpha=0.7)
        axes[0].hlines(g.top5_between_refits.median(), k - 0.3, k + 0.3, color=INK, lw=2)
    for m, c, mk, dx, t in (("rf", BLUE, "o", -0.18, "Random Forest"), ("ridge", ORANGE, "^", 0.18, "Ridge regression")):
        for k, s in enumerate(("data", "shuffled", "blocks", "known60")):
            g = ours[(ours.model == m) & ours.set.str.startswith(s)].jaccard
            axes[1].plot(k + dx + rng.uniform(-0.09, 0.09, len(g)) * (len(g) > 1), g, mk, ms=8 if s == "data" else 4.5, color=c, mec="white", mew=0.7, label=t if k == 0 else None)
            if len(g) > 1:
                axes[1].hlines(g.median(), k + dx - 0.15, k + dx + 0.15, color=INK, lw=2)
    for ax, chance, t in zip(axes, (0.04, 0.232), ("a  39 wheat and maize panels", "b  Date palm")):
        ax.axhline(chance, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=0)
        ax.text(3.5, chance + 0.01, "unrelated rankings", ha="right", va="bottom", fontsize=8.3, color=MUTED)
        ax.set(xticks=range(4), xlim=(-0.55, 3.55), ylim=(0, 1.03))
        ax.set_xticklabels(key, fontsize=8.3)
        ax.set_title(t)
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.tick_params(axis="y", labelcolor=MUTED)
    axes[0].set_ylabel("Top-five overlap between refits (Jaccard)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    save(fig, name)


if __name__ == "__main__":
    factors = pd.read_csv(OUT / "explain_factors.csv").query("method == 'shap'")
    data = np.load(OUT / "figure_data.npz")
    stability(factors)
    dependence(factors, data)
    interaction(data)
    panels()
    panels("anchor_stability.csv", "5_panels_common_anchor", "anchor_rule == 'last1'")
