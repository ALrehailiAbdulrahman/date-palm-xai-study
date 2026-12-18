"""R3-05, ED-09 (experiment 10): growth-stage windows shifted by one month, uniformly and along a latitude gradient.

The paper uses the same four windows for every region (flowering Mar-Apr, fruit set May-Jun, development Jul-Aug, ripening Sep-Oct). No cultivar or
region calendar is available to us, so this is a sensitivity check and not a region-specific phenology:
  shift_minus1  all windows one month earlier
  shift_plus1   all windows one month later
  shift_lat     windows one month earlier in the four southernmost regions (mean site latitude < 22 N: Najran, Asir, Al-Baha, Makkah) and one
                month later in the three northernmost ones (>= 27 N: Hail, Tabuk, Al-Jouf); unchanged elsewhere. The direction is an assumption
                (warmer south, earlier season), not an observation.
Same pipeline as date_palm_study/build_features.py (NASA POWER daily data, equal weight of the sites of a region, log1p of rain, standardized by
the region's 1984-1998 mean and SD). Writes weather_anomalies_<variant>.csv here; use with
  .venv/Scripts/python.exe revision_experiments/ED-10e/rerun_with_inputs.py --label <variant> --climate revision_experiments/R3-05/weather_anomalies_<variant>.csv

  .venv/Scripts/python.exe revision_experiments/R3-05/shift_windows.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import build_features as bf

OUT = Path(__file__).resolve().parent
BASE = dict(bf.STAGES)


def windows(shift):
    return {s: tuple(m + shift for m in months) for s, months in BASE.items()}


def build(shift_of_region):
    sites = pd.read_csv(bf.HERE / "sites.csv")
    wx = []
    for s in sites.itertuples():
        bf.STAGES = windows(shift_of_region[s.region])
        wx.append(bf.seasonal(bf.RAW / "nasa_power" / f"{s.site.replace(' ', '_')}.csv").rename_axis("harvest_year").reset_index().assign(region=s.region))
    bf.STAGES = dict(BASE)
    raw = pd.concat(wx).groupby(["region", "harvest_year"])[bf.WEATHER].mean()
    t = raw.copy()
    for c in [c for c in bf.WEATHER if c.endswith("rain")]:
        t[c] = np.log1p(t[c])
    ref = t[t.index.get_level_values("harvest_year").to_series().between(*bf.REF).to_numpy()]
    g = ref.groupby("region")
    z = (t - g.mean().reindex(t.index, level="region")) / g.std(ddof=0).reindex(t.index, level="region")
    z = z[z.index.get_level_values("harvest_year").isin(bf.YEARS)]
    assert z.notna().all().all() and np.isfinite(z).all().all()
    return z.round(5).reset_index()


if __name__ == "__main__":
    sites = pd.read_csv(bf.HERE / "sites.csv")
    lat = sites.groupby("region").lat.mean()
    regions = list(lat.index)
    variants = {"shift_minus1": {r: -1 for r in regions}, "shift_plus1": {r: 1 for r in regions},
                "shift_lat": {r: (-1 if lat[r] < 22 else 1 if lat[r] >= 27 else 0) for r in regions}}
    # the unshifted build must reproduce the saved anomalies, otherwise the pipeline here differs from the paper's
    z0 = build({r: 0 for r in regions}).set_index(["region", "harvest_year"]).sort_index()
    ref = pd.read_csv(bf.HERE / "weather_anomalies.csv").set_index(["region", "harvest_year"]).sort_index()
    both = z0.index.intersection(ref.index)
    assert len(both) == len(ref) and np.allclose(z0.loc[both, bf.WEATHER].values, ref.loc[both, bf.WEATHER].values, atol=2e-5), "unshifted rebuild differs from weather_anomalies.csv"
    print("unshifted rebuild matches the saved anomalies")
    for name, sh in variants.items():
        z = build(sh)
        z.to_csv(OUT / f"weather_anomalies_{name}.csv", index=False)
        zz = z.set_index(["region", "harvest_year"]).sort_index().loc[both, bf.WEATHER].values
        print(name, z.shape, "mean abs change vs unshifted:", round(float(np.abs(zz - ref.loc[both, bf.WEATHER].values).mean()), 3))
