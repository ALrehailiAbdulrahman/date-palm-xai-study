"""Phase 2: build date palm predictors from date_palm_raw/. Reads no yields. Run: python date_palm_study/build_features.py"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "date_palm_raw"
REF = (1984, 1998)  # climate reference period, ends before the first study year
YEARS = range(1998, 2014)  # study years 1999-2011 plus one and two years on each side for the shifted runs
STAGES = {"fl": (3, 4), "fs": (5, 6), "dv": (7, 8), "rp": (9, 10)}  # flowering, fruit set, development, ripening
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15, "30-60cm": 30, "60-100cm": 40}
SOIL = {"phh2o": ("soil_ph", 10), "clay": ("soil_clay_pct", 10), "sand": ("soil_sand_pct", 10), "soc": ("soil_soc_g_kg", 10)}
WEATHER = ["fl_tmean", "fl_rain", "fl_wind", "fs_tmax", "fs_vpd", "dv_tmax", "dv_vpd", "dv_rad", "rp_tmean", "rp_rh", "rp_rain"]


def svp(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))  # kPa, FAO-56


def daily(path):
    lines = path.read_text().splitlines()
    skip = next(i for i, x in enumerate(lines) if x.startswith("YEAR,DOY"))
    d = pd.read_csv(path, skiprows=skip)
    d["date"] = pd.to_datetime(d.YEAR * 1000 + d.DOY, format="%Y%j")
    assert len(d) == 14976 and d.date.is_unique, f"{path.name}: {len(d)} days"  # 1984-2024
    return d.replace(-999, np.nan)


def seasonal(path):
    d = daily(path)
    d["vpd"] = (svp(d.T2M_MAX) + svp(d.T2M_MIN)) / 2 - svp(d.T2M) * d.RH2M / 100
    out = {}
    for s, months in STAGES.items():
        g = d[d.date.dt.month.isin(months)].groupby("YEAR")
        for name, col, how in [("tmean", "T2M", "mean"), ("tmax", "T2M_MAX", "mean"), ("vpd", "vpd", "mean"), ("rh", "RH2M", "mean"),
                               ("wind", "WS2M", "mean"), ("rad", "ALLSKY_SFC_SW_DWN", "mean"), ("rain", "PRECTOTCORR", "sum")]:
            v = getattr(g[col], how)()
            out[f"{s}_{name}"] = v.where(g[col].count() >= 0.95 * g.size())
    return pd.DataFrame(out)[WEATHER]


def soil(site):
    r = {}
    for p, (name, div) in SOIL.items():
        total = 0.0
        for depth, w in DEPTHS.items():
            a = np.array(Image.open(RAW / "soilgrids" / f"{site}_{p}_{depth}.tif")).astype("i2").astype(float)
            a[a <= 0] = np.nan  # 0 and negative codes mean no data (open water, built-up land)
            assert np.isfinite(a).mean() > 0.3, (site, p, depth, np.isfinite(a).mean())
            total += w * np.nanmean(a) / div
        r[name] = total / sum(DEPTHS.values())
    return r


def main():
    sites = pd.read_csv(HERE / "sites.csv")
    wx, sl = [], []
    for s in sites.itertuples():
        key = s.site.replace(" ", "_")
        wx.append(seasonal(RAW / "nasa_power" / f"{key}.csv").rename_axis("harvest_year").reset_index().assign(region=s.region))
        sl.append({"region": s.region, "site": s.site, **soil(key)})
    raw = pd.concat(wx).groupby(["region", "harvest_year"])[WEATHER].mean()  # equal weight for every site
    t = raw.copy()
    for c in [c for c in WEATHER if c.endswith("rain")]:
        t[c] = np.log1p(t[c])
    ref = t[t.index.get_level_values("harvest_year").to_series().between(*REF).to_numpy()]
    g = ref.groupby("region")
    z = (t - g.mean().reindex(t.index, level="region")) / g.std(ddof=0).reindex(t.index, level="region")
    keep = z.index.get_level_values("harvest_year").isin(YEARS)
    assert z[keep].notna().all().all() and np.isfinite(z[keep]).all().all() and not z.index.duplicated().any()
    assert raw.fs_tmax.between(20, 50).all() and raw.rp_rh.between(2, 100).all() and (raw.filter(like="rain") >= 0).all().all()
    soil_sites = pd.DataFrame(sl)
    raw.round(4).to_csv(HERE / "weather_raw.csv")
    z[keep].round(5).to_csv(HERE / "weather_anomalies.csv")
    soil_sites.round(3).to_csv(HERE / "soil_sites.csv", index=False)
    soil_sites.groupby("region")[[v[0] for v in SOIL.values()]].mean().round(3).to_csv(HERE / "soil_regions.csv")
    for f in ("soil_regions.csv", "weather_raw.csv", "weather_anomalies.csv", "soil_sites.csv"):
        print(hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16], f)
    print(z[keep].corr().abs().where(lambda m: m < 1).stack().sort_values(ascending=False)[::2].head(8).round(2).to_string())
    print(soil_sites.to_string())


if __name__ == "__main__":
    sys.exit(main())
