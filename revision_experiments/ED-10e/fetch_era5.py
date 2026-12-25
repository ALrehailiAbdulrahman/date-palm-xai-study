"""ED-10e, R2-12: daily ERA5 (0.25 deg) and ERA5-Land (0.1 deg) at the 25 sites of Study 2, 1984-2011, through the Open-Meteo archive API,
and the seasonal climate anomalies built exactly as in date_palm_study/build_features.py (same months, same standardization to the region's
1984-1998 mean, equal weight of sites, log1p of rain), for two alternative climate sources:
  era5       all 11 variables from ERA5
  era5land   temperature, humidity and vapor-pressure variables from ERA5-Land, rain, wind and radiation from ERA5
Differences from the NASA POWER version (the standardization removes the scale, but not a change of the quantity):
  wind: daily maximum of the 10 m wind (km/h), not the 2 m daily mean (m/s)
  radiation: daily sum of shortwave radiation (MJ/m2), not the all-sky surface flux (kWh/m2/day)
  vapor pressure deficit: computed as in the paper from Tmax, Tmin, Tmean and relative humidity of the same source
Writes revision_experiments/ED-10e/raw/<site>_<model>.csv and weather_anomalies_era5.csv, weather_anomalies_era5land.csv, and compares each variable
with the NASA POWER anomalies (correlation over the 143 region-years).

  .venv/Scripts/python.exe revision_experiments/ED-10e/fetch_era5.py
"""
import json, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
from build_features import REF, STAGES, WEATHER, YEARS, svp

OUT = Path(__file__).resolve().parent
RAW = OUT / "raw_1984_2013"; RAW.mkdir(exist_ok=True)
VARS = {"era5": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,wind_speed_10m_max,shortwave_radiation_sum,relative_humidity_2m_mean",
        "era5_land": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,relative_humidity_2m_mean"}


def fetch(site, lat, lon, model):
    f = RAW / f"{site.replace(' ', '_')}_{model}.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["time"])
    u = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=1984-01-01&end_date=2013-12-31"
         f"&daily={VARS[model]}&models={model}&timezone=UTC")
    for k in range(6):
        try:
            r = json.loads(urllib.request.urlopen(u, timeout=120).read())
            break
        except Exception as e:
            print("retry", site, model, repr(e)[:100], flush=True); time.sleep(20 * (k + 1))
    else:
        raise RuntimeError(f"{site} {model}")
    d = pd.DataFrame(r["daily"]); d["time"] = pd.to_datetime(d["time"]); d.to_csv(f, index=False)
    time.sleep(2)
    return d


def seasonal(a, b):
    """a: ERA5 daily, b: ERA5-Land daily or None (then everything from a)."""
    t = b if b is not None else a
    d = pd.DataFrame({"date": a.time, "T2M": t.temperature_2m_mean, "T2M_MAX": t.temperature_2m_max, "T2M_MIN": t.temperature_2m_min, "RH2M": t.relative_humidity_2m_mean,
                      "WS2M": a.wind_speed_10m_max, "RAD": a.shortwave_radiation_sum, "RAIN": a.precipitation_sum})
    d["vpd"] = (svp(d.T2M_MAX) + svp(d.T2M_MIN)) / 2 - svp(d.T2M) * d.RH2M / 100
    d["YEAR"] = d.date.dt.year
    out = {}
    for s, months in STAGES.items():
        g = d[d.date.dt.month.isin(months)].groupby("YEAR")
        for name, col, how in [("tmean", "T2M", "mean"), ("tmax", "T2M_MAX", "mean"), ("vpd", "vpd", "mean"), ("rh", "RH2M", "mean"), ("wind", "WS2M", "mean"), ("rad", "RAD", "mean"), ("rain", "RAIN", "sum")]:
            v = getattr(g[col], how)()
            out[f"{s}_{name}"] = v.where(g[col].count() >= 0.95 * g.size())
    return pd.DataFrame(out)[WEATHER]


def anomalies(raw):
    t = raw.copy()
    for c in [c for c in WEATHER if c.endswith("rain")]:
        t[c] = np.log1p(t[c])
    ref = t[t.index.get_level_values("harvest_year").to_series().between(*REF).to_numpy()]
    g = ref.groupby("region")
    z = (t - g.mean().reindex(t.index, level="region")) / g.std(ddof=0).reindex(t.index, level="region")
    keep = z.index.get_level_values("harvest_year").isin(YEARS)
    assert z[keep].notna().all().all() and np.isfinite(z[keep]).all().all()
    return z[keep]


if __name__ == "__main__":
    sites = pd.read_csv(ROOT / "date_palm_study/sites.csv")
    wx = {"era5": []}
    # The daily quota of the free API allows only about 23 files a day, so ERA5 is fetched for all sites first and ERA5-Land second.
    # ERA5-Land is dropped (not reported) if its pass cannot finish; the ERA5 run does not depend on it.
    A = {s.site: fetch(s.site, s.lat, s.lon, "era5") for s in sites.itertuples()}
    print("era5 complete", flush=True)
    try:
        B = {s.site: fetch(s.site, s.lat, s.lon, "era5_land") for s in sites.itertuples()}
        wx["era5land"] = []
    except RuntimeError as e:
        print("era5_land incomplete, skipped:", e, flush=True); B = {}
    for s in sites.itertuples():
        a = A[s.site]; assert len(a) == 10958, (s.site, len(a))
        for k, bb in (("era5", None), ("era5land", B.get(s.site))):
            if k in wx:
                assert bb is None or len(bb) == 10958
                wx[k].append(seasonal(a, bb).rename_axis("harvest_year").reset_index().assign(region=s.region))
    nasa = pd.read_csv(ROOT / "date_palm_study/weather_anomalies.csv").set_index(["region", "harvest_year"])
    rows = []
    for k, v in wx.items():
        raw = pd.concat(v).groupby(["region", "harvest_year"])[WEATHER].mean()
        z = anomalies(raw)
        z.round(5).to_csv(OUT / f"weather_anomalies_{k}.csv")
        j = z.join(nasa, rsuffix="_nasa", how="inner")
        for c in WEATHER:
            rows.append({"source": k, "variable": c, "corr_with_nasa_power": float(np.corrcoef(j[c], j[c + "_nasa"])[0, 1])})
    pd.DataFrame(rows).to_csv(OUT / "correlation_with_nasa.csv", index=False, float_format="%.6g")  # the paper rounds once, from these digits
    print(pd.DataFrame(rows).pivot(index="variable", columns="source", values="corr_with_nasa_power").round(2))
