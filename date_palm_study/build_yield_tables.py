"""Phase 1: build the date palm yield and coverage tables from date_palm_raw/. Run: python date_palm_study/build_yield_tables.py"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "date_palm_raw", Path(__file__).resolve().parent
SHORT_TON = 0.90718474  # FEWS NET multiplied figures already in tonnes by this factor (see PHASE_1_DATA_DECISION.md)
FIRST_CONSISTENT = 1999  # first harvest year after the area level break
MIN_AREA_HA = 500  # regions that never reach this area are too small to model

NAMES = {"Al Hudud ash Shamaliya": "Northern Borders", "Al-Baha": "Al-Baha", "Al-Jouf": "Al-Jouf", "Aseer": "Asir",
         "Ash Sharqiyah": "Eastern Region", "Hail": "Hail", "Jazan": "Jazan", "Madinah": "Madinah", "Makkah": "Makkah",
         "Najran": "Najran", "Qaseem": "Qassim", "Riyadh": "Riyadh", "Tabouk": "Tabuk"}
# GASTAT bulletins 2018 (Table 24) and 2019 (Table 23): production in tonnes, fruitful trees
TREES = {2017: {"Riyadh": (400081, 6274986), "Makkah": (51205, 908877), "Madinah": (197207, 3455389), "Qassim": (336794, 5698450),
                "Eastern Region": (185856, 3037312), "Asir": (53245, 974166), "Tabuk": (53068, 875438), "Hail": (95057, 1705500),
                "Northern Borders": (221, 5007), "Jazan": (105, 3655), "Najran": (15859, 276846), "Al-Baha": (2940, 68206),
                "Al-Jouf": (35868, 340506)},
         2018: {"Riyadh": (402411.6, 6290624), "Makkah": (59825.5, 1044284), "Madinah": (213668.3, 3812367),
                "Qassim": (372827.1, 6187301), "Eastern Region": (213515.9, 3431533), "Asir": (55209.7, 983955),
                "Tabuk": (50639.0, 875468), "Hail": (97390.3, 1740970), "Northern Borders": (401.7, 9001), "Jazan": (131.1, 3813),
                "Najran": (27180.3, 391492), "Al-Baha": (3351.8, 71216), "Al-Jouf": (43203.4, 798649)}}
TREE_TOTALS = {2017: (1427506, 23951505), 2018: (1539755.8, 25640675)}

# national series
z = zipfile.ZipFile(RAW / "Production_Crops_Livestock_E_Asia.zip")
fao = pd.read_csv(z.open("Production_Crops_Livestock_E_Asia.csv"), encoding_errors="replace", low_memory=False)
fao = fao[(fao["Area"] == "Saudi Arabia") & (fao["Item"] == "Dates")].set_index("Element")
years = range(1984, 2025)
nat = pd.DataFrame({"harvest_year": years,
                    "area_ha": [fao.loc["Area harvested", f"Y{y}"] for y in years],
                    "production_t": [fao.loc["Production", f"Y{y}"] for y in years],
                    "fao_flag": [fao.loc["Production", f"Y{y}F"] for y in years]})
nat["yield_t_ha"] = nat.production_t / nat.area_ha
nat["note"] = ""
nat.loc[nat.harvest_year == 1999, "note"] = "area level break"
nat.loc[nat.harvest_year == 2014, "note"] = "area from 2015 census; production equals area x the 2009 yield"
nat.loc[nat.harvest_year.between(2015, 2017), "note"] = "ministry yearbook gives a lower value and marks it as an estimate"
nat.loc[nat.harvest_year == 2019, "note"] = "same production as GASTAT reports for 2018"
nat.loc[nat.harvest_year == 2023, "note"] = "area level break"
fn = nat.set_index("harvest_year")
assert abs(fn.production_t[2014] / fn.area_ha[2014] - fn.production_t[2009] / fn.area_ha[2009]) < 1e-3
assert abs(fn.production_t[2019] - TREE_TOTALS[2018][0]) < 1

# regional series
r = pd.read_csv(RAW / "fewsnet_saudi_crops.csv", encoding="utf-8-sig", low_memory=False)
r = r[r["product"] == "Date (unspecified)"].copy()
r["label_year"] = r.season_year.str[-4:].astype(int)
assert (r.season_date.str[:7] == r.label_year.astype(str) + "-02").all()  # season ends in February of the label year
assert not r.duplicated(["admin_1", "label_year", "indicator"]).any() and r.value.gt(0).all()
p = r.pivot(index=["admin_1", "label_year"], columns="indicator", values="value").reset_index()
p["region"] = p.admin_1.map(NAMES)
p["harvest_year"] = p.label_year - 1  # agricultural year March to February, dates are picked in its first calendar year
p = p.rename(columns={"Area Harvested": "area_ha", "Quantity Produced": "production_t_fewsnet", "Yield": "yield_fewsnet"})
p["production_t"] = p.production_t_fewsnet / SHORT_TON
p["yield_t_ha"] = p.production_t / p.area_ha
p["consistent_period"] = p.harvest_year >= FIRST_CONSISTENT
p["large_enough"] = p.groupby("region").area_ha.transform("max") >= MIN_AREA_HA
p["yield_change_pct"] = p.sort_values("harvest_year").groupby("region").yield_t_ha.pct_change() * 100

assert p.shape[0] == 13 * 16 and p.notna().drop(columns="yield_change_pct").all().all()
assert ((p.yield_fewsnet - p.production_t_fewsnet / p.area_ha).abs() < 0.0051).all()
tot = p.groupby("harvest_year")[["area_ha", "production_t"]].sum()
ratio = tot / fn.loc[tot.index, ["area_ha", "production_t"]].astype(float)
assert ratio.sub(1).abs().lt(0.005).all().all(), ratio  # corrected regional totals reproduce FAOSTAT
# The 2017 bulletin's fruitful-tree column is 327,167 below its own printed total (Al-Jouf is the likely row). Kept as published.
SOURCE_GAP = {(2017, 1): 327167}
for y, t in TREES.items():
    for i in (0, 1):
        assert abs(TREE_TOTALS[y][i] - sum(v[i] for v in t.values()) - SOURCE_GAP.get((y, i), 0)) < 3

tree = pd.DataFrame([(k, y, q, n, 1000 * q / n) for y, t in TREES.items() for k, (q, n) in t.items()],
                    columns=["region", "harvest_year", "production_t", "fruitful_trees", "yield_kg_per_fruitful_tree"])

tree["note"] = ["fruitful trees doubtful in source" if (k, y) == ("Al-Jouf", 2017) else "" for k, y in zip(tree.region, tree.harvest_year)]

grid = pd.DataFrame("missing", index=sorted(NAMES.values()), columns=range(1984, 2026))
for x in p.itertuples():
    grid.loc[x.region, x.harvest_year] = "reported" if x.consistent_period else "reported, before area break"
for x in tree.itertuples():
    grid.loc[x.region, x.harvest_year] = "reported per tree only"

cols = ["region", "harvest_year", "label_year", "area_ha", "production_t", "yield_t_ha", "yield_change_pct",
        "production_t_fewsnet", "yield_fewsnet", "consistent_period", "large_enough"]
p[cols].sort_values(["region", "harvest_year"]).to_csv(OUT / "regional_yield.csv", index=False, float_format="%.6g")
nat.to_csv(OUT / "national_series.csv", index=False, float_format="%.8g")
tree.to_csv(OUT / "regional_trees_2017_2018.csv", index=False, float_format="%.6g")
grid.to_csv(OUT / "coverage.csv", index_label="region")

u = p[p.consistent_period & p.large_enough]
n = u.groupby("region").harvest_year.nunique()
print(f"Usable: {len(n)} regions x {n.min()}-{n.max()} years = {len(u)} rows, harvest {u.harvest_year.min()}-{u.harvest_year.max()}")
print("Left out as too small:", sorted(set(p.region) - set(n.index)))
print("Decision:", "A (regional)" if (n >= 13).sum() >= 10 else "B (national)")
print("Regional / FAOSTAT totals, min and max:\n", ratio.agg(["min", "max"]))
print("Yield changes above 40% in one year, usable rows:")
print(u[u.yield_change_pct.abs() > 40][["region", "harvest_year", "yield_t_ha", "yield_change_pct"]].round(1).to_string(index=False))
