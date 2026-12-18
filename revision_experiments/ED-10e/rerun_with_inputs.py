"""ED-10b..g, R2-12, R3-12, R3-13: rerun the main test of Study 2 with another climate source and/or additional region-year input columns.

  .venv/Scripts/python.exe revision_experiments/ED-10e/rerun_with_inputs.py --label era5 --climate revision_experiments/ED-10e/weather_anomalies_era5.csv
  .venv/Scripts/python.exe revision_experiments/ED-10e/rerun_with_inputs.py --label ndvi --extra path/to/region_year_inputs.csv

--climate: csv with columns region, harvest_year and the 11 standardized climate variables (as date_palm_study/weather_anomalies.csv).
--extra:   csv with columns region, harvest_year and any number of numeric columns, one row per region and harvest year 1999-2011 (11 regions);
           the columns are added to the inputs of the models with all inputs ('full'); the controls are unchanged. Standardize them per region
           with the 1984-1998 (or earlier) mean before use, as for the climate variables, or the models see raw levels.
Everything else is the pipeline of the paper: rolling origin (test years 2007-2011), anchor and settings chosen inside the training years,
four baselines, four models, year-only and year-and-soil controls, rules for skill and climate skill (with and without the year-only control).
Designs: levels (climate of the harvest year) and diff (change from the year before). Anchor choice: free (planned) and last year's yield (fixed).
Output: rerun_<label>.csv in this folder.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "date_palm_study"))
import models
from common_anchor import differences, scores
from models import HERE, SOIL, load, skill
OUT = Path(__file__).resolve().parent
FREE = models.ANCHORS


def differences_of(x, inputs, full):
    """Change of every input from the year before in the same region, from the full series `full` (it needs the year before the first test row).
    The paper's own differences() reads date_palm_study/weather_anomalies.csv, which would silently ignore another climate source."""
    w = full.sort_values(["region", "harvest_year"]).copy()
    assert (w.groupby("region").harvest_year.diff().dropna() == 1).all(), "years of the input series are not consecutive"
    w[inputs] = w.groupby("region")[inputs].diff()
    q = x.drop(columns=inputs).merge(w[["region", "harvest_year", *inputs]], on=["region", "harvest_year"], validate="1:1")
    assert q[inputs].notna().all().all(), "the diff design needs the inputs of the year before the first harvest year (1998) as well"
    return q


def evaluate_design(x, weather, design, anchors, full=None):
    q = (differences(x, weather) if full is None else differences_of(x, weather, full)) if design == "diff" else x
    d, preds, used, out, rules = scores(q, weather, ("rf", "xgb", "ridge", "svr"), anchors)
    rows = []
    for k, v in out.items():
        if k.startswith("baseline") or k.endswith(("_full", "_year", "_year_soil")):
            rows.append({"design": design, "anchor": "free" if anchors == FREE else "last year", "method": k, "rmse": v["rmse"]})
    for k in ("rf", "xgb", "ridge", "svr"):
        v1 = rules[k]["weather_skill"]
        v2 = v1 and skill(d, preds[k, "full"], {"year": preds[k, "year"]})[0]
        rows.append({"design": design, "anchor": "free" if anchors == FREE else "last year", "method": f"{k}_climate_skill", "rmse": np.nan, "rule_without_year_only_control": bool(v1), "rule_with_year_only_control": bool(v2)})
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--label", required=True); a.add_argument("--climate"); a.add_argument("--extra")
    a = a.parse_args()
    d, weather = load()
    full = None  # series of all inputs for the diff design; None keeps the paper's differences() (saved NASA POWER anomalies)
    if a.climate:
        w = pd.read_csv(a.climate)
        full = w[["region", "harvest_year", *weather]].copy()
        d = d.drop(columns=weather).merge(w[["region", "harvest_year", *weather]], on=["region", "harvest_year"], validate="1:1")
        assert len(d) == 143 and d[weather].notna().all().all()
    inputs = list(weather)
    if a.extra:
        e = pd.read_csv(a.extra)
        extra = [c for c in e.columns if c not in ("region", "harvest_year")]
        d = d.merge(e, on=["region", "harvest_year"], validate="1:1")
        assert len(d) == 143 and d[extra].notna().all().all()
        inputs += extra
        if full is None:
            full = pd.read_csv(HERE / "weather_anomalies.csv")[["region", "harvest_year", *weather]]
        full = full.merge(e, on=["region", "harvest_year"], how="left")
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    rows = []
    for design in ("levels", "diff"):
        for anchors in (FREE, ("last1",)):
            rows += evaluate_design(x, inputs, design, anchors, full)
            print(a.label, design, "free" if anchors == FREE else "last1", "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"rerun_{a.label}.csv", index=False, float_format="%.5g")
