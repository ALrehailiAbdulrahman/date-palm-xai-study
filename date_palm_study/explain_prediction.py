"""One prediction with its uncertainty and a plain-language explanation (thesis Objective 4).

python date_palm_study/explain_prediction.py Qassim 2010     region and harvest year (2007 to 2011)
python date_palm_study/explain_prediction.py --check         compares all predictions with the saved results
"""
import sys

import numpy as np
import pandas as pd

from explain import lime_values, shap_values
from figures import NAMES
from models import FIRST_TRAIN, HERE, SOIL, TESTS, add_history, load, make, tune

OUT = HERE / "results"
ANCHOR = {"last1": "last year's yield", "last5": "the mean of the last five years", "all": "the mean of all earlier years"}


def data():
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    return add_history(d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")), ["harvest_year", *SOIL, *weather]


def predict(d, cols, region, year):
    """Random Forest prediction from earlier years only, with the SHAP value of every factor in t/ha."""
    tr, te = d[d.harvest_year.between(FIRST_TRAIN, year - 1)], d[(d.harvest_year == year) & (d.region == region)]
    s = tune(tr, cols, "rf")
    m = make("rf", s["params"]).fit(tr[cols].to_numpy(), tr.y - tr[s["anchor"]])
    v = s["shrink"] * shap_values(m, "rf", tr[cols].to_numpy(float), te[cols].to_numpy(float))[0]
    start = float(te[s["anchor"]].iloc[0])
    return start + s["shrink"] * float(m.predict(te[cols].to_numpy())[0]), start, s["anchor"], pd.Series(v, cols), (m, tr[cols].to_numpy(float), te[cols].to_numpy(float), s["shrink"])


def report(region, year):
    d, cols = data()
    if region not in set(d.region) or year not in TESTS:
        sys.exit(f"Choose a region from {', '.join(sorted(d.region.unique()))} and a year from {TESTS[0]} to {TESTS[-1]}.")
    pred, start, anchor, v, (m, X, T, shrink) = predict(d, cols, region, year)
    lv, fit = lime_values(m, X, T, 0)  # same seed and scale as the main analysis in explain.py
    lv = pd.Series(shrink * lv[0], cols)
    p = pd.read_csv(OUT / "predictions_offset+0.csv")
    e = (p.y - p.rf_full)[p.harvest_year != year]
    lo, hi = pred + e.quantile([0.1, 0.9])
    f = pd.read_csv(OUT / "explain_factors.csv").query("model == 'rf' and method == 'shap'").set_index("factor")
    print(f"{region}, harvest year {year}\n\nPredicted yield: {pred:.2f} t/ha (likely range {lo:.2f} to {hi:.2f}, from the errors in the other test years)")
    print(f"Starting value:  {start:.2f} t/ha ({ANCHOR[anchor]})\nChange added by the model: {pred - start:+.2f} t/ha\n\nLargest contributions to that change, compared with the average training row:")
    for c in v.abs().sort_values(ascending=False).index[:5]:
        print(f"  {NAMES[c]:<26}{v[c]:+.3f} t/ha   among the top five in {f.top5_frequency[c]:.0%} of refits: {'stable' if f.stable[c] else 'NOT stable'}")
    print(f"\nLIME explanation of the same row (local linear fit to the model, R2 {fit[0]:.2f}):")
    for c in lv.abs().sort_values(ascending=False).index[:5]:
        print(f"  {NAMES[c]:<26}{lv[c]:+.3f} t/ha")
    print("\nWARNING: this model did not predict better than last year's yield, so the contributions describe the model and not the crop."
          + ("" if f.stable.any() else "\nWARNING: no factor was stable when the model was refitted. Do not base farm decisions on this list."))


def check():
    d, cols = data()
    p = pd.read_csv(OUT / "predictions_offset+0.csv").set_index(["region", "harvest_year"]).rf_full
    for year in TESTS:
        for region in ("Qassim", "Tabuk"):
            assert np.isclose(predict(d, cols, region, year)[0], p[region, year], atol=1e-4), (region, year)
    print("ok: predictions match the saved results")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) == 3 and sys.argv[2].isdigit():
        report(sys.argv[1], int(sys.argv[2]))
    else:
        sys.exit(__doc__)
