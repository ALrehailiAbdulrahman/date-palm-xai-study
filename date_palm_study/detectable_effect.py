"""How large must a climate effect on top of the real yields be for the skill rule to find it? Rules: part E, last section of DEVIATIONS.md.

python date_palm_study/detectable_effect.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common_anchor import FREE, differences, scores
from explain import MAIN
from models import HERE, load
from panel_comparison import OUT


def with_effect(x, weather, size, rng):
    """Adds the sum of two random climate variables with random signs, scaled to a standard deviation of size t/ha."""
    pair = rng.choice(weather, 2, replace=False)
    e = x[pair].to_numpy() @ rng.choice([-1, 1], 2)
    return x.assign(y=x.y + size * (e - e.mean()) / e.std())


def one(x, weather, size, i, diff):
    g = with_effect(x, weather, size, np.random.default_rng([31, i]))
    r = scores(differences(g, weather) if diff else g, weather, MAIN, ("last1",) if diff else FREE)[4]
    return {"effect_sd_t_ha": size, "weather_differences": diff, **{k: r[k]["weather_skill"] for k in MAIN}, "either": any(r[k]["weather_skill"] for k in MAIN)}


if __name__ == "__main__":
    d, weather = load()
    y = pd.read_csv(HERE / "regional_yield.csv").rename(columns={"yield_t_ha": "y"})
    x = d.merge(y[["region", "harvest_year", "y"]], on=["region", "harvest_year"], validate="1:1")
    assert np.isclose((with_effect(x, weather, 0.5, np.random.default_rng(0)).y - x.y).std(ddof=0), 0.5)
    r = pd.DataFrame(Parallel(n_jobs=10)(delayed(one)(x, weather, s, i, f) for s in (0.25, 0.5, 1.0, 1.5) for i in range(24) for f in (False, True)))
    t = r.groupby(["effect_sd_t_ha", "weather_differences"]).mean()
    t.to_csv(OUT / "anchor_detectable_effect.csv", float_format="%.4g")
    print(t)
