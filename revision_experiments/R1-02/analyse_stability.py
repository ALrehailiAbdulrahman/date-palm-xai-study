"""R1-02, R1-03, R1-20, R1-40a, R2-04, R2-05: decision rules and overlap from the saved refits (refits_<anchor>[_subsample].npz).

  .venv/Scripts/python.exe revision_experiments/R1-02/analyse_stability.py last1 [subsample]
Outputs (in this folder, suffix = anchor and variant):
  factor_table_<tag>.csv   per model and factor: top-5 share (year in / out), direction, shuffled maxima, rule flags (fixed-anchor Table S5)
  rule_power_<tag>.csv     share of known-driver sets in which each known driver (and either) passes the rule; false-stable rates for shuffled sets
  overlap_<tag>.csv        mean pairwise top-5 overlap (year excluded and included) per set, with a bootstrap interval over the refits for the real data
  overlap_summary_<tag>.csv  medians over sets of each kind and the number of sets at least as stable as the real data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
TOP = 5
KNOWN = ("dv_tmax", "fl_rain")
tag = sys.argv[1] if len(sys.argv) > 1 else "last1"
variant = sys.argv[2] if len(sys.argv) > 2 else ""
tag = tag + (f"_{variant}" if variant else "")
z = np.load(OUT / f"refits_{tag}.npz", allow_pickle=True)
F = [str(f) for f in z["factors"]]
YEAR = F.index("harvest_year")
sets = sorted({k.split("|")[0] for k in z.files if "|imp" in k})
kind = lambda n: "data" if n == "data" else n.rstrip("0123456789").rstrip("_")
SHUF = [n for n in sets if kind(n) == "shuffled"]
SHUF19 = SHUF[:19]
rng = np.random.default_rng(20261217)


def tops(imp, exclude_year):
    """imp: refits x factors -> boolean refits x factors (among the five leading)."""
    imp = imp.copy()
    if exclude_year:
        imp[:, YEAR] = -np.inf
    r = np.argsort(-imp, axis=1, kind="stable")[:, :TOP]
    t = np.zeros(imp.shape, bool)
    np.put_along_axis(t, r, True, axis=1)
    return t


def freq_dir(n, m, exclude_year):
    imp, d = z[f"{n}|{m}|imp"][1:], z[f"{n}|{m}|dir"][1:]
    return tops(imp, exclude_year).mean(0), np.maximum((d > 0).mean(0), (d < 0).mean(0))


def pair_jaccard(t):
    u = t.astype(int)
    inter = u @ u.T
    return inter / (2 * TOP - inter)


# ---------------------------------------------------------------- factor table for the real data (fixed-anchor Table S5)
rows = []
for m in ("rf", "ridge"):
    for ex in (False, True):
        fr, dr = freq_dir("data", m, ex)
        sh = np.array([freq_dir(n, m, ex)[0] for n in SHUF])
        for i, f in enumerate(F):
            if ex and i == YEAR:
                continue
            rows.append(dict(model=m, year_excluded=ex, factor=f, top5=fr[i], direction=dr[i], shuffled_max19=sh[:19, i].max(), shuffled_max39=sh[:, i].max(), shuffled_mean39=sh[:, i].mean(),
                             stable19=bool(fr[i] >= .8 and dr[i] >= .9 and fr[i] > sh[:19, i].max()), stable39=bool(fr[i] >= .8 and dr[i] >= .9 and fr[i] > sh[:, i].max()),
                             passes_first_two=bool(fr[i] >= .8 and dr[i] >= .9)))
pd.DataFrame(rows).to_csv(OUT / f"factor_table_{tag}.csv", index=False, float_format="%.4g")

# ---------------------------------------------------------------- power and false-positive rate of the rule
pw = []
for m in ("rf", "ridge"):
    for ex in (False, True):
        fs = {n: freq_dir(n, m, ex) for n in sets}
        shuf_freq = np.array([fs[s][0] for s in SHUF])
        for k in ("known60", "known90"):
            grp = [n for n in sets if kind(n) == k]
            if not grp:
                continue
            for rule_name, rule in (("paper rule (19 shuffled sets)", "r19"), ("shuffled maximum over 39 sets", "r39"), ("top-5 share >= 80% and direction >= 90% only", "two"),
                                    ("calibrated: permutation p <= 0.05 over 39 shuffled sets, plus the two conditions", "cal")):
                hit = {f: [] for f in KNOWN}
                for n in grp:
                    fr, dr = fs[n]
                    for f in KNOWN:
                        i = F.index(f)
                        base = fr[i] >= .8 and dr[i] >= .9
                        if rule == "r19":
                            ok = base and fr[i] > shuf_freq[:19, i].max()
                        elif rule == "r39":
                            ok = base and fr[i] > shuf_freq[:, i].max()
                        elif rule == "two":
                            ok = base
                        else:
                            ok = base and (1 + (shuf_freq[:, i] >= fr[i]).sum()) / (1 + len(SHUF)) <= 0.05
                        hit[f].append(ok)
                a, b = (np.array(hit[f]) for f in KNOWN)
                pw.append(dict(model=m, year_excluded=ex, sets=k, rule=rule_name, n_sets=len(grp), dv_tmax_passes=a.mean(), fl_rain_passes=b.mean(), either_passes=(a | b).mean(), both_pass=(a & b).mean()))
        # shuffled sets: any factor passes (the shuffled maximum is taken over the other shuffled sets)
        for rule_name, oth in (("paper rule (other shuffled sets)", True), ("top-5 share >= 80% and direction >= 90% only", False)):
            ok = []
            for j, n in enumerate(SHUF):
                fr, dr = fs[n]
                good = (fr >= .8) & (dr >= .9)
                if oth:
                    good &= fr > np.delete(shuf_freq, j, axis=0).max(0)
                if ex:
                    good[YEAR] = False
                ok.append(good.any())
            pw.append(dict(model=m, year_excluded=ex, sets="shuffled", rule=rule_name, n_sets=len(SHUF), any_factor_passes=float(np.mean(ok))))
        can = shuf_freq.max(0) < .8
        if ex:
            can = np.delete(can, YEAR)
        pw.append(dict(model=m, year_excluded=ex, sets="factors", rule="share of factors whose shuffled maximum (39 sets) is below 80%, so that condition 3 can be met", n_sets=len(can), any_factor_passes=float(can.mean())))
pd.DataFrame(pw).to_csv(OUT / f"rule_power_{tag}.csv", index=False, float_format="%.4g")

# ---------------------------------------------------------------- overlap between refits
ov = []
for m in ("rf", "ridge"):
    for n in sets:
        for ex in (True, False):
            t = tops(z[f"{n}|{m}|imp"][1:], ex)
            j = pair_jaccard(t)
            row = dict(set=n, kind=kind(n), model=m, year_excluded=ex, overlap=j[np.triu_indices(len(t), 1)].mean())
            if n == "data":  # interval over the refits: resample the refits with replacement and drop pairs of identical draws
                bs = []
                for _ in range(2000):
                    idx = rng.choice(len(t), len(t))
                    iu = np.triu_indices(len(idx), 1)
                    keep = idx[iu[0]] != idx[iu[1]]
                    bs.append(j[np.ix_(idx, idx)][iu][keep].mean())
                row["boot_lo"], row["boot_hi"] = np.percentile(bs, [2.5, 97.5])
            ov.append(row)
ov = pd.DataFrame(ov)
ov.to_csv(OUT / f"overlap_{tag}.csv", index=False, float_format="%.4g")
sm = []
for m in ("rf", "ridge"):
    for ex in (True, False):
        g = ov[(ov.model == m) & (ov.year_excluded == ex)]
        d = g[g.kind == "data"].iloc[0]
        r = dict(model=m, year_excluded=ex, real=d.overlap, real_lo=d.boot_lo, real_hi=d.boot_hi)
        for k in ("shuffled", "known60", "known90"):
            h = g[g.kind == k].overlap
            if not len(h):
                continue
            r.update({f"{k}_median": h.median(), f"{k}_min": h.min(), f"{k}_max": h.max(), f"{k}_n_at_least_real": int((h >= d.overlap - 1e-12).sum()), f"{k}_n": len(h)})
        sm.append(r)
sm = pd.DataFrame(sm)
sm.to_csv(OUT / f"overlap_summary_{tag}.csv", index=False, float_format="%.4g")
print(sm.round(3).T.to_string())
print(pd.DataFrame(pw).round(2).to_string())
