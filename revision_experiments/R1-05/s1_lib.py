"""Pooling of panel-level log RMSE ratios (Study 1) with the paper's estimator and with dependence-aware alternatives.

Panel effect: 0.5*log(MSE_model/MSE_reference) over all test rows of the panel (log RMSE ratio), as in
rerun_39_panels/research/robustness20261008/reanalysis.py. Its standard error is the delete-one-season jackknife of that paper.
"""
import numpy as np, pandas as pd
from scipy import stats, optimize


def panel_effect(frame, model, ref):
    """frame has harvest_year, yield_t_ha and prediction columns. Returns effect, jackknife SE, pseudo-values by season, n rows."""
    f = frame[np.isfinite(frame[model]) & np.isfinite(frame[ref])]
    e_m, e_r = (f[model] - f.yield_t_ha) ** 2, (f[ref] - f.yield_t_ha) ** 2
    g = pd.DataFrame({"t": f.harvest_year, "m": e_m, "r": e_r}).groupby("t").sum()
    n = len(g)
    theta = 0.5 * np.log(g.m.sum() / g.r.sum())
    jack = np.array([0.5 * np.log((g.m.sum() - g.m.iloc[i]) / (g.r.sum() - g.r.iloc[i])) for i in range(n)])
    se = float(np.sqrt((n - 1) / n * np.sum((jack - jack.mean()) ** 2)))
    pseudo = n * theta - (n - 1) * jack
    return float(theta), se, pd.Series(pseudo, index=g.index), len(f)


def dl(y, se):
    y, v = np.asarray(y, float), np.asarray(se, float) ** 2
    w = 1 / v; fixed = np.sum(w * y) / np.sum(w); q = float(np.sum(w * (y - fixed) ** 2)); k = len(y)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 else 0.0
    ws = 1 / (v + tau2); mu = float(np.sum(ws * y) / np.sum(ws)); s = float(np.sqrt(1 / np.sum(ws)))
    return {"mu": mu, "se": s, "tau2": tau2, "w": ws, "k": k}


def pct(mu, lo, hi):
    return tuple(100 * (np.exp(v) - 1) for v in (mu, lo, hi))


def est_dl(y, se):
    r = dl(y, se)
    return r["mu"], r["mu"] - 1.96 * r["se"], r["mu"] + 1.96 * r["se"]


def est_hk(y, se):
    """Hartung-Knapp interval around the DerSimonian-Laird mean."""
    r = dl(y, se); y = np.asarray(y, float); k = len(y)
    q = np.sum(r["w"] * (y - r["mu"]) ** 2) / (k - 1)
    s = np.sqrt(q / np.sum(r["w"])); t = stats.t.ppf(0.975, k - 1)
    return r["mu"], r["mu"] - t * s, r["mu"] + t * s


def est_unweighted(y):
    y = np.asarray(y, float); m, s = y.mean(), y.std(ddof=1) / np.sqrt(len(y)); t = stats.t.ppf(0.975, len(y) - 1)
    return m, m - t * s, m + t * s


def est_country_rve(y, se, country):
    """Random-effects mean with country-clustered (CR1) robust variance, t with (countries-1) df."""
    r = dl(y, se); y = np.asarray(y, float); w = r["w"]; c = pd.Series(country).to_numpy()
    u = pd.Series(w * (y - r["mu"])).groupby(c).sum().to_numpy()
    C = len(u); v = (C / (C - 1)) * np.sum(u ** 2) / np.sum(w) ** 2; t = stats.t.ppf(0.975, C - 1)
    return r["mu"], r["mu"] - t * np.sqrt(v), r["mu"] + t * np.sqrt(v)


def est_threelevel(y, se, country):
    """REML three-level model: panel within country, known sampling variances. Wald t interval with (countries-1) df."""
    y = np.asarray(y, float); v = np.asarray(se, float) ** 2; c = pd.Series(country).to_numpy()
    groups = [np.where(c == g)[0] for g in np.unique(c)]

    def parts(theta):
        tc2, tp2 = np.exp(theta)
        A = B = 0.0; logdet = 0.0; Vi = []
        for ix in groups:
            V = tc2 * np.ones((len(ix), len(ix))) + np.diag(tp2 + v[ix])
            Vinv = np.linalg.inv(V); one = np.ones(len(ix))
            A += one @ Vinv @ one; B += one @ Vinv @ y[ix]; logdet += np.linalg.slogdet(V)[1]; Vi.append(Vinv)
        mu = B / A
        q = sum((y[ix] - mu) @ Vinv @ (y[ix] - mu) for ix, Vinv in zip(groups, Vi))
        return mu, A, logdet, q

    def nll(theta):
        mu, A, logdet, q = parts(theta)
        return 0.5 * (logdet + np.log(A) + q)
    best = min((optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 2000}) for x0 in ([-4, -4], [-2, -2], [-6, -2], [-2, -6])), key=lambda r: r.fun)
    mu, A, *_ = parts(best.x); se_mu = 1 / np.sqrt(A); t = stats.t.ppf(0.975, len(groups) - 1)
    return mu, mu - t * se_mu, mu + t * se_mu, {"tau_country": float(np.sqrt(np.exp(best.x[0]))), "tau_panel": float(np.sqrt(np.exp(best.x[1])))}


def est_twoway_rve(y, se, country, pseudo, panels):
    """Two-way (country and calendar season) cluster-robust variance of the random-effects mean, from jackknife pseudo-values.
    pseudo: dict panel -> Series(season -> pseudo value). Each panel effect is the mean of its pseudo values, so influence of
    observation (panel, season) on the pooled mean is w_p * (pseudo_ps - mu) / n_p / sum(w). t with min(clusters)-1 df."""
    r = dl(y, se); w = r["w"]; mu = r["mu"]; W = w.sum()
    rows = []
    for p, wp, c in zip(panels, w, country):
        ps = pseudo[p]
        for s, v_ in ps.items():
            rows.append((c, s, wp * (v_ - mu) / len(ps) / W))
    u = pd.DataFrame(rows, columns=["c", "s", "u"])
    vc = (u.groupby("c").u.sum() ** 2).sum(); vs = (u.groupby("s").u.sum() ** 2).sum(); vcs = (u.u ** 2).sum()
    Cc, Cs = u.c.nunique(), u.s.nunique()
    v = max(vc * Cc / (Cc - 1) + vs * Cs / (Cs - 1) - vcs, 1e-12)
    t = stats.t.ppf(0.975, min(Cc, Cs) - 1)
    return mu, mu - t * np.sqrt(v), mu + t * np.sqrt(v)


def est_country_bootstrap(y, se, country, B=2000, seed=42):
    rng = np.random.default_rng(seed); y = np.asarray(y, float); se = np.asarray(se, float); c = pd.Series(country).to_numpy()
    cs = np.unique(c); idx = {g: np.where(c == g)[0] for g in cs}; out = []
    for _ in range(B):
        pick = np.concatenate([idx[g] for g in rng.choice(cs, len(cs))]); out.append(dl(y[pick], se[pick])["mu"])
    return dl(y, se)["mu"], *np.percentile(out, [2.5, 97.5])


def sign_test(effects):
    e = np.asarray(effects); wins = int((e < 0).sum()); n = len(e)
    return wins, n, float(stats.binomtest(wins, n, 0.5).pvalue)
