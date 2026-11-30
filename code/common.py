"""Shared data loading, objective functions and optimisation helpers.

TIME UNIT: days, everywhere. Viral loads are log10 throughout: culture titer
per mL for the cold studies, RNA copies per mL for SARS-CoV-2.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 12345
TITER_LOD = 0.5        # cold studies: smallest positive culture titer, log10 per mL
# the smallest positive titer differs between the studies
TITER_LODS = {"RV39 (PCS1)": 0.5, "RV-Hanks (PCS1)": 0.5, "RV39 (PCS3)": 0.7, "H1N1 (PMBC)": 0.67}
QPCR_LLOQ = 3.0        # SARS-CoV-2: lower limit of quantification, log10 copies/mL
QPCR_BELOW = 1.5       # value the study assigns to virus detected below that limit
MIN_SHED_DAYS = 2      # cold studies: keep people who shed on at least two days
REMDESIVIR = (1, 2, 3, 4, 5, 6)

GROUPS = {  # label: (study, virus)
    "RV39 (PCS1)": ("PCS1", "RV39"),
    "RV-Hanks (PCS1)": ("PCS1", "RV-Hanks"),
    "RV39 (PCS3)": ("PCS3", "RV39"),
    "H1N1 (PMBC)": ("PMBC", "H1N1"),
}
COVID = "SARS-CoV-2"
ALL_GROUPS = list(GROUPS) + [COVID]


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_cold(group, min_shed=MIN_SHED_DAYS):
    """One row per person and day for the infected participants of one cold
    study group who shed virus on at least `min_shed` days and have a titer and
    a symptom score on every day after inoculation."""
    study, virus = GROUPS[group]
    d = pd.read_csv(os.path.join(DATA, "common_cold", "common_cold_long.csv"))
    d = d[(d.study == study) & (d.virus == virus) & (d.infected == 1)]
    post = d[d.day > 0]
    shed = post.groupby("subject").titer.apply(lambda s: (s > 0).sum())
    full = post.groupby("subject")[["titer", "jackson_adj"]].apply(
        lambda g: g.notna().all().all())
    keep = shed.index[(shed >= min_shed) & full.reindex(shed.index)]
    return d[d.subject.isin(keep)].sort_values(["subject", "day"]).reset_index(drop=True)


def load_covid(untreated_only=False):
    """Killingley et al. (2022), long format: participant, series, day, value."""
    d = pd.read_csv(os.path.join(DATA, "killingley", "killingley_long.csv"))
    if untreated_only:
        d = d[~d.participant.isin(REMDESIVIR)]
    return d.assign(t=covid_time(d))


def covid_time(d):
    """Time since inoculation in days, from the plotted position.

    Swabs were taken every 12 h. The figure plots the morning swab of study
    day d at d and the evening swab at d + 0.75, and the times of the peaks
    reported in the paper (112 h and 148 h, plotted at 5 and 6.75) show that
    these were taken 24d - 8 h and 24d + 4 h after inoculation. The daily
    symptom total, plotted at d + 0.37, is placed midway between the two swabs
    of its day."""
    day = d.day.values
    study_day = np.floor(day + 0.1)
    evening = day - study_day > 0.5
    return np.where(d.series.values == "symptom", study_day - 1.0 / 12.0,
                    np.where(evening, study_day + 1.0 / 6.0, study_day - 1.0 / 3.0))


def covid_daily(d=None):
    """Daily nose log10 viral load paired with the daily symptom total.

    The morning and evening swabs of a study day are plotted at day + 0.0 and
    day + 0.75 and the symptom total at day + 0.37, so the study day of all
    three is floor(day + 0.1). The two swabs of a day are averaged, with the
    values the study assigns below the limit of quantification: 1.5 for virus
    detected and 0 for virus not detected."""
    d = load_covid() if d is None else d
    v = d[d.series == "nose_pcr"].assign(sday=lambda x: np.floor(x.day + 0.1).astype(int))
    s = d[d.series == "symptom"].assign(sday=lambda x: np.floor(x.day + 0.1).astype(int))
    v = v.groupby(["participant", "sday"]).value.mean().rename("logv").reset_index()
    s = s.rename(columns={"value": "symptom"})[["participant", "sday", "symptom"]]
    out = s.merge(v, on=["participant", "sday"])
    return out[out.sday >= 0].sort_values(["participant", "sday"]).reset_index(drop=True)


def paired(group):
    """Same-day viral load and symptom score for every person of a group:
    arrays subject, day, logv, s (post-inoculation days only for cold studies)."""
    if group == COVID:
        d = covid_daily()
        return (d.participant.values, d.sday.values.astype(float),
                d.logv.values, d.symptom.values.astype(float))
    d = load_cold(group)
    d = d[d.day > 0]
    return (d.subject.values, d.day.values.astype(float),
            d.titer.values, d.jackson_adj.values.astype(float))


# ----------------------------------------------------------------------------
# objective and model selection
# ----------------------------------------------------------------------------
def censored_residuals(model_log, obs_log, cens, lod):
    """Residuals on log10 viral load. A censored observation only says the
    true value is no higher than the detection limit, so it contributes a
    residual only when the model lies above the limit."""
    m = np.asarray(model_log, float)
    r = m - np.asarray(obs_log, float)
    r[cens] = np.maximum(m[cens] - lod, 0.0)
    return r


def aicc(ssr, n, K):
    """Least-squares AICc. K counts the estimated parameters; the +1 is the
    residual variance, which is also estimated. Undefined when n-K-2 <= 0."""
    if n - K - 2 <= 0:
        return np.nan
    return n * np.log(ssr / n) + 2 * (K + 1) * n / (n - K - 2)


def profile_threshold(ssr_min, n, level=0.95, df=1):
    """Likelihood-ratio confidence threshold for a least-squares fit with
    Gaussian errors and unknown variance: SSR <= SSR_min * exp(chi2/n)."""
    from scipy.stats import chi2
    return ssr_min * np.exp(chi2.ppf(level, df) / n)


def profile_threshold_F(ssr_min, n, p, level=0.95, df=1):
    """Finite-sample F threshold for a single-parameter profile interval:
    SSR <= SSR_min * [1 + F(df, n-p)/(n-p)]."""
    from scipy.stats import f as fdist
    dfe = n - p
    if dfe <= 0:
        return np.nan
    return ssr_min * (1.0 + fdist.ppf(level, df, dfe) / dfe)


# ----------------------------------------------------------------------------
# optimisation
# ----------------------------------------------------------------------------
def latin_hypercube(lo, hi, n, rng):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cuts = (np.arange(n)[:, None] + rng.random((n, len(lo)))) / n
    for j in range(len(lo)):
        cuts[:, j] = rng.permutation(cuts[:, j])
    return lo + cuts * (hi - lo)


def polish(obj, x, f=np.inf, rounds=4, maxiter=4000, fatol=1e-12, xatol=1e-10):
    """Nelder-Mead restarted from its own optimum until it stops improving,
    because a collapsed simplex otherwise stalls early."""
    for _ in range(rounds):
        r = minimize(obj, x, method="Nelder-Mead",
                     options=dict(maxiter=maxiter, maxfev=maxiter, fatol=fatol, xatol=xatol))
        if r.fun >= f - 1e-13:
            if r.fun < f:
                x, f = r.x, r.fun
            break
        x, f = r.x, r.fun
    return np.asarray(x, float), float(f)


def screen_and_polish(obj, starts, n_keep=8, screen_iter=300, polish_iter=4000):
    """Short Nelder-Mead run from every start, then hard polish of the best."""
    screened = []
    for s in starts:
        r = minimize(obj, s, method="Nelder-Mead",
                     options=dict(maxiter=screen_iter, maxfev=screen_iter,
                                  fatol=1e-8, xatol=1e-6))
        screened.append((r.fun, r.x))
    screened.sort(key=lambda z: z[0])
    best_f, best_x = np.inf, None
    for f0, x0 in screened[:n_keep]:
        x, f = polish(obj, x0, f0, maxiter=polish_iter)
        if f < best_f:
            best_f, best_x = f, x
    return best_x, best_f


def multistart(obj, lo, hi, n_screen=200, n_keep=8, seed=0, screen_iter=300,
               polish_iter=4000):
    """Two-stage global search: cheap Latin-hypercube screen over the box
    [lo, hi], then hard polish of the best candidates."""
    starts = latin_hypercube(lo, hi, n_screen, np.random.default_rng(seed))
    return screen_and_polish(obj, starts, n_keep, screen_iter, polish_iter)


# ----------------------------------------------------------------------------
# comparing two bootstrap distributions
# ----------------------------------------------------------------------------
def random_pairs(x, y, n_pairs=100_000, seed=20260101):
    """Draw n_pairs pairs at random, one member from each of two bootstrap
    samples, and return them as two aligned arrays."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    rng = np.random.default_rng(seed)
    return x[rng.integers(0, x.size, n_pairs)], y[rng.integers(0, y.size, n_pairs)]


def diff_distribution(x, y, n_pairs=100_000, seed=20260101, level=0.95):
    """Compare two independently estimated parameters through the bootstrap
    distribution of their difference y - x over random pairs. The comparison
    is significant at 1 - level when the percentile interval of the
    differences excludes zero. The ratio interval is formed from the same
    pairs, so the two statements agree by construction. The two-sided
    bootstrap p-value is 2*min(q, 1-q), q being the fraction of pairs at or
    below zero; when every pair falls on one side it is only bounded by
    2/m, m being the smaller number of bootstrap replicates."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    a = 100.0 * (1.0 - level) / 2.0
    xs, ys = random_pairs(x, y, n_pairs, seed)
    d = ys - xs
    lo, hi = np.percentile(d, [a, 100.0 - a])
    q = float(np.mean(d <= 0.0))
    bounded = q == 0.0 or q == 1.0
    out = dict(median=float(np.median(d)), ci=[float(lo), float(hi)],
               excludes_zero=bool(lo > 0.0 or hi < 0.0), frac_le_zero=q,
               p=float(2.0 / min(x.size, y.size)) if bounded else float(2.0 * min(q, 1.0 - q)),
               p_bounded=bool(bounded), n_pairs=int(n_pairs), seed=int(seed))
    if np.all(xs > 0.0):
        r = ys / xs
        rlo, rhi = np.percentile(r, [a, 100.0 - a])
        out["ratio"] = dict(median=float(np.median(r)), ci=[float(rlo), float(rhi)],
                            excludes_one=bool(rlo > 1.0 or rhi < 1.0))
    return out


# ----------------------------------------------------------------------------
# results files
# ----------------------------------------------------------------------------
def _jsafe(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save(obj, name):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=_jsafe)
    print(f"\nwrote results/{name}")


def J(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None
