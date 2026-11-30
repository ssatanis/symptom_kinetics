"""
Empirical relation between viral load and symptom score, S = a V^q/(V^q + b^q).

For every group the relation is fitted to all participants at once in four
nested versions and compared by AICc with a constant:

  constant    one score for everybody                          K = 1
  personal    one constant score per person, no viral load     K = N
  shared      one (a, b, q) for everybody                      K = 3
  a_i         a per person, shared b and q                     K = N + 2
  a_i, b_i    a and b per person, shared q                     K = 2N + 1
  all         everything per person                            K = 3N

A power law S = a V^q, with a shared or per person, tests whether the plateau
of the sigmoid is needed. For given b and q the best a is a closed-form
least-squares solution, so the search runs over b and q only.
(The exponent is c in the original poster; it is q here because c is the
viral clearance rate of the kinetic model.)

The shared fit is repeated with the symptom score paired to the viral load of
one (and two) days earlier, every lag using the same symptom points. A
bootstrap over participants gives intervals for the shared parameters.

Cold studies: nasal titer and adjusted Jackson score on days 1 to 5 (6 for
influenza). SARS-CoV-2: daily mean nose log10 viral load and the daily symptom
total, all 18 participants.
"""
import os, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize_scalar
from model import hill
from common import ALL_GROUPS, COVID, SEED, paired, aicc, multistart, polish, save
warnings.filterwarnings("ignore")

JACKSON_MAX = 32.0          # 8 symptoms, each scored 0 to 4
DIARY_MAX = 171.0           # SARS-CoV-2: 19 symptoms scored 0 to 3, three entries a day, summed
LOGQ = (-1.0, np.log10(20.0))


def bounds(group, s):
    """Upper bounds on a and log10 b. The scale a cannot exceed the maximum of
    the symptom score."""
    return (DIARY_MAX, 12.0) if group == COVID else (JACKSON_MAX, 7.0)


def best_a(h, s, amax):
    hh = h @ h
    return float(np.clip(h @ s / hh, 0.0, amax)) if hh > 0 else 0.0


def ssr_shape(lb, lq, logv, s, amax):
    """SSR with a profiled out, for one set of points."""
    h = hill(logv, 1.0, lb, 10.0 ** lq)
    a = best_a(h, s, amax)
    return float(np.sum((a * h - s) ** 2)), a


def split(subj, *arrays):
    ids = np.unique(subj)
    return ids, [tuple(x[subj == i] for x in arrays) for i in ids]


# ----------------------------------------------------------------------------
# the four nested versions
# ----------------------------------------------------------------------------
def fit_shared(logv, s, amax, lbmax, seed=0, start=None):
    lo, hi = np.array([0.0, LOGQ[0]]), np.array([lbmax, LOGQ[1]])
    obj = lambda z: ssr_shape(*np.clip(z, lo, hi), logv, s, amax)[0]
    if start is None:
        x, f = multistart(obj, lo, hi, n_screen=60, n_keep=6, seed=seed, screen_iter=120)
    else:
        x, f = polish(obj, start, rounds=2, maxiter=400)
    lb, lq = np.clip(x, lo, hi)
    f, a = ssr_shape(lb, lq, logv, s, amax)
    return dict(a=a, logb=float(lb), q=float(10 ** lq), ssr=f)


def fit_shared_grid(logv, s, amax, lbmax, m=15, keep=3):
    """Shared fit by a grid over (log10 b, log10 q) followed by a polish from
    the best grid points. Used for the bootstrap, where a search started from
    the full-data optimum alone can stay in a local minimum."""
    lo, hi = np.array([0.0, LOGQ[0]]), np.array([lbmax, LOGQ[1]])
    obj = lambda z: ssr_shape(*np.clip(z, lo, hi), logv, s, amax)[0]
    pts = [(lb, lq) for lb in np.linspace(lo[0], hi[0], m) for lq in np.linspace(lo[1], hi[1], m)]
    vals = np.array([obj(p) for p in pts])
    best = None
    for i in np.argsort(vals)[:keep]:
        x, f = polish(obj, np.array(pts[i]), rounds=1, maxiter=300)
        if best is None or f < best[1]:
            best = (x, f)
    lb, lq = np.clip(best[0], lo, hi)
    f, a = ssr_shape(lb, lq, logv, s, amax)
    return dict(a=a, logb=float(lb), q=float(10 ** lq), ssr=f)


def fit_a_i(people, amax, lbmax, seed=0):
    lo, hi = np.array([0.0, LOGQ[0]]), np.array([lbmax, LOGQ[1]])

    def obj(z):
        lb, lq = np.clip(z, lo, hi)
        return sum(ssr_shape(lb, lq, lv, s, amax)[0] for lv, s in people)
    x, f = multistart(obj, lo, hi, n_screen=60, n_keep=6, seed=seed, screen_iter=120)
    lb, lq = np.clip(x, lo, hi)
    a = [ssr_shape(lb, lq, lv, s, amax)[1] for lv, s in people]
    return dict(logb=float(lb), q=float(10 ** lq), a=a, ssr=float(obj(x)))


def person_ab(lv, s, lq, amax, lbmax):
    """Best (a, b) of one person at fixed q: b by a grid then a bounded
    search, a in closed form."""
    if not (np.any(s > 0) and np.any(lv > 0)):
        return float(np.sum(s ** 2)), 0.0, np.nan
    grid = np.linspace(0.0, lbmax, 61)
    vals = [ssr_shape(lb, lq, lv, s, amax)[0] for lb in grid]
    i = int(np.argmin(vals))
    r = minimize_scalar(lambda lb: ssr_shape(lb, lq, lv, s, amax)[0], method="bounded",
                        bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 60)]))
    lb = r.x if r.fun < vals[i] else grid[i]
    f, a = ssr_shape(lb, lq, lv, s, amax)
    return f, a, float(lb)


def fit_a_b_i(people, amax, lbmax):
    total = lambda lq: sum(person_ab(lv, s, lq, amax, lbmax)[0] for lv, s in people)
    grid = np.linspace(*LOGQ, 24)
    vals = [total(lq) for lq in grid]
    i = int(np.argmin(vals))
    r = minimize_scalar(total, method="bounded",
                        bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 23)]))
    lq = r.x if r.fun < vals[i] else grid[i]
    return dict(q=float(10 ** lq), ssr=float(total(lq)))


def fit_person(lv, s, amax, lbmax, seed=0):
    """All three parameters for one person."""
    if not (np.any(s > 0) and np.any(lv > 0)):
        return dict(a=0.0, logb=np.nan, q=np.nan, ssr=float(np.sum(s ** 2)))
    return fit_shared(lv, s, amax, lbmax, seed=seed)


def fit_power(people, amax, per_person):
    """S = a V^q for detected virus. V^q is taken relative to the largest
    observed load so that a stays on the symptom scale."""
    top = max(lv.max() for lv, _ in people)

    def parts(lq):
        hs = [np.where(lv > 0, 10.0 ** (10 ** lq * (lv - top)), 0.0) for lv, _ in people]
        if per_person:
            return sum(np.sum((best_a(h, s, np.inf) * h - s) ** 2) for h, (_, s) in zip(hs, people))
        h, s = np.concatenate(hs), np.concatenate([s for _, s in people])
        return float(np.sum((best_a(h, s, np.inf) * h - s) ** 2))
    grid = np.linspace(-2.0, 1.0, 31)
    vals = [parts(lq) for lq in grid]
    i = int(np.argmin(vals))
    r = minimize_scalar(parts, method="bounded", bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 30)]))
    lq = r.x if r.fun < vals[i] else grid[i]
    return dict(q=float(10 ** lq), ssr=float(parts(lq)))


# ----------------------------------------------------------------------------
# lag, peaks, bootstrap
# ----------------------------------------------------------------------------
def lagged(subj, day, logv, s, lags):
    """Shared fit with S(t) paired to V(t - lag), the same S points for all."""
    look = {(i, d): v for i, d, v in zip(subj, day, logv)}
    keep = day >= day.min() + max(lags)
    keep &= np.array([all((i, d - L) in look for L in lags) for i, d in zip(subj, day)])
    amax, lbmax = lagged.bounds
    out = {}
    for L in lags:
        lv = np.array([look[(i, d - L)] for i, d in zip(subj[keep], day[keep])])
        f = fit_shared(lv, s[keep], amax, lbmax)
        out[str(L)] = dict(f, n=int(keep.sum()), aicc=aicc(f["ssr"], int(keep.sum()), 3))
    return out


def peak_offsets(ids, people_days):
    """Day of peak symptoms minus day of peak viral load (first maximum of
    each), for people with symptoms and detected virus."""
    out = []
    for day, lv, s in people_days:
        if s.max() > 0 and lv.max() > 0:
            out.append(float(day[np.argmax(s)] - day[np.argmax(lv)]))
    return out


def _boot(args):
    people, amax, lbmax, start, seed = args
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(people), len(people))
    lv = np.concatenate([people[i][0] for i in pick])
    s = np.concatenate([people[i][1] for i in pick])
    f = min(fit_shared(lv, s, amax, lbmax, start=start), fit_shared_grid(lv, s, amax, lbmax),
            key=lambda r: r["ssr"])
    return [f["a"], f["logb"], f["q"]]


if __name__ == "__main__":
    NB = int(os.environ.get("NBOOT", "1000"))
    W = int(os.environ.get("WORKERS", "9"))
    print("=" * 96)
    print("EMPIRICAL RELATION  S = a V^q / (V^q + b^q)")
    print("=" * 96)
    out = {}
    for gi, g in enumerate(ALL_GROUPS):
        subj, day, logv, s = paired(g)
        amax, lbmax = bounds(g, s)
        ids, pp = split(subj, logv, s)
        _, ppd = split(subj, day, logv, s)
        n, N = len(s), len(ids)
        null = float(np.sum((s - s.mean()) ** 2))

        fits = {"constant": dict(ssr=null, K=1)}
        fits["personal constant"] = dict(ssr=float(sum(np.sum((x - x.mean()) ** 2) for _, x in pp)), K=N)
        fits["shared"] = dict(fit_shared(logv, s, amax, lbmax), K=3)
        fits["a_i"] = dict(fit_a_i(pp, amax, lbmax), K=N + 2)
        fits["a_i, b_i"] = dict(fit_a_b_i(pp, amax, lbmax), K=2 * N + 1)
        persons = [fit_person(lv, x, amax, lbmax, seed=k) for k, (lv, x) in enumerate(pp)]
        fits["all"] = dict(ssr=float(sum(p["ssr"] for p in persons)), K=3 * N)
        fits["power, shared"] = dict(fit_power(pp, amax, False), K=2)
        fits["power, a_i"] = dict(fit_power(pp, amax, True), K=N + 1)
        for f in fits.values():
            f["aicc"] = aicc(f["ssr"], n, f["K"])
            f["r2"] = 1.0 - f["ssr"] / null
        best = min(fits, key=lambda k: fits[k]["aicc"])

        lagged.bounds = (amax, lbmax)
        lags = lagged(subj, day, logv, s, [0, 1, 2] if g == COVID else [0, 1])
        off = peak_offsets(ids, ppd)

        # each person on their own against a constant, where n allows it
        for p, (lv, x) in zip(persons, pp):
            c0 = float(np.sum((x - x.mean()) ** 2))
            p["n"] = len(x)
            p["r2"] = 1.0 - p["ssr"] / c0 if c0 > 0 else np.nan
            a1, a0 = aicc(max(p["ssr"], 1e-9), len(x), 3), aicc(max(c0, 1e-9), len(x), 1)
            p["daicc"] = a1 - a0 if c0 > 0 else np.nan

        sh = fits["shared"]
        start = np.array([sh["logb"], np.log10(sh["q"])])
        seeds = np.random.SeedSequence(SEED + gi).spawn(NB)
        with ProcessPoolExecutor(max_workers=W) as ex:
            draws = np.array(list(ex.map(_boot, [(pp, amax, lbmax, start, sd) for sd in seeds],
                                         chunksize=16)))
        ci = {k: np.percentile(draws[:, j], [2.5, 97.5]).tolist()
              for j, k in enumerate(["a", "logb", "q"])}

        print(f"\n--- {g}: {N} people, {n} points")
        for k, f in fits.items():
            print(f"    {k:14s} K = {f['K']:4d}  SSR = {f['ssr']:9.1f}  R2 = {f['r2']:6.3f}"
                  f"  dAICc = {f['aicc'] - fits[best]['aicc']:8.1f}")
        print(f"    shared: a = {sh['a']:.2f} ({ci['a'][0]:.2f} - {ci['a'][1]:.2f}), log10 b = "
              f"{sh['logb']:.2f} ({ci['logb'][0]:.2f} - {ci['logb'][1]:.2f}), q = {sh['q']:.2f} "
              f"({ci['q'][0]:.2f} - {ci['q'][1]:.2f})")
        ai = np.array(fits["a_i"]["a"])
        print(f"    a_i: median {np.median(ai):.2f}, IQR {np.percentile(ai, 25):.2f} - "
              f"{np.percentile(ai, 75):.2f}, zero for {int(np.sum(ai < 1e-9))} of {N}")
        print("    lag:  " + "   ".join(f"{L} d  dAICc = {v['aicc'] - lags['0']['aicc']:+.1f}"
                                        for L, v in lags.items()) + f"   (n = {lags['0']['n']})")
        print(f"    symptom peak minus viral peak: median {np.median(off):+.1f} d, later "
              f"{np.mean(np.array(off) > 0):.2f}, same day {np.mean(np.array(off) == 0):.2f}, "
              f"earlier {np.mean(np.array(off) < 0):.2f}  (n = {len(off)})")
        out[g] = dict(n=n, N=N, amax=amax, lbmax=lbmax, fits=fits, best=best, lags=lags,
                      peak_offset=off, ids=ids.tolist(), persons=persons, ci=ci,
                      draws=np.round(draws, 5).tolist(), nboot=NB)
    save(out, "fit_empirical.json")
