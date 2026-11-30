"""
Symptoms driven by a measured signal, with and without memory.

Part A, all five groups. The static power law of fit_empirical.py,
S_i = a_i V_i^q, is the fast-resolution limit of

    dS_i/dt = a_i V_i(t)^q - gamma S_i,      S_i(0) = 0,

with V_i the person's own measured viral load, linear between measurement
days, and V^q = 0 when no virus is detected. a_i is per person; q and gamma
are shared within a group. The two are compared by AICc on the same points.

Part B, the two studies with nasal cytokines (PCS3, PMBC). Every signal enters
on the log scale on which it is measured: the log10 titer for the virus, and
the rise of log10(C + 1) above its day 0 value for a cytokine. Each signal is
fitted to the same people and the same symptom points, static (S_i = a_i D_i)
and with memory, so AICc ranks the signals directly.

For given shape parameters each a_i is a closed-form non-negative
least-squares solution, so the person-level SSR is tabulated on a grid of
(q, gamma) once. A bootstrap over participants then only re-sums that table.
"""
import os, warnings
import numpy as np
from itertools import combinations
from model import response
from common import (GROUPS, COVID, ALL_GROUPS, SEED, load_cold, covid_daily, aicc,
                    polish, diff_distribution, save)
warnings.filterwarnings("ignore")

QS = np.logspace(-2, np.log10(3.0), 75)        # exponent q
GS = np.logspace(-2, 2, 121)                   # gamma, 1/day
CYTO = {"RV39 (PCS3)": ["il6", "il8", "il1b", "tnfa", "ifna"],
        "H1N1 (PMBC)": ["il6", "il1b", "tnfa", "ifna"]}


# ----------------------------------------------------------------------------
# data: blocks of people who share a day grid, day 0 first with S = 0
# ----------------------------------------------------------------------------
def blocks(group, signals=("titer",)):
    """List of (ids, t, X, S): X maps signal -> array (people, days) on the log
    scale, S the symptom scores. Day 0 is the inoculation, where the drive and
    the adjusted score are zero."""
    if group == COVID:
        d = covid_daily()
        out = {}
        for pid, g in d.groupby("participant"):
            # the daily mean of the two swabs and the symptom total are both
            # centred 2 h before the end of study day d (see common.covid_time)
            t = np.r_[0.0, g.sday.values.astype(float) - 1.0 / 12.0]
            out.setdefault(tuple(t), []).append((int(pid), np.r_[0.0, g.logv.values],
                                                 np.r_[0.0, g.symptom.values.astype(float)]))
        return [(np.array([p[0] for p in v]), np.array(t), {"titer": np.array([p[1] for p in v])},
                 np.array([p[2] for p in v])) for t, v in out.items()]
    d = load_cold(group)
    cyto = [s for s in signals if s != "titer"]
    if cyto:  # complete cytokine data on every day, day 0 included
        ok = d.groupby("subject")[cyto].apply(lambda g: g.notna().all().all())
        d = d[d.subject.isin(ok.index[ok])]
    ids = np.unique(d.subject)
    wide = lambda col: d.pivot(index="subject", columns="day", values=col).loc[ids].values
    X = {}
    for s in signals:
        if s == "titer":
            X[s] = np.nan_to_num(wide("titer"), nan=0.0)      # no titer on day 0
        else:
            x = np.log10(wide(s) + 1.0)
            X[s] = np.maximum(x - x[:, :1], 0.0)
    return [(ids, np.sort(d.day.unique()).astype(float), X, wide("jackson_adj"))]


def _ssr(R, S):
    """Per-person SSR with a_i >= 0 profiled out. R, S: (people, days), day 0
    excluded from the sum."""
    R, S = R[:, 1:], S[:, 1:]
    rr = np.sum(R * R, axis=1)
    a = np.where(rr > 0, np.maximum(np.sum(R * S, axis=1) / np.where(rr > 0, rr, 1.0), 0.0), 0.0)
    return np.sum((a[:, None] * R - S) ** 2, axis=1), a


def power_drive(logv, q, top):
    return np.where(logv > 0, 10.0 ** (q * (logv - top)), 0.0)


# ----------------------------------------------------------------------------
# Part A: power-law drive
# ----------------------------------------------------------------------------
def table_power(bl, top):
    """SSR[q, gamma, person] and the static SSR[q, person]."""
    N = sum(len(b[0]) for b in bl)
    dyn, sta = np.empty((len(QS), len(GS), N)), np.empty((len(QS), N))
    j = 0
    for ids, t, X, S in bl:
        sl = slice(j, j + len(ids)); j += len(ids)
        for iq, q in enumerate(QS):
            D = power_drive(X["titer"], q, top)
            sta[iq, sl] = _ssr(D, S)[0]
            for ig, g in enumerate(GS):
                dyn[iq, ig, sl] = _ssr(response(t, D, g), S)[0]
    return dyn, sta


def total_power(bl, top, q, g=None):
    tot, a = 0.0, []
    for ids, t, X, S in bl:
        D = power_drive(X["titer"], q, top)
        f, ai = _ssr(D if g is None else response(t, D, g), S)
        tot += f.sum(); a += ai.tolist()
    return float(tot), a


def refine(grid, vals, i):
    """Parabolic refinement of a grid minimum, in log of the grid variable."""
    if i == 0 or i == len(grid) - 1:
        return float(grid[i])
    x, y = np.log(grid[i - 1:i + 2]), vals[i - 1:i + 2]
    den = (y[0] - 2 * y[1] + y[2])
    if den <= 0:
        return float(grid[i])
    return float(np.exp(x[1] + 0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den))


def argmin2(tab):
    iq, ig = np.unravel_index(np.argmin(tab), tab.shape)
    return refine(QS, tab[:, ig], iq), refine(GS, tab[iq, :], ig)


def power_fits(bl):
    """Best fits of the power-law drive without and with memory for a list of
    blocks, with the tabulated person-level SSR used by the bootstrap."""
    top = max(b[2]["titer"].max() for b in bl)
    N = sum(len(b[0]) for b in bl)
    n = int(sum(b[3][:, 1:].size for b in bl))
    dyn, sta = table_power(bl, top)

    # static: q only
    tab_s = sta.sum(1)
    lo, hi = np.log10(QS[[0, -1]])
    x, _ = polish(lambda z: total_power(bl, top, 10 ** np.clip(z[0], lo, hi))[0],
                  [np.log10(QS[np.argmin(tab_s)])], rounds=2, maxiter=200)
    q_s = float(10 ** np.clip(x[0], lo, hi))
    f_s, _ = total_power(bl, top, q_s)

    # with memory: q and gamma
    tab_d = dyn.sum(2)
    iq, ig = np.unravel_index(np.argmin(tab_d), tab_d.shape)
    lo2, hi2 = np.log10([QS[0], GS[0]]), np.log10([QS[-1], GS[-1]])
    obj = lambda z: total_power(bl, top, *(10 ** np.clip(z, lo2, hi2)))[0]
    x, _ = polish(obj, np.log10([QS[iq], GS[ig]]), rounds=3, maxiter=600)
    q_d, g_d = (10 ** np.clip(x, lo2, hi2)).tolist()
    f_d, a = total_power(bl, top, q_d, g_d)
    return top, N, n, dyn, sta, q_s, f_s, q_d, g_d, f_d, a


def part_a(group, nboot, seed):
    top, N, n, dyn, sta, q_s, f_s, q_d, g_d, f_d, a = power_fits(blocks(group))

    # bootstrap over participants: re-sum the tabulated person-level SSR
    rng = np.random.default_rng(seed)
    draws = np.empty((nboot, 3))
    for b in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        qb, gb = argmin2(dyn @ w)
        draws[b] = qb, gb, QS[np.argmin(sta @ w)]
    pc = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    return dict(N=N, n=n, top=float(top),
                static=dict(q=q_s, ssr=f_s, K=N + 1, aicc=aicc(f_s, n, N + 1)),
                memory=dict(q=q_d, gamma=g_d, ssr=f_d, K=N + 2, aicc=aicc(f_d, n, N + 2),
                            half_life=float(np.log(2) / g_d), a=a),
                daicc=aicc(f_s, n, N + 1) - aicc(f_d, n, N + 2),
                ci=dict(q=pc(draws[:, 0]), gamma=pc(draws[:, 1]), q_static=pc(draws[:, 2])),
                gamma_at_grid_edge=float(np.mean((draws[:, 1] <= GS[0] * 1.001) |
                                                 (draws[:, 1] >= GS[-1] * 0.999))),
                draws=np.round(draws, 5).tolist())


# ----------------------------------------------------------------------------
# Part B: virus and cytokines on the log scale
# ----------------------------------------------------------------------------
def part_b(group, nboot, seed):
    signals = ["titer"] + CYTO[group]
    (ids, t, X, S), = blocks(group, signals)
    N, n = len(ids), int(S[:, 1:].size)
    tab = {s: np.array([_ssr(response(t, X[s], g), S)[0] for g in GS]) for s in signals}
    sta = {s: _ssr(X[s], S)[0] for s in signals}
    fits = {}
    for s in signals:
        tot = tab[s].sum(1)
        i = int(np.argmin(tot))
        lo, hi = np.log10(GS[[0, -1]])
        obj = lambda z: float(_ssr(response(t, X[s], 10 ** np.clip(z[0], lo, hi)), S)[0].sum())
        x, f = polish(obj, [np.log10(GS[i])], rounds=2, maxiter=200)
        fits[s] = dict(static=dict(ssr=float(sta[s].sum()), K=N, aicc=aicc(sta[s].sum(), n, N)),
                       memory=dict(gamma=float(10 ** np.clip(x[0], lo, hi)), ssr=f, K=N + 1,
                                   aicc=aicc(f, n, N + 1)))
    rng = np.random.default_rng(seed)
    wins, gam = {}, {s: [] for s in signals}
    for b in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        score = {}
        for s in signals:
            tot = tab[s] @ w
            i = int(np.argmin(tot))
            gam[s].append(refine(GS, tot, i))
            score[f"{s}, memory"] = aicc(tot[i], n, N + 1)
            score[f"{s}, static"] = aicc(sta[s] @ w, n, N)
        k = min(score, key=score.get)
        wins[k] = wins.get(k, 0) + 1
    for s in signals:
        fits[s]["memory"]["ci"] = np.percentile(gam[s], [2.5, 97.5]).tolist()
    # the power law of the viral load, fitted to the same volunteers
    _, _, _, _, _, q_s, f_s, q_d, g_d, f_d, _ = power_fits([(ids, t, {"titer": X["titer"]}, S)])
    power = dict(static=dict(q=q_s, ssr=f_s, K=N + 1, aicc=aicc(f_s, n, N + 1)),
                 memory=dict(q=q_d, gamma=g_d, ssr=f_d, K=N + 2, aicc=aicc(f_d, n, N + 2)))
    return dict(N=N, n=n, signals=signals, fits=fits, power=power, wins=wins, nboot=nboot)


if __name__ == "__main__":
    NB = int(os.environ.get("NBOOT", "1000"))
    print("=" * 96)
    print("SYMPTOMS DRIVEN BY A MEASURED SIGNAL")
    print("=" * 96)
    out = {"power": {}, "signals": {}, "grid": dict(q=QS.tolist(), gamma=GS.tolist())}

    print("\nPart A: power-law drive, dS/dt = a_i V^q - gamma S")
    for gi, g in enumerate(ALL_GROUPS):
        r = part_a(g, NB, SEED + 300 + gi)
        out["power"][g] = r
        m, ci = r["memory"], r["ci"]
        print(f"  {g:16s} N = {r['N']:3d}, n = {r['n']:3d}   static q = {r['static']['q']:.3f}   "
              f"memory q = {m['q']:.3f} ({ci['q'][0]:.3f} - {ci['q'][1]:.3f}), gamma = {m['gamma']:.3g} "
              f"({ci['gamma'][0]:.3g} - {ci['gamma'][1]:.3g}) /day, half-life {m['half_life']:.2f} d   "
              f"dAICc = {r['daicc']:.1f}")

    print("\n  gamma compared between groups, 1e5 random pairs of bootstrap replicates")
    cmp = {}
    for g1, g2 in combinations(ALL_GROUPS, 2):
        dd = diff_distribution(np.array(out["power"][g1]["draws"])[:, 1],
                               np.array(out["power"][g2]["draws"])[:, 1])
        cmp[f"{g1} | {g2}"] = dd
        print(f"    {g2} / {g1}: ratio {dd['ratio']['median']:.2f} ({dd['ratio']['ci'][0]:.2f} - "
              f"{dd['ratio']['ci'][1]:.2f}), p {'<' if dd['p_bounded'] else '='} {dd['p']:.3g}")
    out["gamma_comparisons"] = cmp

    print("\nPart B: virus and cytokines on the log scale")
    for gi, g in enumerate(CYTO):
        r = part_b(g, NB, SEED + 400 + gi)
        out["signals"][g] = r
        best = min(min(f["static"]["aicc"], f["memory"]["aicc"]) for f in r["fits"].values())
        print(f"  --- {g}: {r['N']} people, {r['n']} points")
        for s in sorted(r["signals"], key=lambda s: r["fits"][s]["memory"]["aicc"]):
            f = r["fits"][s]
            print(f"      {s:6s} static dAICc = {f['static']['aicc'] - best:7.1f}   memory dAICc = "
                  f"{f['memory']['aicc'] - best:7.1f}   gamma = {f['memory']['gamma']:.3g} "
                  f"({f['memory']['ci'][0]:.3g} - {f['memory']['ci'][1]:.3g})")
        print(f"      best model in {r['nboot']} bootstrap samples: {r['wins']}")
        pw = r["power"]
        print(f"      power law of the viral load: static dAICc = {pw['static']['aicc'] - best:7.1f}   "
              f"memory dAICc = {pw['memory']['aicc'] - best:7.1f}")
    save(out, "fit_drive.json")
