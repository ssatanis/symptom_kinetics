# refit the memory model w/ different inclusion rules, scores and day 0 assumptions
import os
import numpy as np
import common
import fit_empirical as FE
import fit_drive as FD
from common import GROUPS, ALL_GROUPS, COVID, SEED, MIN_SHED_DAYS, paired, aicc, multistart, save, J

NB = int(os.environ.get("NBOOT", "1000"))
_load_cold, _covid_daily = common.load_cold, common.covid_daily
_blocks, _power_drive = FD.blocks, FD.power_drive


def run(group, label, seed):
    r = FD.part_a(group, NB, seed)
    m, ci = r["memory"], r["ci"]
    print(f"  {group:16s} {label:16s} N = {r['N']:3d}  n = {r['n']:3d}  q = {m['q']:.3f} "
          f"({ci['q'][0]:.3f} - {ci['q'][1]:.3f})  gamma = {m['gamma']:.3g} ({ci['gamma'][0]:.3g} - "
          f"{ci['gamma'][1]:.3g}) /day  dAICc = {r['daicc']:.1f}")
    return dict(N=r["N"], n=r["n"], q=m["q"], gamma=m["gamma"], half_life=m["half_life"],
                ci=ci, daicc=r["daicc"], q_static=r["static"]["q"])


def unadjusted(group, min_shed=MIN_SHED_DAYS):
    d = _load_cold(group, min_shed).copy()
    d["jackson_adj"] = d["jackson"]
    return d


def blocks_step(group, signals=("titer",)):
    out = []
    for ids, t, X, S in _blocks(group, signals):
        X = {k: v.copy() for k, v in X.items()}
        X["titer"][:, 0] = X["titer"][:, 1]
        out.append((ids, t, X, S))
    return out


def drive_sublimit(logv, q, top):
    return 10.0 ** (q * (logv - top))


def hill_log(x, lb, lc):
    b, c = 10.0 ** lb, 10.0 ** lc
    xc = np.where(x > 0, np.maximum(x, 0.0) ** c, 0.0)
    return xc / (xc + b ** c)


def log_titer(group):
    subj, _, lv, s = paired(group)
    amax, _ = FE.bounds(group, s)
    ids = np.unique(subj)
    n, N = len(s), len(ids)
    lo, hi = np.array([-1.0, -1.0]), np.array([np.log10(30.0), np.log10(20.0)])

    def scale(h, y):
        hh = h @ h
        return float(np.clip(h @ y / hh, 0.0, amax)) if hh > 0 else 0.0

    def shared(z):
        h = hill_log(lv, *np.clip(z, lo, hi))
        return float(np.sum((scale(h, s) * h - s) ** 2))

    def personal(z):
        h = hill_log(lv, *np.clip(z, lo, hi))
        return float(sum(np.sum((scale(h[subj == i], s[subj == i]) * h[subj == i] - s[subj == i]) ** 2)
                         for i in ids))

    out = {}
    for name, obj, K, seed in (("shared", shared, 3, 1), ("a_i", personal, N + 2, 2)):
        x, f = multistart(obj, lo, hi, n_screen=80, n_keep=6, seed=SEED + seed, screen_iter=150)
        b, c = 10.0 ** np.clip(x, lo, hi)
        out[name] = dict(b=float(b), c=float(c), ssr=float(f), K=K, aicc=aicc(f, n, K))
    return out


if __name__ == "__main__":
    out = {"inclusion": {}, "unadjusted": {}, "step": {}, "sublimit": {}, "log_titer": {}}
    print("MODEL WITH MEMORY UNDER DIFFERENT INCLUSION RULES")
    for gi, g in enumerate(GROUPS):
        out["inclusion"][g] = {}
        for ms in (1, MIN_SHED_DAYS, 3):
            FD.load_cold = lambda group, ms=ms: _load_cold(group, min_shed=ms)
            seed = SEED + 300 + gi if ms == MIN_SHED_DAYS else SEED + 700 + 10 * gi + ms
            out["inclusion"][g][f"shed >= {ms} d"] = run(g, f"shed >= {ms} d", seed)
    FD.load_cold = _load_cold
    out["inclusion"][COVID] = {"all 18": run(COVID, "all 18", SEED + 300 + len(GROUPS))}
    FD.covid_daily = lambda: _covid_daily(common.load_covid(untreated_only=True))
    out["inclusion"][COVID]["untreated 12"] = run(COVID, "untreated 12", SEED + 791)
    FD.covid_daily = _covid_daily

    print("\nMODEL WITH MEMORY, TOTAL JACKSON SCORE WITHOUT THE BASELINE ADJUSTMENT")
    FD.load_cold = unadjusted
    for gi, g in enumerate(GROUPS):
        out["unadjusted"][g] = run(g, "unadjusted score", SEED + 800 + gi)
    FD.load_cold = _load_cold

    print("\nMODEL WITH MEMORY, DRIVE HELD AT ITS DAY 1 VALUE FROM INOCULATION")
    FD.blocks = blocks_step
    for gi, g in enumerate(GROUPS):
        out["step"][g] = run(g, "constant to day 1", SEED + 820 + gi)
    FD.blocks = _blocks

    print("\nMODEL WITH MEMORY, UNDETECTED TITERS BELOW THE LIMIT INSTEAD OF ZERO")
    FD.power_drive = drive_sublimit
    for gi, g in enumerate(GROUPS):
        out["sublimit"][g] = run(g, "sub-limit titer", SEED + 840 + gi)
    FD.power_drive = _power_drive

    print("\nSIGMOID IN LOG10 TITER, AICc MINUS THAT OF THE SIGMOID IN V")
    E = J("fit_empirical.json")
    for g in ALL_GROUPS:
        r = log_titer(g)
        F = E[g]["fits"]
        ss0 = F["constant"]["ssr"]
        for k in ("shared", "a_i"):
            r[k]["r2"] = 1.0 - r[k]["ssr"] / ss0
            r[k]["daicc_vs_V"] = r[k]["aicc"] - F[k]["aicc"]
        out["log_titer"][g] = r
        print(f"  {g:16s} shared: R2 = {r['shared']['r2']:6.3f}, dAICc = {r['shared']['daicc_vs_V']:+5.1f}, "
              f"b = {r['shared']['b']:.3g}, c = {r['shared']['c']:.3g}   a_i: R2 = {r['a_i']['r2']:6.3f}, "
              f"dAICc = {r['a_i']['daicc_vs_V']:+5.1f}, b = {r['a_i']['b']:.3g}, c = {r['a_i']['c']:.3g}")
    save(out, "robustness.json")
