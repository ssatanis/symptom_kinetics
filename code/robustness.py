# refit the memory model w/ other inclusion rules, scores, and ways of filling in the input between samples
import os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fit_empirical as FE
import fit_drive as FD
from common import GROUPS, ALL_GROUPS, COVID, SEED, MIN_SHED_DAYS, paired, aicc, multistart, save, J

NB = int(os.environ.get("NBOOT", "1000"))


def run(a):
    key, group, label, seed, kw = a
    r = FD.part_a(group, NB, seed, **kw)
    m, ci, s = r["memory"], r["ci"], r["shrunk"]
    line = (f"  {group:16s} {label:22s} N = {r['N']:3d}  n = {r['n']:3d}  q = {m['q']:.3f} "
            f"({ci['q'][0]:.3f} - {ci['q'][1]:.3f})  gamma = {m['gamma']:.3g} ({ci['gamma'][0]:.3g} - "
            f"{ci['gamma'][1]:.3g}) /day  r = {m['r']:.2f}  dAICc = {r['daicc']:.1f}  lam = {s['lam']:.2f}  "
            f"SSR = {m['ssr']:.1f}")
    return key, line, dict(N=r["N"], n=r["n"], q=m["q"], gamma=m["gamma"], r=m["r"], delay=m["delay"],
                           ssr=m["ssr"], aicc=m["aicc"], r2=m["r2"], ci=ci, daicc=r["daicc"],
                           daicc_r0=r["daicc_r0"], q_static=r["static"]["q"], lam=s["lam"],
                           gamma_shrunk=s["gamma"], q_shrunk=s["q"], daicc_shrunk=m["aicc"] - s["aicc"],
                           daicc_mean=r["mean_drive"]["aicc"] - m["aicc"],
                           daicc_template=r["template"]["aicc"] - m["aicc"], at_edge=r["at_edge"],
                           ssr_static=r["static"]["ssr"], r_shrunk=s["r"], ssr_shrunk=s["ssr"],
                           daicc_boot=r["daicc_boot"]["no memory - own"])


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


# the two readings of a score at the same time of the wash (same K, so the aicc difference is n ln of the ssr
# ratio; interval from resampling people at the fitted parameters), the permutation test under the 24 h
# reading, and the memory comparison w/o the people who reported no symptoms at all
def readings(out):
    import benchmarks as BM
    person = lambda b, r: FD._ssr(FD.curves(b, r["q"], r["gamma"], r["r"]), b["S"])[0]
    rng = np.random.default_rng(SEED + 1300)
    res, zero = {}, {}
    print("\nSCORE AT THE RATING VS MEAN OVER 24 H, SAME TIME OF THE WASH: AICc DIFFERENCE, PERMUTATION TEST")
    for gi, g in enumerate(GROUPS):
        res[g] = {}
        for h in ("0", "6", "9"):
            a = out["inclusion"][g][f"shed >= {MIN_SHED_DAYS} d"] if h == "0" else out["offset"][g][h]
            c = out["recall"][g][h]
            b = FD.load(g, tau=int(h) / 24.0, window=1.0)
            fa, fc = person(FD.load(g, tau=int(h) / 24.0), a), person(b, c)
            assert abs(fa.sum() - a["ssr"]) < 1e-3 * a["ssr"] and abs(fc.sum() - c["ssr"]) < 1e-3 * c["ssr"]
            idx = rng.integers(0, len(fa), (2000, len(fa)))
            d = b["n"] * np.log(fa[idx].sum(1) / fc[idx].sum(1))
            b["ss0"] = float(np.sum(b["W"] * (b["S"] - b["S"].sum() / b["n"]) ** 2))
            pm = BM.permutation(b, NP, SEED + 1310 + 10 * gi + int(h))
            res[g][h] = dict(daicc=float(b["n"] * np.log(fa.sum() / fc.sum())), ci=np.percentile(d, [2.5, 97.5]).tolist(),
                             p=pm["p"], r2_own=pm["r2_own"], r2_permuted=pm["r2_permuted"])
            r = res[g][h]
            print(f"  {g:16s} wash {h} h before: at the rating - 24 h mean = {r['daicc']:+.1f} ({r['ci'][0]:+.1f}, "
                  f"{r['ci'][1]:+.1f});  24 h mean, permuted viral loads: R2 {r['r2_own']:.3f} vs {r['r2_permuted']:.3f}, "
                  f"p = {r['p']:.4f}", flush=True)
    print("\nMEMORY VS NO MEMORY WITHOUT THE VOLUNTEERS WHOSE SCORES ARE ALL ZERO")
    for g in ALL_GROUPS:
        m = out["inclusion"][g]["all 18" if g == COVID else f"shed >= {MIN_SHED_DAYS} d"]
        b = FD.load(g)
        z = b["S"].sum(1) == 0
        n, N = b["n"] - int(b["W"][z].sum()), b["N"] - int(z.sum())
        zero[g] = dict(volunteers=int(z.sum()), scores=int(b["W"][z].sum()),
                       daicc=aicc(m["ssr_static"], n, N + 2) - aicc(m["ssr"], n, N + 3))
        print(f"  {g:16s} {zero[g]['volunteers']:3d} volunteers, {zero[g]['scores']:3d} scores;  dAICc = "
              f"{zero[g]['daicc']:.1f} (all volunteers {m['daicc']:.1f})")
    return res, zero


if __name__ == "__main__":
    W = int(os.environ.get("WORKERS", "8"))
    NP = int(os.environ.get("NPERM", "5000"))
    if sys.argv[1:] == ["readings"]:
        out = J("robustness.json")
        out["readings"], out["zero"] = readings(out)
        save(out, "robustness.json")
        sys.exit(0)
    out = {k: {} for k in ("inclusion", "unadjusted", "step", "previous", "next", "recall", "offset", "log_titer")}
    tasks = []
    for gi, g in enumerate(GROUPS):
        for ms in (1, MIN_SHED_DAYS, 3):
            seed = SEED + 300 + gi if ms == MIN_SHED_DAYS else SEED + 700 + 10 * gi + ms
            tasks.append((("inclusion", g, f"shed >= {ms} d"), g, f"shed >= {ms} d", seed, dict(min_shed=ms)))
    tasks += [(("inclusion", COVID, "all 18"), COVID, "all 18", SEED + 300 + len(GROUPS), {}),
              (("inclusion", COVID, "untreated 12"), COVID, "untreated 12", SEED + 791, dict(untreated=True)),
              (("inclusion", COVID, "daily means"), COVID, "daily means as input", SEED + 792, dict(daily=True))]
    tasks += [(("unadjusted", g), g, "unadjusted score", SEED + 800 + gi, dict(score="jackson"))
              for gi, g in enumerate(GROUPS)]
    for k, (key, label, kw) in enumerate((("step", "first sample from t = 0", dict(step0=True)),
                                          ("previous", "hold previous sample", dict(interp="previous")),
                                          ("next", "hold next sample", dict(interp="next")))):
        tasks += [((key, g), g, label, SEED + 820 + 20 * k + gi, kw) for gi, g in enumerate(ALL_GROUPS)]
    # the score as the mean of S over the 24 h before the rating, the wash taken `h` hours before the rating
    for k, h in enumerate((0, 6, 9, 12, 18)):
        tasks += [(("recall", g, str(h)), g, f"recall, wash {h:2d} h before", SEED + 900 + 10 * k + gi,
                   dict(tau=h / 24.0, window=1.0)) for gi, g in enumerate(GROUPS)]
    # the score as S at the time of the rating, w/o averaging
    for k, h in enumerate((6, 9)):
        tasks += [(("offset", g, str(h)), g, f"rating {h:2d} h after the wash", SEED + 960 + 10 * k + gi,
                   dict(tau=h / 24.0)) for gi, g in enumerate(GROUPS)]
    with ProcessPoolExecutor(max_workers=W) as ex:
        res = list(ex.map(run, tasks))
    heads = {"inclusion": "MODEL WITH MEMORY UNDER DIFFERENT INCLUSION RULES",
             "unadjusted": "\nMODEL WITH MEMORY, TOTAL JACKSON SCORE WITHOUT THE BASELINE ADJUSTMENT",
             "step": "\nMODEL WITH MEMORY, INPUT BETWEEN SAMPLES FILLED IN DIFFERENTLY",
             "recall": "\nMODEL WITH MEMORY, SCORE AS THE MEAN OVER THE 24 H BEFORE THE RATING",
             "offset": "\nMODEL WITH MEMORY, SCORE AT THE TIME OF THE RATING, WASH TAKEN EARLIER"}
    for key, line, r in res:
        if key[0] in heads:
            print(heads.pop(key[0]))
        print(line)
        d = out[key[0]]
        for k in key[1:-1]:
            d = d.setdefault(k, {})
        d[key[-1]] = r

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
    out["readings"], out["zero"] = readings(out)
    save(out, "robustness.json")
