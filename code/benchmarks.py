# reference models, a permutation test of whose viral load goes with whose symptoms, and simulation checks
import os, sys, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fit_drive as FD
from fit_drive import QS, GS, RS, QC, GC, RC, load, curves, curve_grid, ssr_grid, _ssr, template, refine
from model import response
from common import ALL_GROUPS, GROUPS, SEED, load_cold, aicc, polish, J, save
warnings.filterwarnings("ignore")

QP, GP = QC[::2], GC[::2]


def entry(b, f, K, **kw):
    return dict(ssr=float(f), K=int(K), aicc=aicc(float(f), b["n"], K), r2=1.0 - float(f) / b["ss0"], **kw)


def references(b):
    S, W, N = b["S"], b["W"], b["N"]
    out = {}
    mean = S.sum(1) / W.sum(1)
    out["personal constant"] = entry(b, np.sum(W * (S - mean[:, None]) ** 2), N)

    one = lambda lg: float(_ssr(curves(b, 0.0, 10.0 ** np.clip(lg, -2, 2), 1.0), S)[0].sum())
    i = int(np.argmin([one(np.log10(g)) for g in GS]))
    x, f = polish(lambda z: one(z[0]), [np.log10(GS[i])], rounds=2, maxiter=200)
    out["constant input"] = entry(b, f, N + 1, gamma=float(10.0 ** np.clip(x[0], -2, 2)))

    f, _, m = template(S, W)
    out["time course"] = entry(b, f.sum(), N + S.shape[1] - 1, shape=m.tolist())

    # viral load of the day before, w/o memory
    def lagged(q, r):
        D, M = FD.parts(b, q)
        X = D + r * FD.below_level(b, q) * M
        Xl = np.array([np.interp(b["tout"] - 1.0, b["t"], x) for x in X]) * W
        return float(_ssr(Xl, S)[0].sum())
    tab = np.array([[lagged(q, r) for r in RS] for q in QS])
    iq, ir = np.unravel_index(np.argmin(tab), tab.shape)
    lo, hi = np.array([np.log10(QS[0]), 0.0]), np.array([np.log10(QS[-1]), 1.0])
    x, f = polish(lambda z: lagged(10.0 ** np.clip(z[0], lo[0], hi[0]), np.clip(z[1], 0, 1)),
                  [np.log10(QS[iq]), RS[ir]], rounds=2, maxiter=400)
    out["one-day lag"] = entry(b, f, N + 2, q=float(10.0 ** np.clip(x[0], lo[0], hi[0])),
                               r=float(np.clip(x[1], 0, 1)))

    # input proportional to log10 V above a level c, w/ memory. c = limit and nothing below it, or c and r free
    low = b["below"]
    M = FD.to_grid(b, low.astype(float))

    def logged(c, lg, r):
        D = np.where(low, 0.0, b["logv"] - c)
        D[:, 0] = 0.0
        X = FD.to_grid(b, D) + r * (b["lod"] - c) * M
        return float(_ssr(FD.observe(b, X, 10.0 ** np.clip(lg, -2, 2)) * W, S)[0].sum())
    i = int(np.argmin([logged(b["lod"], np.log10(g), 0.0) for g in GS]))
    x, f = polish(lambda z: logged(b["lod"], z[0], 0.0), [np.log10(GS[i])], rounds=2, maxiter=200)
    out["log input"] = entry(b, f, N + 1, gamma=float(10.0 ** np.clip(x[0], -2, 2)))
    cl = lambda z: (b["lod"] - np.clip(z[0], 0.0, 8.0), z[1], np.clip(z[2], 0.0, 1.0))
    best = (np.inf, None)
    for d0 in (0.0, 0.5, 2.0, 5.0):
        for r0 in (0.0, 0.5, 1.0):
            x, f = polish(lambda z: logged(*cl(z)), [d0, np.log10(GS[i]), r0], rounds=3, maxiter=600)
            best = min(best, (f, tuple(x)), key=lambda v: v[0])
    c, lg, r = cl(np.array(best[1]))
    out["log input, free level"] = entry(b, best[0], N + 3, level=float(c), gamma=float(10.0 ** np.clip(lg, -2, 2)),
                                         r=float(r))
    return out


# ssr of person i's scores with person j's viral load, on a coarse grid
def pair_table(b):
    R = curve_grid(b, QP, GP, RC, mask=False).reshape(-1, b["N"], b["S"].shape[1]).astype(float)
    S, W = b["S"], b["W"]
    ss = np.sum(S * S, axis=1)
    tab = np.empty((len(R), b["N"], b["N"]), np.float32)
    for g, Rg in enumerate(R):
        rs, rr = S @ Rg.T, W @ (Rg * Rg).T
        tab[g] = ss[:, None] - np.where(rr > 0, np.maximum(rs, 0.0) ** 2 / np.where(rr > 0, rr, 1.0), 0.0)
    return tab


def permutation(b, nperm, seed):
    tab = pair_table(b)
    i = np.arange(b["N"])
    obs = float(tab[:, i, i].sum(1).min())
    rng = np.random.default_rng(seed)
    perm = np.array([tab[:, i, rng.permutation(b["N"])].sum(1).min() for _ in range(nperm)])
    return dict(observed=obs, median=float(np.median(perm)), lowest=float(perm.min()),
                p=float((1 + np.sum(perm <= obs)) / (1 + nperm)), nperm=nperm,
                r2_own=1.0 - obs / b["ss0"], r2_permuted=1.0 - float(np.median(perm)) / b["ss0"],
                r2_quantiles=(1.0 - np.percentile(perm, [100, 97.5, 75, 50, 25, 2.5, 0]) / b["ss0"]).tolist())


def grid_min(tab, static=False):
    idx = np.unravel_index(np.argmin(tab), tab.shape)
    q = refine(QC, tab[:, idx[1], idx[2]], idx[0])
    g = np.nan if static else refine(GC, tab[idx[0], :, idx[2]], idx[1])
    return q, g, refine(RC, tab[idx[0], idx[1], :], idx[2], log=False), float(tab[idx])


# simulate scores from a fitted model w/ resampled residuals, rounded and cut at zero like the data
def simulations(b, fit_m, fit_s, nsim, seed):
    S, W, N, n = b["S"], b["W"], b["N"], b["n"]
    Rm, Rs = curve_grid(b, QC, GC, RC), curve_grid(b, QC, None, RC)
    rng = np.random.default_rng(seed)
    out = {}
    for name, f, g in (("memory", fit_m, fit_m["gamma"]), ("static", fit_s, None)):
        mu = np.array(f["a"])[:, None] * curves(b, f["q"], g, f["r"])
        res = (S - mu)[W > 0]
        rows = []
        for _ in range(nsim):
            Y = np.maximum(np.round(mu + rng.choice(res, mu.shape)), 0.0) * W
            qm, gm, rm, fm = grid_min(ssr_grid(Rm, Y).sum(-1))
            _, _, _, fs = grid_min(ssr_grid(Rs, Y).sum(-1), static=True)
            rows.append((qm, gm, rm, aicc(max(fs, 1e-9), n, N + 2) - aicc(max(fm, 1e-9), n, N + 3)))
        rows = np.array(rows)
        pc = lambda v: np.percentile(v, [2.5, 50, 97.5]).tolist()
        out[name] = dict(q=pc(rows[:, 0]), gamma=pc(rows[:, 1]), r=pc(rows[:, 2]), daicc=pc(rows[:, 3]),
                         daicc_max=float(rows[:, 3].max()), nsim=nsim)
    out["truth"] = dict(q=fit_m["q"], gamma=fit_m["gamma"], r=fit_m["r"])
    return out


# quantified log10 loads as a day mean + a person mean + what is left. sd of what is left, w/ the
# degrees of freedom of the two sets of means taken off
def decompose(b):
    L = b["logv"]
    ok = ~b["below"] & np.broadcast_to(b["P"].sum(1) > 0, L.shape)
    ok[:, 0] = False
    p, m = np.zeros(b["N"]), np.zeros(L.shape[1])
    for _ in range(200):
        m = np.array([np.mean(L[ok[:, j], j] - p[ok[:, j]]) if ok[:, j].any() else 0.0 for j in range(L.shape[1])])
        p = np.array([np.mean(L[i, ok[i]] - m[ok[i]]) if ok[i].any() else 0.0 for i in range(b["N"])])
    fit = p[:, None] + m[None, :]
    e = np.where(ok, L - fit, 0.0)
    df = ok.sum() - (ok.any(0).sum() + ok.any(1).sum() - 1)
    return ok, fit, e, float(np.sqrt(np.sum(e ** 2) / df))


# weight lam that the shrunken model returns when the person's own true viral load is the input (lam = 1)
# and a fraction 1 - rho of the person's own day-to-day variation in the measured loads is error.
# the simulated loads keep the variance of the measured ones for every rho
def noise_only(group, fit_m, rhos, nsim, seed, **kw):
    b = load(group, **kw)
    S, W, N = b["S"], b["W"], b["N"]
    a = np.array(fit_m["a"])[:, None]
    res = (S - a * curves(b, fit_m["q"], fit_m["gamma"], fit_m["r"]))[W > 0]
    ok, fit, e, sd = decompose(b)
    rng = np.random.default_rng(seed)
    one = np.ones(N)
    tab = FD.shrunk_ssr(curve_grid(b, QP, GP, RC), S, W, one, FD.LS)
    obs = float(FD.LS[np.unravel_index(np.argmin(tab), tab.shape)[3]])
    out = dict(sd=sd, cells=int(ok.sum()), observed_grid=obs, rho={})
    for rho in rhos:
        true = dict(b)
        true["logv"] = np.where(ok, np.maximum(fit + np.sqrt(rho) * e, b["lod"]), b["logv"])
        mu = a * curves(true, fit_m["q"], fit_m["gamma"], fit_m["r"])
        lam = np.empty(nsim)
        for k in range(nsim):
            c = dict(b)
            lv = np.where(ok, true["logv"] + np.sqrt(1.0 - rho) * sd * rng.standard_normal(ok.shape), b["logv"])
            c["below"] = b["below"] | (ok & (lv < b["lod"]))
            c["logv"] = np.minimum(lv, 20.0)
            c["S"] = np.maximum(np.round(mu + rng.choice(res, mu.shape)), 0.0) * W
            tab = FD.shrunk_ssr(curve_grid(c, QP, GP, RC), c["S"], W, one, FD.LS)
            lam[k] = FD.LS[np.unravel_index(np.argmin(tab), tab.shape)[3]]
        out["rho"][f"{rho:g}"] = dict(lam=np.percentile(lam, [2.5, 50, 97.5]).tolist(), mean=float(lam.mean()),
                                      at_or_below=float(np.mean(lam <= obs + 1e-9)), nsim=nsim)
    return out


def noise_task(a):
    return noise_only(*a)


# pcs1 also records whether a wash was culture positive. give washes w/o a titer their own level
# depending on that record
def culture_split(group, fit_m, nboot, seed):
    b = load(group)
    S, W, N, n = b["S"], b["W"], b["N"], b["n"]
    d = load_cold(group)
    shed = d.pivot(index="subject", columns="day", values="shed").loc[b["ids"]].values == 1
    low = b["below"]
    M1, M0 = FD.to_grid(b, (low & shed).astype(float)), FD.to_grid(b, (low & ~shed).astype(float))

    def curves2(q, g, r1, r0):
        D = FD.parts(b, q)[0]
        return response(b["t"], D + FD.below_level(b, q) * (r1 * M1 + r0 * M0), g)[:, b["out"]] * W

    lo, hi = np.r_[FD.LO[:2], 0.0, 0.0], np.r_[FD.HI[:2], 1.0, 1.0]
    un = lambda z: (10.0 ** z[0], 10.0 ** z[1], z[2], z[3])
    obj = lambda z: float(_ssr(curves2(*un(np.clip(z, lo, hi))), S)[0].sum())
    z0 = [np.log10(fit_m["q"]), np.log10(fit_m["gamma"]), fit_m["r"], fit_m["r"]]
    best = (np.inf, None)
    for start in (z0, z0[:2] + [1.0, 0.2], z0[:2] + [0.2, 1.0]):
        x, f = polish(obj, start, rounds=3, maxiter=1200)
        best = min(best, (f, tuple(np.clip(x, lo, hi))), key=lambda v: v[0])
    f, z = best
    q, g, r1, r0 = un(np.array(z))
    # bootstrap over people of the two levels, q and gamma held at their estimates
    rs = np.linspace(0.0, 1.0, 21)
    D = FD.parts(b, q)[0]
    u = FD.below_level(b, q)
    RD, R1, R0 = (response(b["t"], A, g)[:, b["out"]] * W for A in (D, u * M1, u * M0))
    R = RD[None, None] + rs[:, None, None, None] * R1[None, None] + rs[None, :, None, None] * R0[None, None]
    tab = ssr_grid(R, S)
    rng = np.random.default_rng(seed)
    draws = np.empty((nboot, 2))
    for k in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        i, j = np.unravel_index(np.argmin(tab @ w), tab.shape[:2])
        draws[k] = rs[i], rs[j]
    pc = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    return dict(q=q, gamma=g, r_positive=r1, r_negative=r0, ssr=f, K=N + 4, aicc=aicc(f, n, N + 4),
                daicc=fit_m["aicc"] - aicc(f, n, N + 4), n_positive=int((low & shed).sum()),
                n_negative=int((low & ~shed).sum()), ci_positive=pc(draws[:, 0]), ci_negative=pc(draws[:, 1]),
                frac_positive_higher=float(np.mean(draws[:, 0] > draws[:, 1])))


if __name__ == "__main__":
    NP = int(os.environ.get("NPERM", "5000"))
    NS = int(os.environ.get("NSIM", "500"))
    NB = int(os.environ.get("NBOOT", "1000"))
    todo = sys.argv[1:] or ["groups", "transfer", "noise", "culture"]
    D = J("fit_drive.json")["power"]
    out = J("benchmarks.json") or {}
    if "groups" in todo:
        out["groups"] = {}
        print("REFERENCE MODELS, AICc MINUS THAT OF THE MODEL WITH MEMORY AND THE PERSON'S OWN VIRAL LOAD")
        for gi, g in enumerate(ALL_GROUPS):
            b = load(g)
            S = b["S"]
            b["ss0"] = float(np.sum(b["W"] * (S - S.sum() / b["n"]) ** 2))
            r = dict(models=references(b), permutation=permutation(b, NP, SEED + 900 + gi),
                     simulations=simulations(b, D[g]["memory"], D[g]["static"], NS, SEED + 950 + gi))
            out["groups"][g] = r
            m, p, s = D[g]["memory"]["aicc"], r["permutation"], r["simulations"]
            print(f"  {g:16s} " + "  ".join(f"{k} {v['aicc'] - m:+.1f}" for k, v in r["models"].items()))
            print(f"  {'':16s} permuted viral loads: SSR {p['observed']:.0f} vs median {p['median']:.0f}, "
                  f"p = {p['p']:.4f};  simulated w/ memory: gamma {s['memory']['gamma'][1]:.2f} "
                  f"({s['memory']['gamma'][0]:.2f} - {s['memory']['gamma'][2]:.2f}), truth "
                  f"{s['truth']['gamma']:.2f};  simulated w/o memory: largest dAICc "
                  f"{s['static']['daicc_max']:.1f}, observed {D[g]['daicc']:.1f}", flush=True)

    if "transfer" in todo:
        out["transfer"] = {}
        print("\nPARAMETERS OF ONE RHINOVIRUS 39 STUDY APPLIED TO THE OTHER")
        g1, _, g3, _ = list(GROUPS)
        for src, dst in ((g1, g3), (g3, g1)):
            b = load(dst)
            b["ss0"] = float(np.sum(b["W"] * (b["S"] - b["S"].sum() / b["n"]) ** 2))
            own = D[dst]["memory"]
            row = dict(ssr_own=own["ssr"], r2_own=own["r2"], aicc_own=own["aicc"])
            for key in ("memory", "shrunk"):
                m = D[src][key]
                f = FD.total(b, m["q"], m["gamma"], m["r"], m["lam"])[0]
                row[key] = dict(ssr=f, r2=1.0 - f / b["ss0"], aicc=aicc(f, b["n"], b["N"]),
                                r2_own=D[dst][key]["r2"], ssr_own=D[dst][key]["ssr"])
            # the common time course of the other study, each person's scale refit
            m = np.array(out["groups"][src]["models"]["time course"]["shape"])
            f = float(_ssr(m[None, :] * b["W"], b["S"])[0].sum())
            tc = out["groups"][dst]["models"]["time course"]
            row["time course"] = dict(ssr=f, r2=1.0 - f / b["ss0"], aicc=aicc(f, b["n"], b["N"]),
                                      r2_own=tc["r2"], ssr_own=tc["ssr"])
            out["transfer"][f"{src} -> {dst}"] = row
            print(f"  {src} -> {dst}: R2 = {row['memory']['r2']:.3f} (own parameters {own['r2']:.3f}); w/ "
                  f"the shrunken input {row['shrunk']['r2']:.3f} ({row['shrunk']['r2_own']:.3f}); common "
                  f"time course {row['time course']['r2']:.3f} ({tc['r2']:.3f})")

    if "noise" in todo:
        out["noise"] = {}
        print("\nWEIGHT OF THE PERSON'S OWN VIRAL LOAD WHEN PART OF ITS DAY-TO-DAY VARIATION IS MEASUREMENT ERROR")
        tasks = [(g, D[g]["memory"], (1.0, 0.75, 0.5, 0.25, 0.0), NS, SEED + 990 + gi) for gi, g in enumerate(ALL_GROUPS)]
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            res = list(ex.map(noise_task, tasks))
        for g, r in zip(ALL_GROUPS, res):
            out["noise"][g] = r
            print(f"  {g:16s} sd of a person's loads about the day and person means = {r['sd']:.2f} ({r['cells']} "
                  f"loads); observed lam = {D[g]['shrunk']['lam']:.2f}, {r['observed_grid']:.1f} on the grid")
            print(f"  {'':16s} lam (median, 95% range) and fraction at or below the observed one, by the share rho "
                  "that is real: " + "; ".join(f"{k}: {v['lam'][1]:.1f} ({v['lam'][0]:.1f} - {v['lam'][2]:.1f}), "
                                               f"{v['at_or_below']:.3f}" for k, v in r["rho"].items()), flush=True)

    if "culture" in todo:
        out["culture"] = {}
        print("\nWASHES WITHOUT A TITER, SPLIT BY THE CULTURE RECORD (PCS1)")
        for gi, g in enumerate(list(GROUPS)[:2]):
            r = culture_split(g, D[g]["memory"], NB, SEED + 980 + gi)
            out["culture"][g] = r
            print(f"  {g:16s} culture positive ({r['n_positive']} washes): r = {r['r_positive']:.2f} "
                  f"({r['ci_positive'][0]:.2f} - {r['ci_positive'][1]:.2f});  negative ({r['n_negative']}): "
                  f"r = {r['r_negative']:.2f} ({r['ci_negative'][0]:.2f} - {r['ci_negative'][1]:.2f});  "
                  f"dAICc vs one level {r['daicc']:+.1f};  positive higher in "
                  f"{100 * r['frac_positive_higher']:.0f}% of bootstrap samples")
    save(out, "benchmarks.json")
