"""
Viral kinetics with a symptom compartment.

Fixed from independent measurements:
  k, the eclipse exit rate, and c, the viral clearance rate

Estimated in two stages:
  beta, delta, p and V(0) from log10 viral load, with observations below the
  detection limit treated as censored;
  then the symptom parameters from the symptom scores, with E(t), I(t) and
  V(t) carried forward unchanged.

Five forms of the symptom drive are compared:
  EI   a_E*E + a_I*I       I   a_I*I       E   a_E*E
  V    a_V*V               Vq  a_V*V^q
The first four are linear in the model compartments. The last is the power
law of the empirical relation, evaluated on the model viral load.

The symptom equation is linear in its coefficients, so for given gamma (and
q) they are a non-negative least-squares solution and the search runs over
gamma (and q) only.

SARS-CoV-2: each untreated participant (7 to 18) is fitted alone, with a
residual bootstrap. The symptom parameters are then also fitted with gamma
and q shared between participants, to ask whether they are personal.
Cold studies: five or six daily titers per person do not support a
person-level fit, so each group is fitted with one parameter set to all of
its participants at once, with a bootstrap over participants.
"""
import os, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize_scalar, nnls
from model import simulate, response, r0, tinf, K_ECL, C_VIR
from common import (GROUPS, COVID, SEED, TITER_LODS, QPCR_LLOQ, QPCR_BELOW, load_cold, load_covid,
                    censored_residuals, aicc, latin_hypercube, screen_and_polish, polish, save)
warnings.filterwarnings("ignore")

NAMES = ["beta", "delta", "p", "V0"]
LO = np.array([-14.0, np.log10(0.05), 2.0, -6.0])     # log10 of beta, delta, p, V(0)
HI = np.array([-2.0, np.log10(50.0), 14.0, 4.0])
FORMS = ["EI", "I", "E", "V", "Vq"]
GRID = np.round(np.arange(0.0, 20.0001, 0.05), 4)
GAMMAS = np.logspace(-2, 2, 61)
QS = np.logspace(-2, np.log10(3.0), 25)


# ----------------------------------------------------------------------------
# viral equations
# ----------------------------------------------------------------------------
def log_v(theta, t, k=K_ECL, c=C_VIR):
    """log10 V at the (possibly repeated) times t."""
    beta, delta, p, V0 = 10 ** np.clip(np.asarray(theta, float), LO, HI)
    tu, inv = np.unique(t, return_inverse=True)
    s = simulate(tu, beta, delta, p, V0, k=k, c=c)
    if s is None:
        return None
    return np.log10(np.maximum(s[:, 3], 1e-30))[inv]


def ssr_v(theta, t, logv, cens, lod, k=K_ECL, c=C_VIR):
    m = log_v(theta, t, k, c)
    if m is None:
        return 1e30
    return float(np.sum(censored_residuals(m, logv, cens, lod) ** 2))


def starts(n, seed):
    """Latin hypercube in log10 of (R0, delta, p, V0), beta following from R0.
    A box in beta itself is mostly parameter sets with no infection."""
    z = latin_hypercube([0.1, LO[1], LO[2], LO[3]], [2.5, HI[1], HI[2], 1.0], n,
                        np.random.default_rng(seed))
    lb = z[:, 0] + np.log10(C_VIR) + z[:, 1] - z[:, 2]
    return np.clip(np.column_stack([lb, z[:, 1], z[:, 2], z[:, 3]]), LO, HI)


def fit_viral(t, logv, cens, lod, seed=0, n_screen=200, n_keep=8):
    """Best of two independent multistart searches. Returns the parameters, the
    SSR and the SSR reached by the other search, as a check on convergence."""
    obj = lambda th: ssr_v(th, t, logv, cens, lod)
    runs = [screen_and_polish(obj, starts(n_screen, sd), n_keep=n_keep, screen_iter=300)
            for sd in (seed, seed + 7919)]
    runs.sort(key=lambda r: r[1])
    return np.clip(runs[0][0], LO, HI), runs[0][1], runs[1][1]


def trajectories(theta, k=K_ECL, c=C_VIR):
    beta, delta, p, V0 = 10 ** np.clip(np.asarray(theta, float), LO, HI)
    s = simulate(GRID, beta, delta, p, V0, k=k, c=c)
    return dict(E=s[:, 1], I=s[:, 2], V=s[:, 3])


def derived(theta):
    beta, delta, p, V0 = 10 ** np.asarray(theta, float)
    return dict(beta=beta, delta=delta, p=p, V0=V0, R0=r0(beta, delta, p),
                tinf_h=24.0 * tinf(beta, p))


# ----------------------------------------------------------------------------
# symptom equation
# ----------------------------------------------------------------------------
def drives(traj, form, q=1.0):
    """Rows are the unit drives of one form. V is scaled by its peak so that
    a_V stays on the symptom scale."""
    v = traj["V"] / traj["V"].max()
    return np.array({"EI": [traj["E"], traj["I"]], "I": [traj["I"]], "E": [traj["E"]],
                     "V": [v], "Vq": [v ** q]}[form])


def symptom_curve(D, a, gamma, t=None):
    S = np.asarray(a, float) @ response(GRID, D, gamma)
    return S if t is None else np.interp(t, GRID, S)


def _nnls(D, gamma, t, s):
    X = np.array([np.interp(t, GRID, r) for r in response(GRID, D, gamma)]).T
    scale = np.maximum(X.max(0), 1e-300)
    a, rn = nnls(X / scale, s)
    return rn ** 2, a / scale


def fit_gamma(D, t, s, gammas=GAMMAS):
    """Coefficients (non-negative) and gamma for the drives D."""
    vals = [_nnls(D, g, t, s)[0] for g in gammas]
    i = int(np.argmin(vals))
    r = minimize_scalar(lambda lg: _nnls(D, np.exp(lg), t, s)[0], method="bounded",
                        bounds=(np.log(gammas[max(i - 1, 0)]),
                                np.log(gammas[min(i + 1, len(gammas) - 1)])),
                        options=dict(xatol=1e-6))
    g = float(np.exp(r.x)) if r.fun < vals[i] else float(gammas[i])
    f, a = _nnls(D, g, t, s)
    return dict(a=a.tolist(), gamma=g, ssr=float(f))


def fit_form(traj, t, s, form, gammas=GAMMAS, qs=QS):
    if form != "Vq":
        return fit_gamma(drives(traj, form), t, s, gammas)
    at = lambda lq: fit_gamma(drives(traj, "Vq", 10 ** lq), t, s, gammas)
    lqs = np.log10(qs)
    vals = [at(lq)["ssr"] for lq in lqs]
    i = int(np.argmin(vals))
    r = minimize_scalar(lambda lq: at(lq)["ssr"], method="bounded",
                        bounds=(lqs[max(i - 1, 0)], lqs[min(i + 1, len(lqs) - 1)]),
                        options=dict(xatol=1e-4))
    lq = r.x if r.fun < vals[i] else lqs[i]
    return dict(at(lq), q=float(10 ** lq))


def all_forms(traj, t, s):
    out = {}
    for form in FORMS:
        f = fit_form(traj, t, s, form)
        f["K"] = len(f["a"]) + 1 + (form == "Vq")
        f["aicc"] = aicc(max(f["ssr"], 1e-9), len(s), f["K"])
        f["pred"] = symptom_curve(drives(traj, form, f.get("q", 1.0)), f["a"], f["gamma"], t).tolist()
        out[form] = f
    return out


# ----------------------------------------------------------------------------
# SARS-CoV-2, one participant at a time
# ----------------------------------------------------------------------------
def covid_people():
    d = load_covid(untreated_only=True)
    out = {}
    for pid, g in d.groupby("participant"):
        v = g[(g.series == "nose_pcr") & (g.t > 0)].sort_values("t")
        y = g[(g.series == "symptom") & (g.t > 0)].sort_values("t")   # from study day 1
        out[int(pid)] = dict(t=v.t.values, logv=v.value.values,
                             cens=v.value.values <= QPCR_BELOW + 1e-6,
                             ts=y.t.values, s=y.value.values.astype(float))
    return out


def _fit_person(a):
    pid, d = a
    theta, f, f2 = fit_viral(d["t"], d["logv"], d["cens"], QPCR_LLOQ, seed=SEED + pid)
    traj = trajectories(theta)
    n, nc = len(d["logv"]), int(d["cens"].sum())
    out = dict(log10_theta=theta.tolist(), ssr=f, ssr_other_seed=f2, n=n, n_censored=nc,
               rmse=float(np.sqrt(f / n)), aicc=aicc(f, n, 4),
               pred=log_v(theta, d["t"]).tolist(),
               t_peak=float(GRID[np.argmax(traj["V"])]),
               log10_peak=float(np.log10(traj["V"].max())), **derived(theta))
    out["symptomatic"] = bool(d["s"].max() > 0)
    out["n_s"] = len(d["s"])
    out["symptoms"] = all_forms(traj, d["ts"], d["s"])
    return pid, out


def _boot_person(a):
    """One residual-bootstrap replicate: viral load first, then symptoms on the
    refitted trajectories. Residuals are resampled among the quantified
    observations, and a synthetic value at or below the limit of quantification
    is censored, as the data are."""
    d, fit, seed = a
    rng = np.random.default_rng(seed)
    m = np.array(fit["pred"])
    res = (d["logv"] - m)[~d["cens"]]
    y = m + rng.choice(res, len(m))
    cens = y <= QPCR_LLOQ
    y[cens] = QPCR_BELOW
    obj = lambda th: ssr_v(th, d["t"], y, cens, QPCR_LLOQ)
    x, _ = polish(obj, np.array(fit["log10_theta"]), rounds=2, maxiter=400, fatol=1e-10, xatol=1e-8)
    x = np.clip(x, LO, HI)
    row = list(x)
    traj = trajectories(x)
    for form in FORMS:
        sp = np.array(fit["symptoms"][form]["pred"])
        ys = np.maximum(sp + rng.choice(d["s"] - sp, len(sp)), 0.0)
        f = fit_form(traj, d["ts"], ys, form, gammas=GAMMAS[::2], qs=QS[::2])
        row += [f["gamma"], *f["a"]] + ([f["q"]] if form == "Vq" else [])
    return row


def boot_columns():
    cols = [f"log10_{n}" for n in NAMES]
    for form in FORMS:
        cols += [f"gamma_{form}"] + ([f"aE_{form}", f"aI_{form}"] if form == "EI" else [f"a_{form}"])
        cols += ["q_Vq"] if form == "Vq" else []
    return cols


# ----------------------------------------------------------------------------
# SARS-CoV-2, symptom parameters shared between participants
# ----------------------------------------------------------------------------
def shared_tables(people, fits, ids):
    """Person-level symptom SSR with the coefficients profiled out:
    lin[form][gamma, person] and pw[q, gamma, person]."""
    lin = {f: np.empty((len(GAMMAS), len(ids))) for f in ("EI", "I", "E", "V")}
    pw = np.empty((len(QS), len(GAMMAS), len(ids)))
    for j, pid in enumerate(ids):
        d, traj = people[pid], trajectories(fits[pid]["log10_theta"])
        for form in lin:
            D = drives(traj, form)
            lin[form][:, j] = [_nnls(D, g, d["ts"], d["s"])[0] for g in GAMMAS]
        for iq, q in enumerate(QS):
            D = drives(traj, "Vq", q)
            pw[iq, :, j] = [_nnls(D, g, d["ts"], d["s"])[0] for g in GAMMAS]
    return lin, pw


def shared_fits(people, fits, nboot, seed):
    ids = [p for p in sorted(fits) if fits[p]["symptomatic"]]
    N, n = len(ids), int(sum(fits[p]["n_s"] for p in ids))
    lin, pw = shared_tables(people, fits, ids)
    trajs = {p: trajectories(fits[p]["log10_theta"]) for p in ids}

    def total(form, lg, lq=0.0):
        g, q = 10 ** np.clip(lg, -2, 2), 10 ** np.clip(lq, -2, np.log10(3.0))
        return sum(_nnls(drives(trajs[p], form, q), g, people[p]["ts"], people[p]["s"])[0] for p in ids)

    out = {"ids": ids, "N": N, "n": n, "models": {}}
    for form in FORMS:
        per = sum(fits[p]["symptoms"][form]["ssr"] for p in ids)
        Kp = sum(fits[p]["symptoms"][form]["K"] for p in ids)
        out["models"][f"{form}, personal"] = dict(ssr=float(per), K=Kp, aicc=aicc(per, n, Kp))
        na = 2 if form == "EI" else 1
        if form != "Vq":
            i = int(np.argmin(lin[form].sum(1)))
            x, f = polish(lambda z: total(form, z[0]), [np.log10(GAMMAS[i])], rounds=2, maxiter=200)
            out["models"][f"{form}, shared"] = dict(gamma=float(10 ** np.clip(x[0], -2, 2)), ssr=f,
                                                    K=na * N + 1, aicc=aicc(f, n, na * N + 1))
        else:
            iq, ig = np.unravel_index(np.argmin(pw.sum(2)), pw.shape[:2])
            x, f = polish(lambda z: total("Vq", z[1], z[0]), np.log10([QS[iq], GAMMAS[ig]]),
                          rounds=3, maxiter=400)
            q, g = float(10 ** np.clip(x[0], -2, np.log10(3.0))), float(10 ** np.clip(x[1], -2, 2))
            a = [float(_nnls(drives(trajs[p], "Vq", q), g, people[p]["ts"], people[p]["s"])[1][0])
                 for p in ids]
            out["models"]["Vq, shared"] = dict(q=q, gamma=g, ssr=f, K=N + 2, aicc=aicc(f, n, N + 2), a=a)
    # bootstrap over participants for the shared power-law drive
    rng = np.random.default_rng(seed)
    draws = np.empty((nboot, 2))
    for b in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        iq, ig = np.unravel_index(np.argmin(pw @ w), pw.shape[:2])
        draws[b] = QS[iq], GAMMAS[ig]
    out["ci"] = dict(q=np.percentile(draws[:, 0], [2.5, 97.5]).tolist(),
                     gamma=np.percentile(draws[:, 1], [2.5, 97.5]).tolist())
    out["draws"] = np.round(draws, 5).tolist()
    return out


# ----------------------------------------------------------------------------
# cold studies, pooled
# ----------------------------------------------------------------------------
def cold_arrays(group):
    d = load_cold(group)
    d = d[d.day > 0]
    return dict(subject=d.subject.values, t=d.day.values.astype(float), logv=d.titer.values,
                cens=d.titer.values == 0, s=d.jackson_adj.values.astype(float),
                lod=np.full(len(d), TITER_LODS[group]))


def fit_cold(d, seed=0, start=None, forms=FORMS):
    lod = float(d["lod"][0])
    obj = lambda th: ssr_v(th, d["t"], d["logv"], d["cens"], lod)
    f2 = np.nan
    if start is None:
        theta, f, f2 = fit_viral(d["t"], d["logv"], d["cens"], lod, seed=seed)
    else:
        theta, f = polish(obj, start, rounds=2, maxiter=400, fatol=1e-10, xatol=1e-8)
        theta = np.clip(theta, LO, HI)
    traj = trajectories(theta)
    n = len(d["logv"])
    out = dict(log10_theta=np.asarray(theta).tolist(), ssr=float(f), ssr_other_seed=float(f2), n=n,
               n_censored=int(d["cens"].sum()), rmse=float(np.sqrt(f / n)),
               N=len(np.unique(d["subject"])), **derived(theta))
    out["symptoms"] = {}
    for form in forms:
        s = fit_form(traj, d["t"], d["s"], form)
        s["K"] = len(s["a"]) + 1 + (form == "Vq")
        s["aicc"] = aicc(s["ssr"], n, s["K"])
        out["symptoms"][form] = s
    return out


def _boot_cold(a):
    group, start, seed = a
    d = cold_arrays(group)
    ids = np.unique(d["subject"])
    rng = np.random.default_rng(seed)
    idx = np.concatenate([np.where(d["subject"] == i)[0] for i in rng.choice(ids, len(ids))])
    f = fit_cold({k: v[idx] for k, v in d.items()}, start=np.array(start), forms=["I"])
    return f["log10_theta"] + [f["symptoms"]["I"]["gamma"]]


def ci(x):
    return np.percentile(np.asarray(x, float), [2.5, 97.5]).tolist()


if __name__ == "__main__":
    NB = int(os.environ.get("NBOOT", "1000"))
    W = int(os.environ.get("WORKERS", "9"))
    print("=" * 96)
    print("VIRAL KINETICS WITH A SYMPTOM COMPARTMENT")
    print("=" * 96)
    print(f"k = {K_ECL} /day, c = {C_VIR} /day (fixed); T(0) = 1")
    cols = boot_columns()
    out = {"k": K_ECL, "c": C_VIR, "names": NAMES, "forms": FORMS, "boot_columns": cols,
           "bounds_log10": [LO.tolist(), HI.tolist()]}

    # ---- SARS-CoV-2 ----------------------------------------------------------
    people = covid_people()
    with ProcessPoolExecutor(max_workers=W) as ex:
        fits = dict(ex.map(_fit_person, people.items()))
    print(f"\n--- {COVID}: {len(people)} untreated participants, residual bootstrap of {NB}")
    for pid in sorted(fits):
        f, d = fits[pid], people[pid]
        seeds = np.random.SeedSequence(SEED + 1000 + pid).spawn(NB)
        with ProcessPoolExecutor(max_workers=W) as ex:
            dr = np.array(list(ex.map(_boot_person, [(d, f, sd) for sd in seeds], chunksize=16)))
        th = dr[:, :4]
        dv = dict(beta=10 ** th[:, 0], delta=10 ** th[:, 1], p=10 ** th[:, 2], V0=10 ** th[:, 3])
        dv["R0"] = r0(dv["beta"], dv["delta"], dv["p"])
        dv["tinf_h"] = 24.0 * tinf(dv["beta"], dv["p"])
        for c in cols[4:]:
            dv[c] = dr[:, cols.index(c)]
        f["ci"] = {k: ci(v) for k, v in dv.items()}
        f["at_bound"] = {n: float(np.mean((th[:, j] <= LO[j] + 1e-6) | (th[:, j] >= HI[j] - 1e-6)))
                         for j, n in enumerate(NAMES)}
        f["draws"] = np.round(dr, 5).tolist()
        sy = f["symptoms"]
        b = min(sy[v]["aicc"] for v in FORMS)
        print(f"  P{pid:<2d} beta {f['beta']:.3g}  delta {f['delta']:.3g} ({f['ci']['delta'][0]:.3g}"
              f" - {f['ci']['delta'][1]:.3g})  p {f['p']:.3g}  R0 {f['R0']:.3g}  tinf {f['tinf_h']:.2f} h"
              f"  RMSE {f['rmse']:.2f}   " +
              ("dAICc " + " ".join(f"{v} {sy[v]['aicc'] - b:.1f}" for v in FORMS) +
               f"   q {sy['Vq']['q']:.2f}" if f["symptomatic"] else "no symptoms"))
    out[COVID] = {str(k): fits[k] for k in sorted(fits)}
    gap = max(f["ssr_other_seed"] / f["ssr"] - 1 for f in fits.values())
    print(f"  independent multistart searches agree: largest relative difference in SSR {gap:.1e}")

    sh = shared_fits(people, fits, NB, SEED + 2000)
    out["shared"] = sh
    best = min(m["aicc"] for m in sh["models"].values())
    print(f"\n  symptom parameters personal or shared, {sh['N']} symptomatic participants, "
          f"{sh['n']} symptom points")
    for k, m in sh["models"].items():
        print(f"    {k:14s} K = {m['K']:3d}  SSR = {m['ssr']:8.1f}  dAICc = {m['aicc'] - best:7.1f}"
              + (f"   gamma = {m['gamma']:.3g}" if "gamma" in m else "")
              + (f"  q = {m['q']:.3g}" if "q" in m else ""))
    print(f"    Vq, shared: q {sh['ci']['q'][0]:.3g} - {sh['ci']['q'][1]:.3g}, gamma "
          f"{sh['ci']['gamma'][0]:.3g} - {sh['ci']['gamma'][1]:.3g} (bootstrap over participants)")

    # ---- cold studies --------------------------------------------------------
    for gi, g in enumerate(GROUPS):
        d = cold_arrays(g)
        f = fit_cold(d, seed=SEED + gi)
        seeds = np.random.SeedSequence(SEED + 5000 + gi).spawn(NB)
        with ProcessPoolExecutor(max_workers=W) as ex:
            dr = np.array(list(ex.map(_boot_cold, [(g, f["log10_theta"], sd) for sd in seeds],
                                      chunksize=16)))
        th = dr[:, :4]
        dv = dict(beta=10 ** th[:, 0], delta=10 ** th[:, 1], p=10 ** th[:, 2], V0=10 ** th[:, 3],
                  gamma_I=dr[:, 4])
        dv["R0"] = r0(dv["beta"], dv["delta"], dv["p"])
        f["ci"] = {k: ci(v) for k, v in dv.items()}
        f["at_bound"] = {n: float(np.mean((th[:, j] <= LO[j] + 1e-6) | (th[:, j] >= HI[j] - 1e-6)))
                         for j, n in enumerate(NAMES)}
        f["draws"] = np.round(dr, 5).tolist()
        sy = f["symptoms"]
        b = min(sy[v]["aicc"] for v in FORMS)
        print(f"\n--- {g}: {f['N']} people, {f['n']} titers ({f['n_censored']} undetected)")
        print(f"    beta {f['beta']:.3g}  delta {f['delta']:.3g}  p {f['p']:.3g}  V0 {f['V0']:.3g}"
              f"  R0 {f['R0']:.3g} ({f['ci']['R0'][0]:.3g} - {f['ci']['R0'][1]:.3g})  RMSE {f['rmse']:.2f}")
        print(f"    delta at a bound in {100 * f['at_bound']['delta']:.0f}% of replicates; second "
              f"multistart search SSR differs by {f['ssr_other_seed'] / f['ssr'] - 1:.1e}")
        print("    dAICc " + " ".join(f"{v} {sy[v]['aicc'] - b:.1f}" for v in FORMS))
        out[g] = f
    save(out, "fit_kinetic.json")
