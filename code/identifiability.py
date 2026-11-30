"""
Identifiability analysis for the kinetic model with a symptom compartment.

Three calculations, selected by the command-line argument (default: all):

  struct   Structural (local) identifiability by the rank of the relative
           log-sensitivity matrix of the two observables, log10 V and S, with
           respect to every parameter, with a positive control that releases
           T(0) and so introduces one exact scaling degeneracy, which must
           come out as a rank deficiency of exactly one.

  profile  Practical identifiability by likelihood profile: each parameter is
           fixed on a grid, the remaining parameters are re-optimised, and the
           confidence set is the set of values with
               SSR <= SSR_min * exp(chi2_{1,0.95}/n),
           n being the number of quantified viral load measurements.
           The finite-sample F threshold is reported alongside. The two fixed
           rates c and k are profiled by releasing them one at a time.

  sens     Sensitivity of the estimates to the two fixed rates, each halved
           and doubled.

All times are days. Run from the code/ directory, after fit_kinetic.py.
"""
from __future__ import annotations
import sys, os, warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import chi2, f as fdist
import model as M
from model import simulate, response, K_ECL, C_VIR
import fit_kinetic as FK
from fit_kinetic import LO, HI, NAMES, FORMS, GRID, GAMMAS, QS
from common import (GROUPS, COVID, QPCR_LLOQ, censored_residuals, polish, aicc, J, save)

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
KIN = J("fit_kinetic.json")
LN10 = np.log(10.0)


# ----------------------------------------------------------------------------
# STRUCTURAL: rank of the relative log-sensitivity matrix
# ----------------------------------------------------------------------------
def observables(par, t, form):
    """log10 V and S on the uniform grid t, from a named parameter dictionary."""
    s = simulate(t, par["beta"], par["delta"], par["p"], par["V0"], k=par["k"], c=par["c"],
                 T0=par["T0"])
    if s is None or np.any(s[1:, 3] <= 0):
        return None
    if form == "EI":
        S = par["aE"] * response(t, s[:, 1], par["gamma"]) + par["aI"] * response(t, s[:, 2], par["gamma"])
    else:
        S = par["aV"] * response(t, s[:, 3] ** par["q"], par["gamma"])
    return np.log10(s[1:, 3]), S[1:]


def log_sens_matrix(par, names, t, form, h=1e-4):
    """Column j is the sensitivity to ln(theta_j), by central differences in a
    relative step: d ln V / d ln theta_j stacked on (dS / d ln theta_j) / max S.
    Both blocks are dimensionless, and scaling rows does not change the rank."""
    base = observables(par, t, form)
    if base is None:
        return None
    cols = []
    for nm in names:
        hi, lo = dict(par), dict(par)
        hi[nm], lo[nm] = par[nm] * (1 + h), par[nm] * (1 - h)
        a, b = observables(hi, t, form), observables(lo, t, form)
        if a is None or b is None:
            return None
        cols.append(np.concatenate([LN10 * (a[0] - b[0]), (a[1] - b[1]) / base[1].max()]) / (2 * h))
    return np.column_stack(cols)


def rank_report(S, names, tol_rel=1e-6):
    _, sv, Vt = np.linalg.svd(S, full_matrices=False)
    rank = int(np.sum(sv > tol_rel * sv[0]))
    return dict(rank=rank, ncol=len(names), smin_over_smax=float(sv[-1] / sv[0]),
                null_direction=dict(zip(names, np.round(Vt[-1], 4).tolist())))


def struct_point(theta, form, sym):
    """Parameter dictionary at a fitted point. Both symptom coefficients of the
    EI form are made positive, each carrying half of the fitted drive, because
    a log-sensitivity is undefined at a coefficient of exactly zero."""
    beta, delta, p, V0 = 10 ** np.asarray(theta, float)
    par = dict(beta=beta, delta=delta, p=p, V0=V0, c=C_VIR, k=K_ECL, T0=1.0)
    if form == "EI":
        traj = FK.trajectories(theta)
        aI = max(sym["I"]["a"][0], 1e-3)
        par.update(aE=0.5 * aI * traj["I"].mean() / traj["E"].mean(), aI=0.5 * aI,
                   gamma=min(sym["I"]["gamma"], 10.0))
    else:
        par.update(aV=1.0, q=min(max(sym["Vq"]["q"], 0.05), 2.0), gamma=min(sym["Vq"]["gamma"], 10.0))
    return par


def do_struct():
    M._RTOL, M._ATOL = 1e-11, 1e-16
    t = np.linspace(0.0, 18.0, 361)
    names = {"EI": ["beta", "delta", "p", "c", "k", "V0", "aE", "aI", "gamma"],
             "Vq": ["beta", "delta", "p", "c", "k", "V0", "aV", "q", "gamma"]}
    out = {}
    print("STRUCTURAL IDENTIFIABILITY, observables log10 V and S")
    points = {f"P{k}": (v["log10_theta"], v["symptoms"]) for k, v in KIN[COVID].items()
              if v["symptomatic"]}
    generic = dict(I=dict(a=[20.0], gamma=0.5), Vq=dict(q=0.3, gamma=0.5))
    points["generic"] = ([-7.5, 0.2, 10.0, -2.0], generic)
    for form in ("EI", "Vq"):
        out[form] = {}
        print(f"\n  form {form}: {', '.join(names[form])}")
        for label, (theta, sym) in points.items():
            par = struct_point(theta, form, sym)
            S = log_sens_matrix(par, names[form], t, form)
            r = rank_report(S, names[form])
            if form == "EI":
                i, j = names[form].index("aE"), names[form].index("aI")
                r["cos_aE_aI"] = float(S[:, i] @ S[:, j] / np.linalg.norm(S[:, i]) / np.linalg.norm(S[:, j]))
            Sc = log_sens_matrix(par, names[form] + ["T0"], t, form)
            c = rank_report(Sc, names[form] + ["T0"])
            r["control"] = c
            out[form][label] = r
            print(f"    {label:8s} rank {r['rank']}/{r['ncol']}  smin/smax {r['smin_over_smax']:.2e}"
                  + (f"  cos(aE, aI) {r['cos_aE_aI']:.4f}" if form == "EI" else "")
                  + f"   control rank {c['rank']}/{c['ncol']}  smin/smax {c['smin_over_smax']:.1e}")
        nd = out[form]["generic"]["control"]["null_direction"]
        print("    control null direction at the generic point: " +
              ", ".join(f"{k} {v:+.3f}" for k, v in nd.items() if abs(v) > 1e-3))
    M._RTOL, M._ATOL = 1e-8, 1e-12
    return out


# ----------------------------------------------------------------------------
# PRACTICAL: likelihood profiles
# ----------------------------------------------------------------------------
def _classify(grid, prof, thr, best):
    inside = prof <= thr
    if not inside.any():
        return "identifiable", best, best
    lo_i, hi_i = np.where(inside)[0][0], np.where(inside)[0][-1]
    left_open, right_open = lo_i == 0, hi_i == len(grid) - 1
    lo = -np.inf if left_open else grid[lo_i]
    hi = np.inf if right_open else grid[hi_i]
    if left_open and right_open:
        return "unbounded", lo, hi
    if left_open or right_open:
        return "one-sided", lo, hi
    return "identifiable", lo, hi


def _viral_data(label):
    if label in GROUPS:
        d = FK.cold_arrays(label)
        return d["t"], d["logv"], d["cens"], float(d["lod"][0]), KIN[label]
    d = FK.covid_people()[int(label)]
    return d["t"], d["logv"], d["cens"], QPCR_LLOQ, KIN[COVID][label]


def _profile_viral(a):
    """Profile one viral parameter of one fit. The free set is the four fitted
    parameters; c and k are released when they are the profiled one."""
    label, name, npts = a
    t, logv, cens, lod, fit = _viral_data(label)
    th = np.array(fit["log10_theta"])
    base = dict(zip(NAMES, th), c=np.log10(C_VIR), k=np.log10(K_ECL))
    free = [n for n in NAMES if n != name]
    lo = np.array([LO[NAMES.index(n)] for n in free])
    hi = np.array([HI[NAMES.index(n)] for n in free])
    span = dict(beta=(th[0] - 2.5, th[0] + 2.5), delta=(LO[1], HI[1]), p=(th[2] - 3, th[2] + 3),
                V0=(LO[3], HI[3]), c=(-0.3, 2.3), k=(-0.3, 2.3))[name]
    grid = np.unique(np.concatenate([np.linspace(*span, npts), [base[name]]]))

    def obj(z, g):
        par = dict(base)
        par[name] = g
        par.update(zip(free, np.clip(z, lo, hi)))
        s = simulate(np.unique(t), 10 ** par["beta"], 10 ** par["delta"], 10 ** par["p"],
                     10 ** par["V0"], k=10 ** par["k"], c=10 ** par["c"])
        if s is None:
            return 1e30
        m = np.log10(np.maximum(s[:, 3], 1e-30))[np.searchsorted(np.unique(t), t)]
        return float(np.sum(censored_residuals(m, logv, cens, lod) ** 2))

    x0 = np.array([base[n] for n in free])
    i0 = int(np.argmin(np.abs(grid - base[name])))
    prof, sols = np.full(len(grid), np.inf), [None] * len(grid)
    for order in (range(i0, len(grid)), range(i0 - 1, -1, -1)):   # trace outward from the fit
        x = x0.copy()
        for i in order:
            for start in (x, x0):
                z, f = polish(lambda z: obj(z, grid[i]), start, rounds=2, maxiter=600,
                              fatol=1e-11, xatol=1e-9)
                if f < prof[i]:
                    prof[i], sols[i] = f, np.clip(z, lo, hi)
            x = sols[i]
    for i in range(len(grid)):                                      # one refinement sweep
        for j in (i - 1, i + 1):
            if 0 <= j < len(grid):
                z, f = polish(lambda z: obj(z, grid[i]), sols[j], rounds=1, maxiter=600,
                              fatol=1e-11, xatol=1e-9)
                if f < prof[i]:
                    prof[i], sols[i] = f, np.clip(z, lo, hi)
    n = fit["n"] - fit["n_censored"]          # quantified measurements only
    ref = min(float(prof.min()), fit["ssr"])
    thr = ref * np.exp(chi2.ppf(0.95, 1) / n)
    thr_F = ref * (1.0 + fdist.ppf(0.95, 1, n - 4) / (n - 4))
    verdict, lo_b, hi_b = _classify(grid, prof, thr, base[name])
    return label, name, dict(grid=grid.tolist(), ssr=prof.tolist(), ref=ref, thr_chi2=float(thr),
                             thr_F=float(thr_F), verdict=verdict, best_log10=float(base[name]),
                             ci_log10=[float(lo_b), float(hi_b)], fixed_in_fit=name not in NAMES)


def _profile_symptoms(label):
    """Symptom parameters of one SARS-CoV-2 participant: gamma of the I form,
    the eclipse share of the EI form, and q and gamma of the power-law form."""
    d, fit = FK.covid_people()[int(label)], KIN[COVID][label]
    traj = FK.trajectories(fit["log10_theta"])
    t, s, n = d["ts"], d["s"], len(d["s"])
    lim = lambda ssr_min: float(ssr_min * np.exp(chi2.ppf(0.95, 1) / n))
    out = {}

    def pack(grid, prof, best):
        prof = np.asarray(prof, float)
        ref = float(prof.min())
        verdict, lo, hi = _classify(np.asarray(grid), prof, lim(ref), best)
        return dict(grid=np.asarray(grid).tolist(), ssr=prof.tolist(), ref=ref, thr_chi2=lim(ref),
                    verdict=verdict, ci=[float(lo), float(hi)], best=float(best))

    gam = np.logspace(-2, 2, 81)
    D = FK.drives(traj, "I")
    out["gamma_I"] = pack(np.log10(gam), [FK._nnls(D, g, t, s)[0] for g in gam],
                          np.log10(fit["symptoms"]["I"]["gamma"]))
    # eclipse share f: drive f*E/<E> + (1-f)*I/<I>, gamma and the scale re-optimised
    shares = np.linspace(0.0, 1.0, 21)
    E, I = traj["E"] / traj["E"].mean(), traj["I"] / traj["I"].mean()
    prof = [FK.fit_gamma(np.array([f * E + (1 - f) * I]), t, s)["ssr"] for f in shares]
    aE, aI = fit["symptoms"]["EI"]["a"]
    wE, wI = aE * traj["E"].mean(), aI * traj["I"].mean()
    out["eclipse_share"] = pack(shares, prof, wE / (wE + wI) if wE + wI > 0 else 0.0)
    tab = np.array([[FK._nnls(FK.drives(traj, "Vq", q), g, t, s)[0] for g in gam] for q in QS])
    out["q_Vq"] = pack(np.log10(QS), tab.min(1), np.log10(fit["symptoms"]["Vq"]["q"]))
    out["gamma_Vq"] = pack(np.log10(gam), tab.min(0), np.log10(fit["symptoms"]["Vq"]["gamma"]))
    return label, out


def do_profile(npts=21, workers=9):
    print("\nLIKELIHOOD PROFILES")
    labels = list(KIN[COVID]) + list(GROUPS)
    tasks = [(lab, nm, npts) for lab in labels for nm in NAMES + ["c", "k"]]
    out = {lab: {} for lab in labels}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for lab, nm, r in ex.map(_profile_viral, tasks):
            out[lab][nm] = r
    for lab in labels:
        print(f"  {('P' + lab) if lab in KIN[COVID] else lab:16s} " +
              "  ".join(f"{nm}: {out[lab][nm]['verdict']}" for nm in NAMES + ["c", "k"]))
    sym = [k for k, v in KIN[COVID].items() if v["symptomatic"]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = dict(ex.map(_profile_symptoms, sym))
    for lab in sym:
        out[lab]["symptoms"] = res[lab]
        r = res[lab]
        es = r["eclipse_share"]
        d0 = es["ssr"][0] > es["thr_chi2"]
        d1 = es["ssr"][-1] > es["thr_chi2"]
        es["excludes_I_only"], es["excludes_E_only"] = bool(d0), bool(d1)
        print(f"  P{lab:3s} gamma_I: {r['gamma_I']['verdict']:12s} eclipse share: "
              f"{'excludes both' if d0 and d1 else 'excludes I only' if d0 else 'excludes E only' if d1 else 'neither excluded':16s}"
              f"   q: {r['q_Vq']['verdict']:12s} "
              f"gamma_Vq: {r['gamma_Vq']['verdict']}")
    counts = {nm: {v: sum(out[l][nm]["verdict"] == v for l in KIN[COVID])
                   for v in ("identifiable", "one-sided", "unbounded")} for nm in NAMES + ["c", "k"]}
    print("  SARS-CoV-2 verdict counts:", counts)
    out["counts"] = counts
    return out


# ----------------------------------------------------------------------------
# SENSITIVITY to the fixed rates
# ----------------------------------------------------------------------------
def _sens(a):
    label, c, k = a
    d, fit = FK.covid_people()[int(label)], KIN[COVID][label]
    obj = lambda th: FK.ssr_v(th, d["t"], d["logv"], d["cens"], QPCR_LLOQ, k=k, c=c)
    x, f = polish(obj, np.array(fit["log10_theta"]), rounds=4, maxiter=3000)
    x = np.clip(x, LO, HI)
    traj = FK.trajectories(x, k=k, c=c)
    beta, delta, p, V0 = 10 ** x
    sym = {form: FK.fit_form(traj, d["ts"], d["s"], form) for form in FORMS}
    for form in FORMS:
        K = len(sym[form]["a"]) + 1 + (form == "Vq")
        sym[form]["aicc"] = aicc(max(sym[form]["ssr"], 1e-9), len(d["s"]), K)
    return label, c, k, dict(ssr=f, delta=delta, R0=beta * p / (c * delta), gamma_I=sym["I"]["gamma"],
                             q=sym["Vq"]["q"], aicc={v: sym[v]["aicc"] for v in FORMS})


def do_sens(workers=9):
    print("\nSENSITIVITY TO THE FIXED RATES")
    cases = [(C_VIR / 2, K_ECL), (C_VIR * 2, K_ECL), (C_VIR, K_ECL / 2), (C_VIR, K_ECL * 2)]
    labels = list(KIN[COVID])
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_sens, [(l, c, k) for c, k in cases for l in labels]))
    out = {}
    sym = [l for l in labels if KIN[COVID][l]["symptomatic"]]
    base = {v: sum(KIN[COVID][l]["symptoms"][v]["aicc"] for l in sym) for v in FORMS}
    print(f"  baseline c = {C_VIR}, k = {K_ECL}: summed AICc minus best  " +
          " ".join(f"{v} {base[v] - min(base.values()):.1f}" for v in FORMS))
    for c, k in cases:
        rows = {l: r for l, cc, kk, r in res if cc == c and kk == k}
        tot = {v: sum(rows[l]["aicc"][v] for l in sym) for v in FORMS}
        ratio = lambda key: np.median([rows[l][key] / KIN[COVID][l][key] for l in labels])
        dssr = sum(rows[l]["ssr"] for l in labels) - sum(KIN[COVID][l]["ssr"] for l in labels)
        gI = np.median([rows[l]["gamma_I"] / KIN[COVID][l]["symptoms"]["I"]["gamma"] for l in sym])
        out[f"c={c:g}, k={k:g}"] = dict(c=c, k=k, rows=rows, summed_aicc=tot, d_ssr=float(dssr),
                                        delta_ratio=float(ratio("delta")), R0_ratio=float(ratio("R0")),
                                        gamma_I_ratio=float(gI),
                                        q_median=float(np.median([rows[l]["q"] for l in sym])))
        print(f"  c = {c:4g}, k = {k:3g}: viral SSR {dssr:+6.2f}, median fold change delta "
              f"{ratio('delta'):.2f}, R0 {ratio('R0'):.2f}, gamma_I {gI:.2f}; summed AICc minus best  "
              + " ".join(f"{v} {tot[v] - min(tot.values()):.1f}" for v in FORMS))
    return out


if __name__ == "__main__":
    todo = sys.argv[1:] or ["struct", "profile", "sens"]
    W = int(os.environ.get("WORKERS", "9"))
    out = J("identifiability.json") or {}
    if "struct" in todo:
        out["struct"] = do_struct()
    if "profile" in todo:
        out["profile"] = do_profile(workers=W)
    if "sens" in todo:
        out["sens"] = do_sens(workers=W)
    save(out, "identifiability.json")
