# dumps all the fitted numbers into results/fitted_parameters.txt
import os
import numpy as np
from fit_kinetic import FORMS, NAMES
from fit_drive import CYTO
from common import COVID, ALL_GROUPS, RESULTS, J, paired

E, D, K, ID = (J("fit_empirical.json"), J("fit_drive.json"), J("fit_kinetic.json"),
               J("identifiability.json"))
B, MX, RB, FS, CX = (J("benchmarks.json"), J("fit_mixed.json"), J("robustness.json"),
                     J("forms_summary.json"), J("check_extraction.json"))
lines = []


def out(s=""):
    lines.append(s)
    print(s)


def q3(x):
    return np.percentile(np.asarray(x, float), [25, 50, 75])


def ci(v, fmt="{:.3g}"):
    return f"({fmt.format(v[0])}, {fmt.format(v[1])})"


out("DATA")
for g in ALL_GROUPS:
    subj, _, logv, s = paired(g)
    z = logv <= 0
    out(f"{g}: N = {len(np.unique(subj))}, n = {len(s)}; no virus detected on {100 * z.mean():.0f}% of "
        f"days; symptoms reported on {100 * np.mean(s[z] > 0):.0f}% of those days; mean score "
        f"{s[z].mean():.2f} without and {s[~z].mean():.2f} with detectable virus")

out("\n\nEMPIRICAL RELATION")
order = ["constant", "personal constant", "shared", "a_i", "a_i, b_i", "all", "power, shared", "power, a_i"]
for g in ALL_GROUPS:
    r = E[g]
    f = r["fits"]
    best = min(f, key=lambda k: f[k]["aicc"])
    out(f"\n{g}: N = {r['N']}, n = {r['n']}, best = {best}")
    for k in order:
        out(f"  {k:17s} K = {f[k]['K']:4d}  SSR = {f[k]['ssr']:9.1f}  R2 = {f[k]['r2']:6.3f}  "
            f"dAICc = {f[k]['aicc'] - f[best]['aicc']:8.1f}")
    sh = f["shared"]
    out(f"  shared: a = {sh['a']:.3g} {ci(r['ci']['a'])}, log10 b = {sh['logb']:.3g} "
        f"{ci(r['ci']['logb'])}, q = {sh['q']:.3g} {ci(r['ci']['q'])}")
    a = np.array(f["a_i"]["a"])
    out(f"  a_i model: log10 b = {f['a_i']['logb']:.3g}, q = {f['a_i']['q']:.3g}; a_i quartiles "
        f"{q3(a)[0]:.2f}, {q3(a)[1]:.2f}, {q3(a)[2]:.2f}; zero for {int(np.sum(a < 1e-9))} of {len(a)}")
    out(f"  power law with a_i: q = {f['power, a_i']['q']:.3g}")
    lag = r["lags"]
    out("  lag: " + ", ".join(f"{L} d dAICc = {v['aicc'] - lag['0']['aicc']:+.1f}" for L, v in lag.items())
        + f" (n = {lag['0']['n']})")
    off = np.array(r["peak_offset"])
    out(f"  symptom peak minus viral peak: median {np.median(off):+.1f} d; later {np.mean(off > 0):.2f}, "
        f"same day {np.mean(off == 0):.2f}, earlier {np.mean(off < 0):.2f} (n = {len(off)})")
    if g == COVID:
        d = np.array([p["daicc"] for p in r["persons"]], float)
        r2 = np.array([p["r2"] for p in r["persons"]], float)
        out(f"  one participant at a time: sigmoid better than a constant by more than 2 AICc in "
            f"{int(np.nansum(d < -2))} of {len(d)}; median R2 {np.nanmedian(r2):.2f}")

out("\n\nSYMPTOMS WITH MEMORY, INPUT FROM V^q (r * limit^q BELOW THE LIMIT)")
names = [("static_r0", "no memory, r = 0"), ("static", "no memory"), ("memory_r0", "memory, r = 0"),
         ("memory", "memory"), ("mean_drive", "group-mean input"), ("shrunk", "shrunken input"),
         ("template", "time course")]
for g in ALL_GROUPS:
    r = D["power"][g]
    m, c = r["memory"], r["ci"]
    out(f"\n{g}: N = {r['N']}, n = {r['n']}")
    for k, lab in names:
        f = r[k]
        out(f"  {lab:18s} K = {f['K']:4d}  SSR = {f['ssr']:8.1f}  R2 = {f['r2']:.3f}  dAICc = "
            f"{f['aicc'] - m['aicc']:+7.1f}" + (f"  q = {f['q']:.3g}" if "q" in f else "")
            + (f"  gamma = {f['gamma']:.3g}" if "gamma" in f else "") + (f"  r = {f['r']:.2f}" if "r" in f else "")
            + (f"  lam = {f['lam']:.2f}" if k == "shrunk" else ""))
    out(f"  memory: q {ci(c['q'])}, gamma {ci(c['gamma'])} /day, r {ci(c['r'], '{:.2f}')}, delay 1/gamma = "
        f"{24 * m['delay']:.1f} h ({24 / c['gamma'][1]:.1f}, {24 / c['gamma'][0]:.1f})")
    sh = r["shrunk"]
    out(f"  shrunken input: q {ci(c['q_shrunk'])}, gamma {ci(c['gamma_shrunk'])} /day, lam "
        f"{ci(c['lam'], '{:.2f}')}, delay {24 * sh['delay']:.1f} h")
    out("  bootstrap replicates at a limit of the search: " +
        ", ".join(f"{k} {v:.3f}" for k, v in r["at_edge"].items()))
    out("  AICc differences over bootstrap samples: " +
        "; ".join(f"{k} {ci(v['ci'], '{:.1f}')}, positive in {100 * v['frac_positive']:.1f}%"
                  for k, v in r["daicc_boot"].items()))
out("\ngamma compared between groups (ratio second / first, random pairs)")
for k, dd in D["gamma_comparisons"].items():
    out(f"  {k}: ratio {dd['ratio']['median']:.2f} {ci(dd['ratio']['ci'], '{:.2f}')}, "
        f"p {'<' if dd['p_bounded'] else '='} {dd['p']:.3g}")

out("\n\nKINETIC MODEL, SARS-CoV-2")
C = K[COVID]
pids = sorted(C, key=int)
sym = [p for p in pids if C[p]["symptomatic"]]
for key in ("beta", "delta", "p", "V0", "R0", "tinf_h", "t_peak", "log10_peak"):
    v = np.array([C[p][key] for p in pids])
    out(f"  {key:10s} median {np.median(v):.3g}, quartiles {q3(v)[0]:.3g} to {q3(v)[2]:.3g}, "
        f"range {v.min():.3g} to {v.max():.3g}")
out(f"  largest relative difference in SSR between two multistart searches: "
    f"{max(C[p]['ssr_other_seed'] / C[p]['ssr'] - 1 for p in pids):.1e}")
for nm in NAMES:
    out(f"  {nm}: best fit at a bound for {sum(abs(C[p]['log10_theta'][NAMES.index(nm)] - b) < 1e-4 for p in pids for b in (K['bounds_log10'][0][NAMES.index(nm)], K['bounds_log10'][1][NAMES.index(nm)]))} of {len(pids)}")
out("\n  P   beta       delta              p          V0         R0                 tinf_h            RMSE (quantified points)   n  cens")
for p in pids:
    f = C[p]
    out(f"  {p:>2s}  {f['beta']:.3g}  {f['delta']:.3g} {ci(f['ci']['delta'])}  {f['p']:.3g}  {f['V0']:.3g}  "
        f"{f['R0']:.3g} {ci(f['ci']['R0'])}  {f['tinf_h']:.3g} {ci(f['ci']['tinf_h'])}  "
        f"{np.sqrt(f['ssr'] / (f['n'] - f['n_censored'])):.2f}  {f['n']}  {f['n_censored']}")
out("\n  symptom drive, dAICc within participant (and q, gamma of the power-law form)")
wins, within = {v: 0 for v in FORMS}, {v: 0 for v in FORMS}
for p in sym:
    s = C[p]["symptoms"]
    b = min(s[v]["aicc"] for v in FORMS)
    wins[min(FORMS, key=lambda v: s[v]["aicc"])] += 1
    for v in FORMS:
        within[v] += s[v]["aicc"] - b <= 2
    out(f"  {p:>2s}  " + "  ".join(f"{v} {s[v]['aicc'] - b:5.1f}" for v in FORMS)
        + f"   q {s['Vq']['q']:.3g} {ci(C[p]['ci']['q_Vq'])}  gamma_Vq {s['Vq']['gamma']:.3g} "
          f"{ci(C[p]['ci']['gamma_Vq'])}  gamma_I {s['I']['gamma']:.3g} {ci(C[p]['ci']['gamma_I'])}")
tot = {v: sum(C[p]["symptoms"][v]["aicc"] for p in sym) for v in FORMS}
out(f"  best form for: {wins}; within 2 of the best for: {within}")
out("  summed over participants, minus the best: " +
    ", ".join(f"{v} {tot[v] - min(tot.values()):.1f}" for v in FORMS))
qv = np.array([C[p]["symptoms"]["Vq"]["q"] for p in sym])
gv = np.array([C[p]["symptoms"]["Vq"]["gamma"] for p in sym])
gi = np.array([C[p]["symptoms"]["I"]["gamma"] for p in sym])
out(f"  q: median {np.median(qv):.3g}, quartiles {q3(qv)[0]:.3g} to {q3(qv)[2]:.3g}, below 1 for "
    f"{int(np.sum(qv < 1))} of {len(qv)}")
out(f"  gamma, power-law form: at the upper limit (no memory) for {int(np.sum(gv >= 50))} of {len(gv)}; "
    f"median of the rest {np.median(gv[gv < 50]):.3g}")
out(f"  gamma, a_I*I form: at the upper limit for {int(np.sum(gi >= 50))}; median of the rest "
    f"{np.median(gi[gi < 50]):.3g}, quartiles {q3(gi[gi < 50])[0]:.3g} to {q3(gi[gi < 50])[2]:.3g}")
sh = K["shared"]
best = min(m["aicc"] for m in sh["models"].values())
out(f"\n  symptom parameters personal or shared: N = {sh['N']}, n = {sh['n']}")
for k, m in sh["models"].items():
    out(f"    {k:14s} K = {m['K']:3d}  SSR = {m['ssr']:8.1f}  dAICc = {m['aicc'] - best:7.1f}"
        + (f"  gamma = {m['gamma']:.3g}" if "gamma" in m else "") + (f"  q = {m['q']:.3g}" if "q" in m else ""))
out(f"    shared power law: q {ci(sh['ci']['q'])}, gamma {ci(sh['ci']['gamma'])}")

out("\n\nVIRUS AND CYTOKINES AS THE INPUT")
for g in CYTO:
    r = D["signals"][g]
    f = r["fits"]
    best = min(f[k][kind]["own"]["aicc"] for k in f for kind in f[k])
    out(f"{g}: N = {r['N']}, n = {r['n']}; AICc minus the best model w/ the person's own signal")
    for k in sorted(f, key=lambda k: f[k]["memory"]["own"]["aicc"]):
        m, sh = f[k]["memory"]["own"], f[k]["memory"]["shrunk"]
        out(f"  {k:13s} no memory {f[k]['static']['own']['aicc'] - best:7.1f}  memory "
            f"{m['aicc'] - best:7.1f} (gamma = {m['gamma']:.3g}" + (f", q = {m['q']:.3g}" if "q" in m else "")
            + f")  shrunken input {sh['aicc'] - best:7.1f} (lam = {sh['lam']:.2f} {ci(sh['lam_ci'], '{:.2f}')})")
    for var in ("own", "shrunk"):
        w = r["wins"][var]
        out(f"  best model in {r['nboot']} bootstrap samples, {var}: " +
            ", ".join(f"{k} {v}" for k, v in sorted(w.items(), key=lambda kv: -kv[1])))

if B:
    out("\n\nREFERENCE MODELS (AICc minus the model with memory)")
    for g in ALL_GROUPS:
        r = B["groups"][g]
        m = D["power"][g]["memory"]["aicc"]
        p, sm = r["permutation"], r["simulations"]
        out(f"{g}: " + ", ".join(f"{k} {v['aicc'] - m:+.1f} (K = {v['K']}, R2 = {v['r2']:.3f})"
                                 for k, v in r["models"].items()))
        out(f"  one-day lag: q = {r['models']['one-day lag']['q']:.3g}, r = {r['models']['one-day lag']['r']:.2f}"
            f"; constant input: gamma = {r['models']['constant input']['gamma']:.3g}")
        out(f"  viral loads permuted between people ({p['nperm']}): R2 {p['r2_own']:.3f} with the person's "
            f"own, median {p['r2_permuted']:.3f} permuted, p = {p['p']:.4f}")
        t = sm["truth"]
        out(f"  simulated from the model with memory ({sm['memory']['nsim']}): q {sm['memory']['q'][1]:.3g} "
            f"{ci(sm['memory']['q'][::2])} (true {t['q']:.3g}), gamma {sm['memory']['gamma'][1]:.3g} "
            f"{ci(sm['memory']['gamma'][::2])} (true {t['gamma']:.3g}), r {sm['memory']['r'][1]:.2f} "
            f"{ci(sm['memory']['r'][::2], '{:.2f}')} (true {t['r']:.2f})")
        out(f"  simulated without memory: dAICc median {sm['static']['daicc'][1]:.1f}, 97.5th percentile "
            f"{sm['static']['daicc'][2]:.1f}, largest {sm['static']['daicc_max']:.1f}; observed "
            f"{D['power'][g]['daicc']:.1f}")
    out("\nparameters of one rhinovirus 39 study applied to the other")
    for k, r in B["transfer"].items():
        out(f"  {k}: R2 = {r['memory']['r2']:.3f} (own parameters {r['r2_own']:.3f}); shrunken input "
            f"{r['shrunk']['r2']:.3f} ({r['shrunk']['r2_own']:.3f}); common time course "
            f"{r['time course']['r2']:.3f} ({r['time course']['r2_own']:.3f})")
    out("\nweight of the person's own viral load when it is the true input and part of the titer variation is error")
    for g, r in B["noise"].items():
        out(f"  {g}: sd about day and person means {r['sd']:.2f} log10 ({r['cells']} loads); "
            f"weight on the grid {r['observed_grid']:.1f}")
        for k, v in r["rho"].items():
            out(f"    real fraction {k:>4s}: lam {v['lam'][1]:.2f} ({v['lam'][0]:.2f}, {v['lam'][2]:.2f}), at or below the "
                f"observed weight in {100 * v['at_or_below']:.1f}% of {v['nsim']}")
    out("\nwashes without a titer split by the culture record (PCS1)")
    for g, r in B["culture"].items():
        out(f"  {g}: culture positive ({r['n_positive']}) r = {r['r_positive']:.2f} "
            f"{ci(r['ci_positive'], '{:.2f}')}, negative ({r['n_negative']}) r = {r['r_negative']:.2f} "
            f"{ci(r['ci_negative'], '{:.2f}')}, dAICc vs one level {r['daicc']:+.1f}")

if MX:
    out("\n\nRANDOM-EFFECTS CHECK (log-normal person scale, marginal likelihood)")
    op = lambda c, fmt="{:.3g}": "(" + ", ".join("open" if v is None else fmt.format(v) for v in c) + ")"
    for g in ALL_GROUPS:
        for kind, r in MX[g].items():
            m, sh = r["memory"], r["shrunk"]
            out(f"{g}, {kind}: q = {m['q']:.3g} {op(m['q_ci'])}, gamma = {m['gamma']:.3g} "
                f"{op(m['gamma_ci'])} /day, r = {m['r']:.2f}, omega = {m['omega']:.2f}, dispersion = "
                f"{m['dispersion']:.3g}; lam = {sh['lam']:.2f} {op(sh['lam_ci'], '{:.2f}')}")
            out(f"  2 dlogL: memory {r['lr_memory']:.1f}, below-limit level {r['lr_below']:.1f}, own vs "
                f"group-mean input {r['lr_own']:.1f}, shrinking {r['lr_shrink']:.1f}; AIC minus memory: "
                f"no memory {r['static']['aic'] - m['aic']:+.1f}, group-mean input "
                f"{r['mean_drive']['aic'] - m['aic']:+.1f}, shrunken {sh['aic'] - m['aic']:+.1f}, time course "
                f"{r['template']['aic'] - m['aic']:+.1f}; quadrature error {r['logl_check'] - m['logl']:+.4f}")
            v = r["gamma_varies"]
            out(f"  gamma different between people: sd of ln gamma = {v['omega_gamma']:.2f}, 2 dlogL = "
                f"{v['lr']:.1f} (p = {v['p']:.3g}), median gamma = {v['gamma']:.3g} /day, q = {v['q']:.3g}")

if RB:
    out("\n\nMODEL WITH MEMORY UNDER OTHER CHOICES")
    row = lambda lab, r: out(
        f"  {lab:34s} N = {r['N']:3d}  n = {r['n']:3d}  q = {r['q']:.3g} {ci(r['ci']['q'])}  gamma = "
        f"{r['gamma']:.3g} {ci(r['ci']['gamma'])}  r = {r['r']:.2f}  delay {24 * r['delay']:.1f} h  SSR = "
        f"{r['ssr']:.1f}  dAICc no memory {r['daicc']:.1f}  lam = {r['lam']:.2f}")
    for g, v in RB["inclusion"].items():
        for lab, r in v.items():
            row(f"{g}, {lab}", r)
    for key, lab in (("unadjusted", "unadjusted score"), ("step", "first sample from t = 0"),
                     ("previous", "hold previous sample"), ("next", "hold next sample")):
        for g, r in RB[key].items():
            row(f"{g}, {lab}", r)
    for key, lab in (("offset", "score at the rating, wash {} h before"),
                     ("recall", "mean of 24 h, wash {} h before")):
        for g, v in RB[key].items():
            for h, r in v.items():
                row(f"{g}, {lab.format(h)}", r)

if ID:
    out("\n\nIDENTIFIABILITY")
    for form, rows in ID["struct"].items():
        out(f"  structural, form {form}")
        for lab, r in rows.items():
            c = r["control"]
            out(f"    {lab:8s} rank {r['rank']}/{r['ncol']}  smin/smax {r['smin_over_smax']:.2e}"
                + (f"  cos(aE,aI) {r['cos_aE_aI']:.4f}" if "cos_aE_aI" in r else "")
                + f"   control {c['rank']}/{c['ncol']}  {c['smin_over_smax']:.1e}")
    P = ID["profile"]
    out("  profile verdicts, SARS-CoV-2: " + str(P["counts"]))
    for p in pids:
        out(f"    P{p:>2s} " + "  ".join(f"{nm}: {P[p][nm]['verdict']}" for nm in NAMES + ["c", "k"]))
    es = [P[p]["symptoms"]["eclipse_share"] for p in sym]
    out(f"  eclipse share: excludes I only in {sum(e['excludes_I_only'] for e in es)}, excludes E only in "
        f"{sum(e['excludes_E_only'] for e in es)}, excludes both in "
        f"{sum(e['excludes_I_only'] and e['excludes_E_only'] for e in es)}, neither in "
        f"{sum(not (e['excludes_I_only'] or e['excludes_E_only']) for e in es)} of {len(es)}")
    for key in ("gamma_I", "q_Vq", "gamma_Vq"):
        v = [P[p]["symptoms"][key]["verdict"] for p in sym]
        out(f"  {key}: " + ", ".join(f"{x} {v.count(x)}" for x in ("identifiable", "one-sided", "unbounded")))
    out("  sensitivity to the fixed rates")
    for k, r in ID["sens"].items():
        t = r["summed_aicc"]
        out(f"    {k}: viral SSR {r['d_ssr']:+.2f}; median fold change delta {r['delta_ratio']:.2f}, "
            f"R0 {r['R0_ratio']:.2f}, gamma_I {r['gamma_I_ratio']:.2f}; median q {r['q_median']:.3g}; "
            "summed AICc minus best " + ", ".join(f"{v} {t[v] - min(t.values()):.1f}" for v in FORMS))

if FS:
    out("\n\nSYMPTOM TERMS OF THE KINETIC MODEL, PARTICIPANT BY PARTICIPANT")
    out(f"  best form for {FS['best_counts']}; within 2 of the best for {FS['within_2']}")
    out(f"  a constant score has a lower AICc than every form for participants {FS['constant_wins']}")
    out("  leaving one participant out: " + ", ".join(f"{p} {v['best']} ({v['margin']:.1f})"
                                                       for p, v in FS["leave_one_out"].items()))
    out(f"  leaving two out: {FS['leave_two_out']['counts']}")
    out("  sum of the participants' own AICc minus the best: " +
        ", ".join(f"{k} {v:.1f}" for k, v in FS["sum_daicc"].items()) + "; without 9 and 17: " +
        ", ".join(f"{k} {v:.1f}" for k, v in FS["sum_daicc_without_9_17"].items()))

if CX:
    out("\n\nEXTRACTED SARS-CoV-2 DATA AGAINST THE STATISTICS OF THE STUDY (median, 95% limits)")
    for k, v in CX["stats"].items():
        out(f"  {k:32s} n = {v['n']}  extracted {v['extracted'][0]:.3f} ({v['extracted'][1]:.3f}, "
            f"{v['extracted'][2]:.3f})  reported {v['reported']}")

with open(os.path.join(RESULTS, "fitted_parameters.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\nwrote results/fitted_parameters.txt")
