"""
Write every fitted value quoted in the manuscript to results/fitted_parameters.txt.

Reads the four results files and prints them as plain tables, in the order of
the Results section. Run after the fits and identifiability.py.
"""
import os
import numpy as np
from fit_kinetic import FORMS, NAMES
from fit_drive import CYTO
from common import GROUPS, COVID, ALL_GROUPS, RESULTS, J, paired

E, D, K, ID = (J("fit_empirical.json"), J("fit_drive.json"), J("fit_kinetic.json"),
               J("identifiability.json"))
lines = []


def out(s=""):
    lines.append(s)
    print(s)


def q3(x):
    return np.percentile(np.asarray(x, float), [25, 50, 75])


def ci(v, fmt="{:.3g}"):
    return f"({fmt.format(v[0])}, {fmt.format(v[1])})"


# ---------------------------------------------------------------- data
out("DATA")
for g in ALL_GROUPS:
    subj, _, logv, s = paired(g)
    z = logv <= 0
    out(f"{g}: N = {len(np.unique(subj))}, n = {len(s)}; no virus detected on {100 * z.mean():.0f}% of "
        f"days; symptoms reported on {100 * np.mean(s[z] > 0):.0f}% of those days; mean score "
        f"{s[z].mean():.2f} without and {s[~z].mean():.2f} with detectable virus")

# ---------------------------------------------------------------- empirical relation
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

# ---------------------------------------------------------------- memory
out("\n\nSYMPTOMS WITH MEMORY, POWER-LAW DRIVE")
for g in ALL_GROUPS:
    r = D["power"][g]
    m = r["memory"]
    s = np.array(m["a"]) / m["gamma"]
    out(f"{g}: N = {r['N']}, n = {r['n']}; static q = {r['static']['q']:.3g}; memory q = {m['q']:.3g} "
        f"{ci(r['ci']['q'])}, gamma = {m['gamma']:.3g} {ci(r['ci']['gamma'])} /day, half-life "
        f"{m['half_life']:.2f} d ({np.log(2) / r['ci']['gamma'][1]:.2f}, {np.log(2) / r['ci']['gamma'][0]:.2f}); "
        f"dAICc = {r['daicc']:.1f}; R2 static {1 - r['static']['ssr'] / E[g]['fits']['constant']['ssr']:.3f}, "
        f"memory {1 - m['ssr'] / E[g]['fits']['constant']['ssr']:.3f}; a_i/gamma quartiles "
        f"{q3(s)[0]:.2f}, {q3(s)[1]:.2f}, {q3(s)[2]:.2f}, zero for {int(np.sum(s < 1e-9))}; "
        f"gamma replicates at the grid edge {r['gamma_at_grid_edge']:.3f}")
out("\ngamma compared between groups (ratio second / first, random pairs)")
for k, dd in D["gamma_comparisons"].items():
    out(f"  {k}: ratio {dd['ratio']['median']:.2f} {ci(dd['ratio']['ci'], '{:.2f}')}, "
        f"p {'<' if dd['p_bounded'] else '='} {dd['p']:.3g}")

# ---------------------------------------------------------------- kinetic model
out("\n\nKINETIC MODEL, SARS-CoV-2")
C = K[COVID]
pids = sorted(C, key=int)
sym = [p for p in pids if C[p]["symptomatic"]]
for key in ("beta", "delta", "p", "V0", "R0", "tinf_h", "rmse", "t_peak", "log10_peak"):
    v = np.array([C[p][key] for p in pids])
    out(f"  {key:10s} median {np.median(v):.3g}, quartiles {q3(v)[0]:.3g} to {q3(v)[2]:.3g}, "
        f"range {v.min():.3g} to {v.max():.3g}")
out(f"  largest relative difference in SSR between two multistart searches: "
    f"{max(C[p]['ssr_other_seed'] / C[p]['ssr'] - 1 for p in pids):.1e}")
for nm in NAMES:
    out(f"  {nm}: best fit at a bound for {sum(abs(C[p]['log10_theta'][NAMES.index(nm)] - b) < 1e-4 for p in pids for b in (K['bounds_log10'][0][NAMES.index(nm)], K['bounds_log10'][1][NAMES.index(nm)]))} of {len(pids)}")
out("\n  P   beta       delta              p          V0         R0                 tinf_h            RMSE   n  cens")
for p in pids:
    f = C[p]
    out(f"  {p:>2s}  {f['beta']:.3g}  {f['delta']:.3g} {ci(f['ci']['delta'])}  {f['p']:.3g}  {f['V0']:.3g}  "
        f"{f['R0']:.3g} {ci(f['ci']['R0'])}  {f['tinf_h']:.3g} {ci(f['ci']['tinf_h'])}  {f['rmse']:.2f}  "
        f"{f['n']}  {f['n_censored']}")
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

out("\n\nKINETIC MODEL, COLD STUDIES (POOLED)")
for g in GROUPS:
    f = K[g]
    s = f["symptoms"]
    b = min(s[v]["aicc"] for v in FORMS)
    out(f"{g}: N = {f['N']}, n = {f['n']} ({f['n_censored']} undetected); beta {f['beta']:.3g}, delta "
        f"{f['delta']:.3g} {ci(f['ci']['delta'])}, p {f['p']:.3g}, V0 {f['V0']:.3g}, R0 {f['R0']:.3g} "
        f"{ci(f['ci']['R0'])}, RMSE {f['rmse']:.2f}; replicates at a bound: "
        + ", ".join(f"{n} {f['at_bound'][n]:.2f}" for n in NAMES)
        + "; dAICc " + ", ".join(f"{v} {s[v]['aicc'] - b:.1f}" for v in FORMS))

# ---------------------------------------------------------------- signals
out("\n\nVIRUS AND CYTOKINES AS THE DRIVE")
for g in CYTO:
    r = D["signals"][g]
    f = r["fits"]
    best = min(min(v["static"]["aicc"], v["memory"]["aicc"]) for v in f.values())
    out(f"{g}: N = {r['N']}, n = {r['n']}")
    for s in sorted(r["signals"], key=lambda s: f[s]["memory"]["aicc"]):
        out(f"  {s:6s} static dAICc = {f[s]['static']['aicc'] - best:7.1f}  memory dAICc = "
            f"{f[s]['memory']['aicc'] - best:7.1f}  gamma = {f[s]['memory']['gamma']:.3g} "
            f"{ci(f[s]['memory']['ci'])}")
    out(f"  best model in {r['nboot']} bootstrap samples: {r['wins']}")
    st = min(r["signals"], key=lambda s: f[s]["static"]["aicc"])
    out(f"  best static signal: {st}, ahead of the virus by "
        f"{f['titer']['static']['aicc'] - f[st]['static']['aicc']:.1f}")

# ---------------------------------------------------------------- identifiability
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
    for g in GROUPS:
        out(f"    {g} " + "  ".join(f"{nm}: {P[g][nm]['verdict']}" for nm in NAMES + ["c", "k"]))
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

with open(os.path.join(RESULTS, "fitted_parameters.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\nwrote results/fitted_parameters.txt")
