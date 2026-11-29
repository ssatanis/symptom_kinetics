"""
Cross-check the numbers quoted in the manuscript against the results files.

Every check names a value computed from results/*.json (or from the data), the
string the manuscript should contain, and the formatting used to get from one
to the other. A check fails either when the computed value does not format to
the quoted string or when the quoted string is missing from the document, so
a number that is changed in one place and not the other is caught either way.

This is the companion to check_manuscript.py, which checks structure. Run both
after any edit that touches a fitted quantity.

    cd code && python3 check_numbers.py
"""
import os, sys
import numpy as np
from common import GROUPS, COVID, ALL_GROUPS, J, paired
from fit_kinetic import FORMS, NAMES
from fit_drive import CYTO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = list(GROUPS)[:3]


def g3(x):
    """Three significant figures in plain notation, as used in the tables."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x:.0f}" if e >= 2 else f"{x:.{2 - e}f}"


def ci(v, f=g3):
    return f"({f(v[0])}, {f(v[1])})"


def main():
    main_tex = open(os.path.join(ROOT, "main.tex")).read()
    sup_tex = open(os.path.join(ROOT, "supplement.tex")).read()
    E, D, K, ID, RB = (J("fit_empirical.json"), J("fit_drive.json"), J("fit_kinetic.json"),
                       J("identifiability.json"), J("robustness.json"))
    checks = []

    def c(label, value, fmt, text, doc=main_tex, docname="main"):
        """value formatted by fmt must equal text, and text must be in doc."""
        got = fmt.format(value) if fmt else str(value)
        checks.append((label, got, text, got == text, text in doc, docname))

    def has(label, text, doc=main_tex, docname="main"):
        """A string built from the results must appear in the document."""
        checks.append((label, text, text, True, text in doc, docname))

    # ---- data
    pct = []
    for g in ALL_GROUPS:
        _, _, logv, s = paired(g)
        pct.append(100 * np.mean(s[logv <= 0] > 0))
    c("symptoms without virus, min %", min(pct), "{:.0f}", "35")
    c("symptoms without virus, max %", max(pct), "{:.0f}", "71")
    has("symptoms without virus, range", r"between 35\% and 71\%")

    flat = " ".join(main_tex.split())
    for g in ALL_GROUPS:
        has(f"N and n, {g}", f"& {E[g]['N']} & {E[g]['n']} &", flat)

    # ---- empirical relationship
    F = {g: E[g]["fits"] for g in ALL_GROUPS}
    d = lambda g, k: F[g][k]["aicc"] - min(v["aicc"] for v in F[g].values())
    r2s = [F[g]["shared"]["r2"] for g in ALL_GROUPS]
    c("R2 shared min", min(r2s), "{:.2f}", "-0.07"); has("R2 shared range", "between $-0.07$ and 0.16")
    c("R2 shared max", max(r2s), "{:.2f}", "0.16")
    four = RV + [COVID]
    gain = [d(g, "shared") - d(g, "a_i") for g in four]
    c("gain from a_i, min", min(gain), "{:.0f}", "43"); c("gain from a_i, max", max(gain), "{:.0f}", "231")
    has("gain from a_i", "between 43\nand 231")
    r2a = [F[g]["a_i"]["r2"] for g in four]
    c("R2 a_i min", min(r2a), "{:.2f}", "0.47"); c("R2 a_i max", max(r2a), "{:.2f}", "0.67")
    pw = [d(g, "a_i") - d(g, "power, a_i") for g in RV]
    c("power law ahead, min", min(pw), "{:.1f}", "3.8"); c("power law ahead, max", max(pw), "{:.1f}", "6.1")
    has("power law ahead", "between 3.8 and 6.1")
    c("power law, SARS-CoV-2", d(COVID, "power, a_i"), "{:.1f}", "3.8")
    qp = [F[g]["power, a_i"]["q"] for g in RV]
    c("power q min", min(qp), "{:.2f}", "0.09"); c("power q max", max(qp), "{:.2f}", "0.18")
    c("power q SARS-CoV-2", F[COVID]["power, a_i"]["q"], "{:.2f}", "0.09")
    c("tenfold, low %", 100 * (10 ** min(qp + [F[COVID]["power, a_i"]["q"]]) - 1), "{:.0f}", "22")
    c("tenfold, high %", 100 * (10 ** max(qp) - 1), "{:.0f}", "52")
    has("tenfold range", r"22\% to 52\%")
    per = np.array([p["daicc"] for p in E[COVID]["persons"]], float)
    c("participants better than constant", int(np.nansum(per < -2)), "{:d}", "8")
    c("participants with symptoms", int(np.sum(~np.isnan(per))), "{:d}", "17")
    c("median R2 one at a time", float(np.nanmedian([p["r2"] for p in E[COVID]["persons"]])), "{:.2f}", "0.38")
    lag = {g: E[g]["lags"]["1"]["aicc"] - E[g]["lags"]["0"]["aicc"] for g in ALL_GROUPS}
    c("lag PCS3", -lag["RV39 (PCS3)"], "{:.1f}", "25.2"); c("lag H1N1", -lag["H1N1 (PMBC)"], "{:.1f}", "11.2")
    worse = [v for v in lag.values() if v > 0]
    c("lag worse min", min(worse), "{:.1f}", "13.9"); c("lag worse max", max(worse), "{:.1f}", "62.0")
    off = {g: np.array(E[g]["peak_offset"]) for g in ALL_GROUPS}
    later, earlier = [100 * np.mean(o > 0) for o in off.values()], [100 * np.mean(o < 0) for o in off.values()]
    c("peak later min", min(later), "{:.0f}", "25"); c("peak later max", max(later), "{:.0f}", "57")
    c("peak earlier min", min(earlier), "{:.0f}", "23"); c("peak earlier max", max(earlier), "{:.0f}", "36")
    for g in ALL_GROUPS:
        sh, cc = F[g]["shared"], E[g]["ci"]
        for k in ("a", "logb", "q"):
            has(f"shared {k}, {g}", f"{g3(sh[k])} {ci(cc[k])}")
        for k in F[g]:
            v = d(g, k)
            has(f"dAICc {k}, {g}", r"\textbf{0.0}" if v < 0.05 else f"{v:.1f}")

    # ---- model with memory
    P = D["power"]
    da = [P[g]["daicc"] for g in GROUPS]
    c("memory dAICc min", min(da), "{:.0f}", "86"); c("memory dAICc max", max(da), "{:.0f}", "316")
    c("memory dAICc SARS-CoV-2", P[COVID]["daicc"], "{:.1f}", "5.6")
    for g in ALL_GROUPS:
        m, cc = P[g]["memory"], P[g]["ci"]
        has(f"memory q, {g}", f"{g3(m['q'])} {ci(cc['q'])}")
        has(f"memory gamma, {g}", f"{g3(m['gamma'])} {ci(cc['gamma'])}")
        has(f"memory half-life, {g}", g3(m["half_life"]))
        has(f"memory dAICc, {g}", f"{P[g]['daicc']:.1f}")
    g1, g2, g3_, g4 = list(GROUPS)
    c("gamma RV39 PCS1", P[g1]["memory"]["gamma"], "{:.2f}", "2.27")
    c("gamma RV-Hanks", P[g2]["memory"]["gamma"], "{:.2f}", "2.01")
    c("gamma RV39 PCS3", P[g3_]["memory"]["gamma"], "{:.2f}", "1.13")
    c("gamma H1N1", P[g4]["memory"]["gamma"], "{:.2f}", "0.35")
    has("gamma H1N1 interval", "(0.01, 2.70)")
    c("half-life RV39 PCS1 (d)", P[g1]["memory"]["half_life"], "{:.2f}", "0.31")
    c("half-life RV-Hanks (d)", P[g2]["memory"]["half_life"], "{:.2f}", "0.34")
    c("half-life RV39 PCS3 (d)", P[g3_]["memory"]["half_life"], "{:.2f}", "0.61")
    c("half-life RV39 PCS1 (h)", 24 * P[g1]["memory"]["half_life"], "{:.0f}", "7")
    c("half-life RV-Hanks (h)", 24 * P[g2]["memory"]["half_life"], "{:.0f}", "8")
    c("half-life RV39 PCS3 (h)", 24 * P[g3_]["memory"]["half_life"], "{:.0f}", "15")
    C = D["gamma_comparisons"]
    c("p, PCS1 groups", C[f"{g1} | {g2}"]["p"], "{:.2f}", "0.73")
    k13 = C[f"{g1} | {g3_}"]
    c("ratio RV39 PCS3 / PCS1", k13["ratio"]["median"], "{:.2f}", "0.51")
    c("ratio lower", k13["ratio"]["ci"][0], "{:.2f}", "0.31"); c("ratio upper", k13["ratio"]["ci"][1], "{:.2f}", "0.84")
    c("p, RV39 studies", k13["p"], "{:.3f}", "0.011")
    ph = [C[f"{g} | {g4}"]["p"] for g in RV]
    c("p H1N1 min", min(ph), "{:.2f}", "0.06"); c("p H1N1 max", max(ph), "{:.2f}", "0.13")
    qm = [P[g]["memory"]["q"] for g in GROUPS]
    c("memory q min", min(qm), "{:.2f}", "0.07"); c("memory q max", max(qm), "{:.2f}", "0.26")
    dr = np.array(P[COVID]["draws"])
    c("SARS-CoV-2 gamma lower", P[COVID]["ci"]["gamma"][0], "{:.2f}", "0.27")
    c("SARS-CoV-2 q lower", P[COVID]["ci"]["q"][0], "{:.2f}", "0.07")
    c("replicates with small q, %", 100 * np.mean(dr[:, 0] < 0.5), "{:.0f}", "76")
    c("replicates with q > 1, %", 100 * np.mean(dr[:, 0] >= 1), "{:.0f}", "22")
    c("gamma of those", float(np.median(dr[dr[:, 0] >= 1, 1])), "{:.1f}", "0.3")

    # ---- kinetic model
    Cv = K[COVID]
    pids = sorted(Cv, key=int)
    sym = [p for p in pids if Cv[p]["symptomatic"]]
    arr = lambda key: np.array([Cv[p][key] for p in pids])
    c("viral load measurements", int(arr("n").sum()), "{:d}", "385")
    c("below the limit", int(arr("n_censored").sum()), "{:d}", "102")
    c("peak time min", arr("t_peak").min(), "{:.1f}", "2.8"); c("peak time max", arr("t_peak").max(), "{:.1f}", "7.8")
    c("RMSE min", arr("rmse").min(), "{:.2f}", "0.48"); c("RMSE max", arr("rmse").max(), "{:.2f}", "0.92")
    gap = max(Cv[p]["ssr_other_seed"] / Cv[p]["ssr"] - 1 for p in pids)
    checks.append(("two searches agree to 1e-8", f"{gap:.1e}", "< 1e-8", gap < 1e-8, "$10^{-8}$" in main_tex, "main"))
    c("delta min", arr("delta").min(), "{:.2f}", "0.84"); c("delta max", arr("delta").max(), "{:.2f}", "2.13")
    c("delta median", np.median(arr("delta")), "{:.2f}", "1.11")
    c("lifespan min (h)", 24 / arr("delta").max(), "{:.0f}", "11"); c("lifespan max (h)", 24 / arr("delta").min(), "{:.0f}", "29")
    c("R0 min", arr("R0").min(), "{:.1f}", "7.0"); c("R0 max", arr("R0").max(), "{:.0f}", "209")
    c("R0 median", np.median(arr("R0")), "{:.1f}", "16.3")
    c("tinf min", arr("tinf_h").min(), "{:.2f}", "0.80"); c("tinf max", arr("tinf_h").max(), "{:.2f}", "4.04")
    c("tinf median", np.median(arr("tinf_h")), "{:.2f}", "2.36")
    lo = K["bounds_log10"][0][3]
    c("V(0) at lower bound", sum(abs(Cv[p]["log10_theta"][3] - lo) < 1e-4 for p in pids), "{:d}", "2")
    f2 = lambda x: f"{x:.2f}".replace("-", "$-$")
    for p in pids:
        f, cc = Cv[p], Cv[p]["ci"]
        for key in ("delta", "R0", "tinf_h"):
            has(f"P{p} {key}", g3(f[key])); has(f"P{p} {key} interval", ci(cc[key]))
        for key in ("beta", "p", "V0"):
            has(f"P{p} log10 {key}", f2(np.log10(f[key])))
            has(f"P{p} log10 {key} interval", "(" + f2(np.log10(cc[key][0])) + ", " + f2(np.log10(cc[key][1])) + ")")
    M = K["shared"]["models"]
    best = min(m["aicc"] for m in M.values())
    for k, m in M.items():
        v = m["aicc"] - best
        has(f"forms dAICc, {k}", r"\textbf{0.0}" if v < 0.05 else f"{v:.1f}")
    second = sorted(m["aicc"] - best for k, m in M.items() if "personal" in k)[1]
    c("next best form", second, "{:.1f}", "61.3")
    c("shared power law", M["Vq, shared"]["aicc"] - best, "{:.1f}", "79.8")
    single = [M[f"{v}, personal"]["aicc"] for v in ("I", "E", "V")]
    checks.append(("single linear forms within 5", f"{max(single) - min(single):.1f}", "< 5",
                   max(single) - min(single) < 5, "within 5 units" in main_tex, "main"))
    wins = sum(min(FORMS, key=lambda v: Cv[p]["symptoms"][v]["aicc"]) == "Vq" for p in sym)
    near = sum(Cv[p]["symptoms"]["Vq"]["aicc"] - min(Cv[p]["symptoms"][v]["aicc"] for v in FORMS) <= 2 for p in sym)
    c("participants with symptoms", len(sym), "{:d}", "11")
    c("power form best for", wins, "{:d}", "5"); c("power form within 2 for", near, "{:d}", "6")
    q = np.array([Cv[p]["symptoms"]["Vq"]["q"] for p in sym])
    c("exponent below 1 for", int(np.sum(q < 1)), "{:d}", "9"); c("median exponent", np.median(q), "{:.2f}", "0.24")
    c("interval excludes 1 for", sum(Cv[p]["ci"]["q_Vq"][1] < 1 or Cv[p]["ci"]["q_Vq"][0] > 1 for p in sym), "{:d}", "3")
    c("resolution at upper bound for", sum(Cv[p]["symptoms"]["Vq"]["gamma"] >= 99.9 for p in sym), "{:d}", "4")

    # ---- cytokines
    for g in CYTO:
        r = D["signals"][g]
        f = r["fits"]
        best = min(min(v["static"]["aicc"], v["memory"]["aicc"]) for v in f.values())
        for s in r["signals"]:
            for kind in ("memory", "static"):
                v = f[s][kind]["aicc"] - best
                has(f"{g} {s} {kind}", r"\textbf{0.0}" if v < 0.05 else f"{v:.1f}")
            has(f"{g} {s} gamma", f"{g3(f[s]['memory']['gamma'])} {ci(f[s]['memory']['ci'])}")
    r3, rh = D["signals"]["RV39 (PCS3)"], D["signals"]["H1N1 (PMBC)"]
    c("cytokine volunteers, rhinovirus", r3["N"], "{:d}", "140"); c("cytokine volunteers, influenza", rh["N"], "{:d}", "12")
    c("IL-6 ahead without memory, RV", r3["fits"]["titer"]["static"]["aicc"] - r3["fits"]["il6"]["static"]["aicc"], "{:.1f}", "73.3")
    c("IL-6 ahead without memory, flu", rh["fits"]["titer"]["static"]["aicc"] - rh["fits"]["il6"]["static"]["aicc"], "{:.1f}", "24.5")
    c("virus ahead with memory, RV", r3["fits"]["il6"]["memory"]["aicc"] - r3["fits"]["titer"]["memory"]["aicc"], "{:.1f}", "100.5")
    c("virus ahead with memory, flu", rh["fits"]["il6"]["memory"]["aicc"] - rh["fits"]["titer"]["memory"]["aicc"], "{:.1f}", "38.1")
    c("virus best in replicates, RV %", 100 * r3["wins"]["titer, memory"] / r3["nboot"], "{:.1f}", "96.5")
    c("virus best in replicates, flu %", 100 * rh["wins"]["titer, memory"] / rh["nboot"], "{:.1f}", "93.4")

    # ---- identifiability
    if ID and "profile" in ID:
        Pr = ID["profile"]
        for nm in NAMES + ["c", "k"]:
            n = Pr["counts"][nm]
            has(f"verdicts {nm}", f"& {n['identifiable']} & {n['one-sided']} & {n['unbounded']} \\\\")
        es = [Pr[p]["symptoms"]["eclipse_share"] for p in sym]
        neither = sum(not (e["excludes_I_only"] or e["excludes_E_only"]) for e in es)
        has("eclipse share, neither excluded", f"{neither} of the 11")
        for form, rows in ID["struct"].items():
            for lab, r in rows.items():
                checks.append((f"rank {form} {lab}", f"{r['rank']}/{r['ncol']}", "full", r["rank"] == r["ncol"],
                               True, "main"))
                checks.append((f"control {form} {lab}", f"{r['control']['rank']}/{r['control']['ncol']}",
                               "one short", r["control"]["rank"] == r["control"]["ncol"] - 1, True, "main"))

    # ---- discussion and abstract
    c("variation explained, at most %", 100 * max(r2s), "{:.0f}", "16"); has("at most 16%", r"at most 16\%")
    has("half-life in hours", "7 to\n15~h"); has("half-life in abstract", "half-life of 7 to 15~h")
    c("delta median, discussion", np.median(arr("delta")), "{:.1f}", "1.1"); has("delta median, discussion", "median of 1.1~day")
    c("R0 median, discussion", np.median(arr("R0")), "{:.0f}", "16"); has("R0 range, discussion", "from 7.0 to 209 with a median of 16")

    # ---- supplement
    a1 = np.array(F[g1]["a_i"]["a"])
    c("a_i lower quartile", np.percentile(a1, 25), "{:.2f}", "1.58", sup_tex, "sup")
    c("a_i upper quartile", np.percentile(a1, 75), "{:.1f}", "12.2", sup_tex, "sup")
    c("a_i zero for", int(np.sum(a1 < 1e-9)), "{:d}", "25", sup_tex, "sup"); has("a_i zero", "25 of the 110", sup_tex, "sup")
    for g, (lo_, hi_) in zip(RV, (("1.87", "2.76"), ("1.74", "2.11"), ("1.13", "1.37"))):
        c(f"gamma, shed 1 d, {g}", RB[g]["shed >= 1 d"]["gamma"], "{:.2f}", lo_, sup_tex, "sup")
        c(f"gamma, shed 3 d, {g}", RB[g]["shed >= 3 d"]["gamma"], "{:.2f}", hi_, sup_tex, "sup")
    un = RB[COVID]["untreated 12"]
    c("untreated q", un["q"], "{:.2f}", "2.80", sup_tex, "sup"); c("untreated gamma", un["gamma"], "{:.3f}", "0.315", sup_tex, "sup")
    for k, r in ID["sens"].items():
        has(f"sens {k}", f"{r['delta_ratio']:.2f} & {r['R0_ratio']:.2f} & {r['gamma_I_ratio']:.2f} & {g3(r['q_median'])}", sup_tex, "sup")
    cs = [r["cos_aE_aI"] for r in ID["struct"]["EI"].values()]
    c("cosine min", min(cs), "{:.2f}", "0.69", sup_tex, "sup"); c("cosine max", max(cs), "{:.2f}", "0.99", sup_tex, "sup")
    c("cosine above 0.85", sum(x > 0.85 for x in cs), "{:d}", "9", sup_tex, "sup"); has("cosine count", "9 of\nthe 12", sup_tex, "sup")
    for p in pids:
        has(f"verdict row P{p}", f"Participant {p} & " + " & ".join(Pr[p][nm]["verdict"][0].upper() for nm in NAMES + ["c", "k"]), sup_tex, "sup")
    if RB:
        for g, rows in RB.items():
            for lab, r in rows.items():
                has(f"robustness {g} {lab}", f"{g3(r['gamma'])} {ci(r['ci']['gamma'])}", sup_tex, "sup")
                has(f"robustness dAICc {g} {lab}", f"{r['daicc']:.1f}", sup_tex, "sup")
    for p in sym:
        s, cc = Cv[p]["symptoms"], Cv[p]["ci"]
        has(f"sup P{p} q", f"{g3(s['Vq']['q'])} {ci(cc['q_Vq'])}", sup_tex, "sup")
        has(f"sup P{p} gamma", f"{g3(s['Vq']['gamma'])} {ci(cc['gamma_Vq'])}", sup_tex, "sup")
    for g in GROUPS:
        has(f"sup pooled R0 {g}", f"{g3(K[g]['R0'])} {ci(K[g]['ci']['R0'])}", sup_tex, "sup")
        has(f"sup pooled delta {g}", f"{g3(K[g]['delta'])} {ci(K[g]['ci']['delta'])}", sup_tex, "sup")
    for k, dd in C.items():
        has(f"sup ratio {k}", f"{dd['ratio']['median']:.2f} ({dd['ratio']['ci'][0]:.2f}, {dd['ratio']['ci'][1]:.2f})",
            sup_tex, "sup")

    # ---- whole phrases of the Results, built from the computed values, so that
    #      a number changed in the text is caught even if it occurs elsewhere
    W = {1: "one", 2: "two", 3: "three", 4: "four"}
    n_phr = [0]

    def phrase(text):
        n_phr[0] += 1
        checks.append((f"phrase {n_phr[0]}", text, text, True, text in flat, "main"))

    pm = lambda g: P[g]["memory"]
    hl = lambda g: pm(g)["half_life"]
    cg = lambda g: P[g]["ci"]["gamma"]
    phrase(rf"between {min(pct):.0f}\% and {max(pct):.0f}\% of the days")
    phrase(rf"between ${min(r2s):.2f}$ and {max(r2s):.2f}")
    phrase(rf"symptoms on {pct[1]:.0f}\% of such days")
    phrase(rf"lowering the \aicc{{}} by between {min(gain):.0f} and {max(gain):.0f} and increasing $R^2$ to "
           rf"between {min(r2a):.2f} and {max(r2a):.2f}")
    phrase(rf"by between {min(pw):.1f} and {max(pw):.1f}, and it is within {d(COVID, 'power, a_i'):.1f} of the best")
    phrase(rf"between {min(qp):.2f} and {max(qp):.2f} for the rhinovirus groups and "
           rf"{F[COVID]['power, a_i']['q']:.2f} for SARS-CoV-2")
    phrase(rf"for only {int(np.nansum(per < -2))} of the {int(np.sum(~np.isnan(per)))} participants who reported "
           rf"symptoms, and the median $R^2$ was {float(np.nanmedian([p['r2'] for p in E[COVID]['persons']])):.2f}")
    phrase(rf"(by {-lag['RV39 (PCS3)']:.1f} and {-lag['H1N1 (PMBC)']:.1f}) but raised it for the other three groups "
           rf"(by between {min(worse):.1f} and {max(worse):.1f})")
    phrase(rf"in {min(later):.0f}\% to {max(later):.0f}\% of the volunteers of a group and earlier in "
           rf"{min(earlier):.0f}\% to {max(earlier):.0f}\%")
    phrase(rf"between {min(da):.0f} and {max(da):.0f} for the rhinovirus and influenza groups, but only "
           rf"{P[COVID]['daicc']:.1f} for SARS-CoV-2")
    phrase(rf"{pm(g1)['gamma']:.2f}~day$^{{-1}}$ (95\% CI {g3(cg(g1)[0])}, {g3(cg(g1)[1])}) for RV39 and "
           rf"{pm(g2)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g2)[0])}, {g3(cg(g2)[1])}) for RV-Hanks")
    phrase(rf"half-lives of {hl(g1):.2f} and {hl(g2):.2f}~days, or about {24 * hl(g1):.0f} and {24 * hl(g2):.0f}~h")
    phrase(rf"{pm(g3_)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g3_)[0])}, {g3(cg(g3_)[1])}), which corresponds to a "
           rf"half-life of {hl(g3_):.2f}~days, or about {24 * hl(g3_):.0f}~h")
    phrase(rf"not significant ($p={C[f'{g1} | {g2}']['p']:.2f}$)")
    phrase(rf"ratio of {k13['ratio']['median']:.2f} (95\% CI {k13['ratio']['ci'][0]:.2f}, "
           rf"{k13['ratio']['ci'][1]:.2f}; $p={k13['p']:.3f}$)")
    phrase(rf"{pm(g4)['gamma']:.2f}~day$^{{-1}}$, which corresponds to a half-life of about {hl(g4):.0f}~days")
    phrase(rf"wide ({cg(g4)[0]:.2f}, {cg(g4)[1]:.2f})")
    phrase(rf"($p$ between {min(ph):.2f} and {max(ph):.2f})")
    phrase(rf"between {min(qm):.2f} and {max(qm):.2f} in these four groups")
    phrase(rf"from {P[COVID]['ci']['gamma'][0]:.2f}~day$^{{-1}}$ to the upper bound of "
           rf"{P[COVID]['ci']['gamma'][1]:.0f}~day$^{{-1}}$, and that of $q$ from {P[COVID]['ci']['q'][0]:.2f} to the "
           rf"upper bound of {P[COVID]['ci']['q'][1]:.0f}")
    phrase(rf"In {100 * np.mean(dr[:, 0] < 0.5):.0f}\% of the replicates")
    phrase(rf"In {100 * np.mean(dr[:, 0] >= 1):.0f}\% of the replicates")
    phrase(rf"close to {float(np.median(dr[dr[:, 0] >= 1, 1])):.1f}~day$^{{-1}}$")
    phrase(rf"a total of {int(arr('n').sum())} measurements of which {int(arr('n_censored').sum())} were below")
    phrase(rf"between {arr('t_peak').min():.1f} and {arr('t_peak').max():.1f}~days after inoculation")
    phrase(rf"between {arr('rmse').min():.2f} and {arr('rmse').max():.2f}~$\log_{{10}}$ copies/mL")
    phrase(rf"between {arr('delta').min():.2f} and {arr('delta').max():.2f}~day$^{{-1}}$, with a median of "
           rf"{np.median(arr('delta')):.2f}~day$^{{-1}}$")
    phrase(rf"of {24 / arr('delta').max():.0f} to {24 / arr('delta').min():.0f}~h")
    phrase(rf"between {arr('R0').min():.1f} and {arr('R0').max():.0f}, with a median of {np.median(arr('R0')):.1f}")
    phrase(rf"between {arr('tinf_h').min():.2f} and {arr('tinf_h').max():.2f}~h, with a median of "
           rf"{np.median(arr('tinf_h')):.2f}~h")
    phrase(rf"lower bound for {W[sum(abs(Cv[p]['log10_theta'][3] - lo) < 1e-4 for p in pids)]} participants")
    phrase(rf"higher by {second:.1f}")
    phrase(rf"best form for {wins} of the {len(sym)} participants and is within 2 \aicc{{}} units of the best form for "
           rf"{near}")
    phrase(rf"less than 1 for {int(np.sum(q < 1))} of the {len(sym)} participants, with a median of {np.median(q):.2f}")
    nx = sum(Cv[p]["ci"]["q_Vq"][1] < 1 or Cv[p]["ci"]["q_Vq"][0] > 1 for p in sym)
    nb = sum(Cv[p]["symptoms"]["Vq"]["gamma"] >= 99.9 for p in sym)
    phrase(rf"excludes 1 for only {W[nx]} participants, and for {W[nb]} participants")
    phrase(rf"the difference is {M['Vq, shared']['aicc'] - min(m['aicc'] for m in M.values()):.1f}")
    phrase(rf"to the {r3['N']} volunteers of the RV39 (PCS3) group and the {rh['N']} volunteers of the H1N1 group")
    st = lambda r: r["fits"]["titer"]["static"]["aicc"] - r["fits"]["il6"]["static"]["aicc"]
    me = lambda r: r["fits"]["il6"]["memory"]["aicc"] - r["fits"]["titer"]["memory"]["aicc"]
    phrase(rf"by {st(r3):.1f} for rhinovirus and by {st(rh):.1f} for influenza")
    phrase(rf"by {me(r3):.1f} for rhinovirus and by {me(rh):.1f} for influenza")
    phrase(rf"in {100 * r3['wins']['titer, memory'] / r3['nboot']:.1f}\% of the bootstrap replicates for rhinovirus "
           rf"and in {100 * rh['wins']['titer, memory'] / rh['nboot']:.1f}\% for influenza")
    cnt = Pr["counts"]
    phrase(rf"production rate are identifiable for all {cnt['beta']['identifiable']} participants")
    phrase(rf"identifiable for {cnt['delta']['identifiable']} participants and has only a lower limit for the other "
           rf"{W[cnt['delta']['one-sided']]}")
    phrase(rf"identifiable for {cnt['V0']['identifiable']} participants and has only an upper limit for the other "
           rf"{cnt['V0']['one-sided']}")
    sens = list(ID["sens"].values())
    phrase(rf"at most {100 * max(abs(r['delta_ratio'] - 1) for r in sens):.0f}\%")
    phrase(rf"between {min(r['R0_ratio'] for r in sens):.2f} and {max(r['R0_ratio'] for r in sens):.2f}")
    v = lambda key: [Pr[p]["symptoms"][key]["verdict"] for p in sym]
    phrase(rf"is identifiable for {v('gamma_I').count('identifiable')} of the {len(sym)} participants")
    phrase(rf"exponent is identifiable for {v('q_Vq').count('identifiable')} participants and the resolution rate "
           rf"for {v('gamma_Vq').count('identifiable')}")
    both = sum(e["excludes_I_only"] and e["excludes_E_only"] for e in es)
    phrase(rf"For {neither} of the {len(sym)} participants, neither")
    phrase(rf"alone are excluded for {W[sum(e['excludes_E_only'] for e in es)]} participants and productively infected "
           rf"cells alone for {W[sum(e['excludes_I_only'] for e in es)]}, including {W[both]} participant")

    # ---- whole table rows
    cell = lambda v: r"\textbf{0.0}" if v < 0.05 else f"{v:.1f}"
    for k in F[g1]:
        phrase(" & ".join(cell(d(g, k)) for g in ALL_GROUPS) + r" \\")
    for g in ALL_GROUPS:
        m, cc = pm(g), P[g]["ci"]
        ss0 = F[g]["constant"]["ssr"]
        phrase(f"{g3(m['q'])} {ci(cc['q'])} & {g3(m['gamma'])} {ci(cc['gamma'])} & {g3(m['half_life'])} & "
               f"{1 - P[g]['static']['ssr'] / ss0:.2f} & {1 - m['ssr'] / ss0:.2f} & {P[g]['daicc']:.1f}")
    for p in pids:
        f, cc = Cv[p], Cv[p]["ci"]
        lg = lambda key: f2(np.log10(f[key]))
        lc = lambda key: "(" + f2(np.log10(cc[key][0])) + ", " + f2(np.log10(cc[key][1])) + ")"
        phrase(f"{p} & {lg('beta')} & {g3(f['delta'])} & {lg('p')} & {lg('V0')} & {g3(f['R0'])} & "
               f"{g3(f['tinf_h'])} & {f['rmse']:.2f}")
        phrase(" & ".join(r"{\scriptsize " + x + "}" for x in (lc("beta"), ci(cc["delta"]), lc("p"), lc("V0"),
                                                                ci(cc["R0"]), ci(cc["tinf_h"]))))
    bestM = min(m["aicc"] for m in M.values())
    for v_ in FORMS:
        a, b = M[f"{v_}, personal"], M[f"{v_}, shared"]
        phrase(f"& {a['K']} & {a['ssr']:.0f} & {cell(a['aicc'] - bestM)} & {b['K']} & {b['ssr']:.0f} & "
               f"{cell(b['aicc'] - bestM)} &")
    for g in CYTO:
        f = D["signals"][g]["fits"]
        b = min(min(x["static"]["aicc"], x["memory"]["aicc"]) for x in f.values())
        for sgn in f:
            phrase(f"& {cell(f[sgn]['memory']['aicc'] - b)} & {f[sgn]['static']['aicc'] - b:.1f} & "
                   f"{g3(f[sgn]['memory']['gamma'])} {ci(f[sgn]['memory']['ci'])}")

    # ---- references from the main text to numbered items of the supplement
    import re
    tabs = re.findall(r"\\label\{(tab:s_\w+)\}", sup_tex)
    figs = re.findall(r"\\label\{(fig:\w+)\}", sup_tex)
    for ref, label, order in (("Table~S1", "tab:s_emp", tabs), ("Table~S3", "tab:s_robust", tabs),
                              ("Table~S4", "tab:s_sym", tabs), ("Table~S6", "tab:s_struct", tabs),
                              ("Table~S8", "tab:s_sens", tabs), ("Figs.~S1 and S2", "fig:digit_a", figs),
                              ("Figs.~S3 and S4", "fig:prof_a", figs)):
        n = order.index(label) + 1
        want = int(re.search(r"S(\d+)", ref).group(1))
        checks.append((f"supplement reference {ref}", f"S{n}", f"S{want}", n == want, ref in flat, "main"))

    fails = 0
    for label, got, text, ok_val, ok_doc, docname in checks:
        if not (ok_val and ok_doc):
            fails += 1
            why = "value differs" if not ok_val else f"not found in {docname}"
            print(f"  FAIL  {label}: computed {got!r}, quoted {text!r} ({why})")
    print(f"{len(checks) - fails} of {len(checks)} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
