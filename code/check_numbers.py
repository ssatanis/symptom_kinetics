"""
Cross-check the numbers quoted in the manuscript against the results files.

Every check rebuilds a phrase or a table row of the manuscript from the values
in results/*.json (or from the data) and looks for it in the document. A
number that is changed in the text and not in the results, or the reverse,
leaves the rebuilt phrase without a match, and the check fails. A few checks
test statements that are not numbers (which model is best, how many bounds
are reached) by evaluating them on the results.

This is the companion to check_manuscript.py, which checks structure. Run both
after any edit that touches a fitted quantity.

    cd code && python3 check_numbers.py
"""
import os, re, sys
import numpy as np
import fit_kinetic as FK
from common import GROUPS, COVID, ALL_GROUPS, J, paired
from fit_kinetic import FORMS, NAMES
from fit_drive import CYTO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = list(GROUPS)[:3]
W = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def g3(x):
    """Three significant figures in plain notation, as used in the tables."""
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x:.0f}" if e >= 2 else f"{x:.{2 - e}f}"


def ci(v, f=g3):
    return f"({f(v[0])}, {f(v[1])})"


def neg(s):
    return s.replace("-", "$-$") if s.startswith("-") else s


def cell(v):
    return r"\textbf{0.0}" if v < 0.05 else f"{v:.1f}"


def main():
    flat = {"main": " ".join(open(os.path.join(ROOT, "main.tex")).read().split()),
            "sup": " ".join(open(os.path.join(ROOT, "supplement.tex")).read().split())}
    sup_raw = open(os.path.join(ROOT, "supplement.tex")).read()
    E, D, K, ID, RB = (J("fit_empirical.json"), J("fit_drive.json"), J("fit_kinetic.json"),
                       J("identifiability.json"), J("robustness.json"))
    checks = []

    def phrase(text, doc="main"):
        checks.append((text, doc, " ".join(text.split()) in flat[doc]))

    def true(label, condition):
        checks.append((label, "results", bool(condition)))

    # ---------------------------------------------------------------- data
    pct = []
    for g in ALL_GROUPS:
        _, _, logv, s = paired(g)
        pct.append(100 * np.mean(s[logv <= 0] > 0))
        phrase(f"& {E[g]['N']} & {E[g]['n']} &")
    phrase(rf"between {min(pct):.0f}\% and {max(pct):.0f}\% of the days")
    phrase(rf"symptoms on {pct[1]:.0f}\% of such days")

    # ---------------------------------------------------------------- empirical relationship
    F = {g: E[g]["fits"] for g in ALL_GROUPS}
    d = lambda g, k: F[g][k]["aicc"] - min(v["aicc"] for v in F[g].values())
    best = {g: min(F[g], key=lambda k: F[g][k]["aicc"]) for g in ALL_GROUPS}
    g1, g2, g3_, g4 = list(GROUPS)
    four = RV + [COVID]
    r2s = [F[g]["shared"]["r2"] for g in ALL_GROUPS]
    r2c = [F[g]["personal constant"]["r2"] for g in ALL_GROUPS]
    phrase(rf"between ${min(r2s):.2f}$ and {max(r2s):.2f}")
    phrase(rf"has an $R^2$ between {min(r2c):.2f} and {max(r2c):.2f}")
    gain = [d(g, "shared") - d(g, "a_i") for g in four]
    phrase(rf"lowers the \aicc{{}} by between {min(gain):.0f} and {max(gain):.0f} relative to shared parameters")
    pc = lambda g, k: F[g]["personal constant"]["aicc"] - F[g][k]["aicc"]
    phrase(rf"the personal constant, by {pc(g1, 'a_i'):.1f}, {pc(g2, 'a_i'):.1f} and {pc(COVID, 'a_i'):.1f}")
    true("personal constant is the best version for RV39 (PCS3) and H1N1 only",
         [g for g in ALL_GROUPS if best[g] == "personal constant"] == [g3_, g4])
    true("a_i sigmoid beats the personal constant for RV39 (PCS1), RV-Hanks, SARS-CoV-2",
         all(pc(g, "a_i") > 0 for g in (g1, g2, COVID)))
    true("a_i, b_i is the best version for SARS-CoV-2", best[COVID] == "a_i, b_i")
    pw = [d(g, "a_i") - d(g, "power, a_i") for g in ALL_GROUPS]
    phrase(rf"groups, by between {min(pw):.1f} and {max(pw):.1f}")
    true("power law with a_i is the best version for RV39 (PCS1) and RV-Hanks only",
         [g for g in ALL_GROUPS if best[g] == "power, a_i"] == [g1, g2])
    qp = [F[g]["power, a_i"]["q"] for g in RV]
    qc = F[COVID]["power, a_i"]["q"]
    phrase(rf"between {min(qp):.2f} and {max(qp):.2f} for the rhinovirus groups and {qc:.2f} for SARS-CoV-2")
    ten = [100 * (10 ** q - 1) for q in qp + [qc]]
    phrase(rf"symptom score of only {min(ten):.0f}\% to {max(ten):.0f}\%")
    phrase(rf"symptom score of {min(ten):.0f}\% to {max(ten):.0f}\%, so")
    per = [p for p in E[COVID]["persons"] if np.isfinite(p.get("r2", np.nan))]
    nb = sum(p["daicc"] < -2 for p in per)
    phrase(rf"for only {nb} of the {len(per)} participants with a non-zero symptom score, and $R^2$ was below 0.5 "
           rf"for {sum(p['r2'] < 0.5 for p in per)}")
    phrase(rf"for {sum(p['q'] >= 19.99 for p in per)} participants and was 0.15 or less for "
           rf"{sum(p['q'] <= 0.15 for p in per)}")
    lb = [p["logb"] for p in per]
    true("per-participant log10 b spans the bounds 0 to 12", min(lb) < 1e-6 and max(lb) > 12 - 1e-6)
    lag = {g: E[g]["lags"]["1"]["aicc"] - E[g]["lags"]["0"]["aicc"] for g in ALL_GROUPS}
    better = [g for g in ALL_GROUPS if lag[g] < 0]
    worse = [v for v in lag.values() if v > 0]
    true("a one-day delay helps only RV39 (PCS3) and H1N1", better == [g3_, g4])
    phrase(rf"(by {-lag[g3_]:.1f} and {-lag[g4]:.1f}) but raised it for the other three groups "
           rf"(by between {min(worse):.1f} and {max(worse):.1f})")
    off = [np.array(E[g]["peak_offset"]) for g in ALL_GROUPS]
    later, earlier = [100 * np.mean(o > 0) for o in off], [100 * np.mean(o < 0) for o in off]
    phrase(rf"in {min(later):.0f}\% to {max(later):.0f}\% of the volunteers of a group and earlier in "
           rf"{min(earlier):.0f}\% to {max(earlier):.0f}\%")
    hi = {g: E[g]["lbmax"] for g in ALL_GROUPS}
    true("b at or near its upper bound in three groups",
         sum(F[g]["shared"]["logb"] > hi[g] - 0.5 for g in ALL_GROUPS) == 3)
    true("interval of b reaches the upper bound in four groups",
         sum(E[g]["ci"]["logb"][1] > hi[g] - 1e-6 for g in ALL_GROUPS) == 4)
    for g in ALL_GROUPS:
        sh, cc = F[g]["shared"], E[g]["ci"]
        phrase(" & ".join(f"{g3(sh[k])} {ci(cc[k])}" for k in ("a", "logb", "q")))
    for k in F[g1]:
        phrase(" & ".join(cell(d(g, k)) for g in ALL_GROUPS) + r" \\")
    for k in ("personal constant", "shared", "a_i", "power, a_i"):
        phrase(" & ".join(neg(f"{F[g][k]['r2']:.2f}") for g in ALL_GROUPS) + r" \\")

    # ---------------------------------------------------------------- model with memory
    P = D["power"]
    pm = lambda g: P[g]["memory"]
    hl = lambda g: pm(g)["half_life"]
    cg = lambda g: P[g]["ci"]["gamma"]
    da = [P[g]["daicc"] for g in GROUPS]
    phrase(rf"between {min(da):.0f} and {max(da):.0f} for the rhinovirus and influenza groups and "
           rf"{P[COVID]['daicc']:.1f} for SARS-CoV-2")
    pcm = [F[g]["personal constant"]["aicc"] - pm(g)["aicc"] for g in ALL_GROUPS]
    phrase(rf"groups, by between {min(pcm):.0f} and {max(pcm):.0f}, including")
    sub = [RB["sublimit"][g]["daicc"] for g in GROUPS]
    phrase(rf"by between {min(sub):.0f} and {max(sub):.0f} for the rhinovirus and influenza groups")
    true("memory preferred under every choice of the robustness analysis",
         all(r["daicc"] > 2 for k in ("unadjusted", "step", "sublimit") for r in RB[k].values())
         and all(r["daicc"] > 2 for g in RB["inclusion"] for r in RB["inclusion"][g].values()))
    phrase(rf"{pm(g1)['gamma']:.2f}~day$^{{-1}}$ (95\% CI {g3(cg(g1)[0])}, {g3(cg(g1)[1])}) for RV39 and "
           rf"{pm(g2)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g2)[0])}, {g3(cg(g2)[1])}) for RV-Hanks")
    phrase(rf"half-lives of {hl(g1):.2f} and {hl(g2):.2f}~days, or about {24 * hl(g1):.0f} and {24 * hl(g2):.0f}~h")
    phrase(rf"{pm(g3_)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g3_)[0])}, {g3(cg(g3_)[1])}), which corresponds to a "
           rf"half-life of {hl(g3_):.2f}~days, or about {24 * hl(g3_):.0f}~h")
    phrase(rf"half-life of {24 * hl(g1):.0f} to {24 * hl(g3_):.0f}~h for rhinovirus")
    C = D["gamma_comparisons"]
    k12, k13 = C[f"{g1} | {g2}"], C[f"{g1} | {g3_}"]
    phrase(rf"not significant ($p={k12['p']:.2f}$)")
    phrase(rf"ratio of {k13['ratio']['median']:.2f} (95\% CI {k13['ratio']['ci'][0]:.2f}, "
           rf"{k13['ratio']['ci'][1]:.2f}; $p={k13['p']:.3f}$)")
    true("RV39 comparison would not survive correction for ten comparisons", 0.005 < k13["p"] < 0.05)
    true("no other comparison of gamma has p below 0.05", sum(v["p"] < 0.05 for v in C.values()) == 1)
    phrase(rf"{pm(g4)['gamma']:.2f}~day$^{{-1}}$, which corresponds to a half-life of about {hl(g4):.0f}~days")
    phrase(rf"wide ({cg(g4)[0]:.2f}, {cg(g4)[1]:.2f})")
    ph = [C[f"{g} | {g4}"]["p"] for g in RV]
    phrase(rf"($p$ between {min(ph):.2f} and {max(ph):.2f})")
    qm = [pm(g)["q"] for g in GROUPS]
    phrase(rf"between {min(qm):.2f} and {max(qm):.2f} in these four groups")
    dr = np.array(P[COVID]["draws"])
    small = 100 * np.mean(dr[:, 0] < 0.5)
    phrase(rf"best-fit resolution rate is {pm(COVID)['gamma']:.2f}~day$^{{-1}}$, which corresponds to a half-life of "
           rf"{hl(COVID):.2f}~days")
    phrase(rf"extends from {cg(COVID)[0]:.2f}~day$^{{-1}}$ to the upper bound of {cg(COVID)[1]:.0f}~day$^{{-1}}$, and "
           rf"that of $q$ from {P[COVID]['ci']['q'][0]:.3f} to {P[COVID]['ci']['q'][1]:.2f}")
    phrase(rf"In {small:.0f}\% of the bootstrap replicates")
    phrase(rf"the other {100 - round(small):.0f}\%")
    phrase(rf"a median of {np.median(dr[dr[:, 0] >= 0.5, 1]):.2f}~day$^{{-1}}$")
    un = RB["inclusion"][COVID]["untreated 12"]
    phrase(rf"with $q={un['q']:.2f}$ and $\gamma={un['gamma']:.2f}$~day$^{{-1}}$")
    for g in ALL_GROUPS:
        m, cc = pm(g), P[g]["ci"]
        ss0 = F[g]["constant"]["ssr"]
        phrase(f"{g3(m['q'])} {ci(cc['q'])} & {g3(m['gamma'])} {ci(cc['gamma'])} & {g3(m['half_life'])} & "
               f"{1 - P[g]['static']['ssr'] / ss0:.2f} & {1 - m['ssr'] / ss0:.2f} & {P[g]['daicc']:.1f}")

    # ---------------------------------------------------------------- cytokines
    r3, rh = D["signals"][g3_], D["signals"][g4]
    st = lambda r: r["fits"]["titer"]["static"]["aicc"] - r["fits"]["il6"]["static"]["aicc"]
    stp = lambda r: r["power"]["static"]["aicc"] - r["fits"]["il6"]["static"]["aicc"]
    me = lambda r: r["fits"]["il6"]["memory"]["aicc"] - r["fits"]["titer"]["memory"]["aicc"]
    phrase(rf"to the {r3['N']} volunteers of the RV39 (PCS3) group and the {rh['N']} volunteers of the H1N1 group")
    phrase(rf"by {st(r3):.1f} for rhinovirus and by {st(rh):.1f} for influenza")
    phrase(rf"fit to the same volunteers, by {stp(r3):.1f} and {stp(rh):.1f}")
    phrase(rf"by {me(r3):.1f} for rhinovirus and by {me(rh):.1f} for influenza")
    phrase(rf"in {100 * r3['wins']['titer, memory'] / r3['nboot']:.1f}\% of the bootstrap replicates for rhinovirus "
           rf"and in {100 * rh['wins']['titer, memory'] / rh['nboot']:.1f}\% for influenza")
    for g in CYTO:
        f = D["signals"][g]["fits"]
        b = min(min(x["static"]["aicc"], x["memory"]["aicc"]) for x in f.values())
        true(f"IL-6 is the best input without memory, {g}", min(f, key=lambda s: f[s]["static"]["aicc"]) == "il6")
        true(f"virus is the best input with memory, {g}", min(f, key=lambda s: f[s]["memory"]["aicc"]) == "titer")
        for sgn in f:
            phrase(f"& {cell(f[sgn]['memory']['aicc'] - b)} & {f[sgn]['static']['aicc'] - b:.1f} & "
                   f"{g3(f[sgn]['memory']['gamma'])} {ci(f[sgn]['memory']['ci'])}")

    # ---------------------------------------------------------------- kinetic model
    Cv = K[COVID]
    pids = sorted(Cv, key=int)
    sym = [p for p in pids if Cv[p]["symptomatic"]]
    people = FK.covid_people()
    arr = lambda key: np.array([Cv[p][key] for p in pids])

    def rmse_q(p):
        dd = people[int(p)]
        ok = ~dd["cens"]
        return float(np.sqrt(np.mean((np.array(Cv[p]["pred"])[ok] - dd["logv"][ok]) ** 2)))
    rq = [rmse_q(p) for p in pids]
    phrase(rf"a total of {int(arr('n').sum())} measurements of which {int(arr('n_censored').sum())} were below")
    phrase(rf"between {arr('t_peak').min():.1f} and {arr('t_peak').max():.1f}~days after inoculation")
    phrase(rf"is between {min(rq):.2f} and {max(rq):.2f}~$\log_{{10}}$ copies/mL")
    true("two searches agree to a relative 1e-7", max(Cv[p]["ssr_other_seed"] / Cv[p]["ssr"] - 1 for p in pids) < 1e-7)
    phrase(r"$10^{-7}$ (Table~S7)")
    phrase(rf"between {arr('delta').min():.2f} and {arr('delta').max():.2f}~day$^{{-1}}$, with a median of "
           rf"{np.median(arr('delta')):.2f}~day$^{{-1}}$")
    phrase(rf"of {24 / arr('delta').max():.0f} to {24 / arr('delta').min():.0f}~h")
    phrase(rf"between {g3(arr('R0').min())} and {g3(arr('R0').max())}, with a median of {g3(np.median(arr('R0')))}")
    phrase(rf"between {arr('tinf_h').min():.2f} and {arr('tinf_h').max():.2f}~h, with a median of "
           rf"{np.median(arr('tinf_h')):.2f}~h")
    lo = K["bounds_log10"][0][3]
    nlow = sum(abs(Cv[p]["log10_theta"][3] - lo) < 1e-4 for p in pids)
    phrase(rf"lower bound for {W[nlow]} participant{'s' if nlow != 1 else ''}")
    true("interval of V(0) covers more than two orders of magnitude for every participant",
         all(np.log10(Cv[p]["ci"]["V0"][1] / Cv[p]["ci"]["V0"][0]) > 2 for p in pids))
    f2 = lambda x: neg(f"{x:.2f}")
    for i, p in enumerate(pids):
        f, cc = Cv[p], Cv[p]["ci"]
        lg = lambda key: f2(np.log10(f[key]))
        lc = lambda key: "(" + f2(np.log10(cc[key][0])) + ", " + f2(np.log10(cc[key][1])) + ")"
        phrase(f"{p} & {lg('beta')} & {g3(f['delta'])} & {lg('p')} & {lg('V0')} & {g3(f['R0'])} & "
               f"{g3(f['tinf_h'])} & {rq[i]:.2f}")
        phrase(" & ".join(r"{\scriptsize " + x + "}" for x in (lc("beta"), ci(cc["delta"]), lc("p"), lc("V0"),
                                                                ci(cc["R0"]), ci(cc["tinf_h"]))))
    M = K["shared"]["models"]
    bestM = min(m["aicc"] for m in M.values())
    true("power of the viral load with personal parameters is the best symptom model",
         min(M, key=lambda k: M[k]["aicc"]) == "Vq, personal")
    second = sorted(m["aicc"] - bestM for k, m in M.items() if "personal" in k)[1]
    tot = {v: sum(Cv[p]["symptoms"][v]["aicc"] for p in sym) for v in FORMS}
    second_sum = sorted(tot[v] - min(tot.values()) for v in FORMS)[1]
    phrase(rf"higher by {second:.1f}, or by {second_sum:.1f} when")
    wins = sum(min(FORMS, key=lambda v: Cv[p]["symptoms"][v]["aicc"]) == "Vq" for p in sym)
    near = sum(Cv[p]["symptoms"]["Vq"]["aicc"] - min(Cv[p]["symptoms"][v]["aicc"] for v in FORMS) <= 2 for p in sym)
    phrase(rf"symptom scores of the {len(sym)} participants with a non-zero symptom score")
    phrase(rf"best form for {wins} of the {len(sym)} participants and is within 2 \aicc{{}} units of the best form for "
           rf"{near}")
    q = np.array([Cv[p]["symptoms"]["Vq"]["q"] for p in sym])
    phrase(rf"less than 1 for {int(np.sum(q < 1))} of the {len(sym)} participants, with a median of {np.median(q):.2f}")
    nx = sum(Cv[p]["ci"]["q_Vq"][1] < 1 or Cv[p]["ci"]["q_Vq"][0] > 1 for p in sym)
    ng = sum(Cv[p]["symptoms"]["Vq"]["gamma"] >= 99.9 for p in sym)
    phrase(rf"excludes 1 for only {W[nx]} participants, and for {W[ng]} participants")
    single = [M[f"{v}, personal"]["aicc"] for v in ("I", "E", "V")]
    true("the three single linear forms are within 5 AICc units", max(single) - min(single) < 5)
    true("the form with both E and I is worse than either special case",
         M["EI, personal"]["aicc"] > max(M["I, personal"]["aicc"], M["E, personal"]["aicc"]))
    true("every shared version is worse than its personal version",
         all(M[f"{v}, shared"]["aicc"] > M[f"{v}, personal"]["aicc"] for v in FORMS))
    phrase(rf"the difference is {M['Vq, shared']['aicc'] - M['Vq, personal']['aicc']:.1f}")
    for v_ in FORMS:
        a, b = M[f"{v_}, personal"], M[f"{v_}, shared"]
        w = sum(min(FORMS, key=lambda v: Cv[p]["symptoms"][v]["aicc"]) == v_ for p in sym)
        nr = sum(Cv[p]["symptoms"][v_]["aicc"] - min(Cv[p]["symptoms"][v]["aicc"] for v in FORMS) <= 2 for p in sym)
        phrase(f"& {a['K']} & {a['ssr']:.0f} & {cell(a['aicc'] - bestM)} & {b['K']} & {b['ssr']:.0f} & "
               f"{cell(b['aicc'] - bestM)} & {w} & {nr}")

    # ---------------------------------------------------------------- identifiability
    Pr = ID["profile"]
    cnt = Pr["counts"]
    for nm in NAMES + ["c", "k"]:
        n = cnt[nm]
        phrase(f"& {n['identifiable']} & {n['one-sided']} & {n['unbounded']} \\\\")
    nid = lambda nm: cnt[nm]["identifiable"]
    true("beta and p identifiable for every participant", nid("beta") == nid("p") == len(pids))
    phrase(rf"production rate are identifiable for all {len(pids)} participants")
    phrase(rf"identifiable for {nid('delta')} participants and has only a lower limit for the other "
           rf"{W[len(pids) - nid('delta')]}")
    phrase(rf"identifiable for {nid('V0')} participants and is bounded on only one side for the other "
           rf"{len(pids) - nid('V0')}")
    true("delta has a lower limit for every participant, and V(0) is never unbounded",
         all(np.isfinite(Pr[p]["delta"]["ci_log10"][0]) for p in pids)
         and cnt["delta"]["unbounded"] == cnt["V0"]["unbounded"] == 0)
    true("c and k have no upper limit for any participant",
         all(not np.isfinite(Pr[p][nm]["ci_log10"][1]) for p in pids for nm in ("c", "k")))
    true("c has a lower limit for every participant and k for all but one",
         all(np.isfinite(Pr[p]["c"]["ci_log10"][0]) for p in pids)
         and sum(not np.isfinite(Pr[p]["k"]["ci_log10"][0]) for p in pids) == 1)
    sens = list(ID["sens"].values())
    phrase(rf"at most {100 * max(abs(r['delta_ratio'] - 1) for r in sens):.0f}\%")
    phrase(rf"between {min(r['R0_ratio'] for r in sens):.2f} and {max(r['R0_ratio'] for r in sens):.2f}")
    true("power of the viral load stays the best form when c or k is changed",
         all(min(r["summed_aicc"], key=r["summed_aicc"].get) == "Vq" for r in sens))
    v = lambda key: [Pr[p]["symptoms"][key]["verdict"] for p in sym]
    phrase(rf"is identifiable for {v('gamma_I').count('identifiable')} of the {len(sym)} participants")
    phrase(rf"exponent is identifiable for {v('q_Vq').count('identifiable')} participants and the resolution rate "
           rf"for {v('gamma_Vq').count('identifiable')}")
    es = [Pr[p]["symptoms"]["eclipse_share"] for p in sym]
    neither = sum(not (e["excludes_I_only"] or e["excludes_E_only"]) for e in es)
    both = sum(e["excludes_I_only"] and e["excludes_E_only"] for e in es)
    phrase(rf"For {neither} of the {len(sym)} participants, neither")
    phrase(rf"alone are excluded for {W[sum(e['excludes_E_only'] for e in es)]} participants and productively infected "
           rf"cells alone for {W[sum(e['excludes_I_only'] for e in es)]}, including {W[both]} participant")
    for form, rows in ID["struct"].items():
        true(f"sensitivity matrix has full rank, {form}", all(r["rank"] == r["ncol"] for r in rows.values()))
        true(f"control loses exactly one rank, {form}",
             all(r["control"]["rank"] == r["control"]["ncol"] - 1 for r in rows.values()))

    # ---------------------------------------------------------------- discussion and abstract
    phrase(rf"at most {100 * max(r2s):.0f}\%")
    phrase(rf"explained {100 * min(r2c):.0f}\% to {100 * max(r2c):.0f}\% of the variation")
    phrase(rf"median of {np.median(arr('delta')):.1f}~day$^{{-1}}$")
    phrase(rf"from {g3(arr('R0').min())} to {g3(arr('R0').max())} with a median of {np.median(arr('R0')):.0f}")

    # ---------------------------------------------------------------- supplement
    a1 = np.array(F[g1]["a_i"]["a"])
    phrase(rf"$a_i$ are {np.percentile(a1, 25):.2f} and {np.percentile(a1, 75):.1f}, and $a_i$ is zero for "
           rf"{int(np.sum(a1 < 1e-9))} of the {len(a1)} volunteers", "sup")
    for pid, p in zip(E[COVID]["ids"], E[COVID]["persons"]):
        if np.isfinite(p.get("r2", np.nan)):
            r2 = f"{p['r2']:.2f}".replace("-0.00", "0.00")
            phrase(f"{pid} & {p['n']} & {g3(p['a'])} & {g3(p['logb']) if p['logb'] > 0 else '0'} & {g3(p['q'])} & "
                   f"{neg(r2)} & {neg(f'{p['daicc']:.1f}')}", "sup")
    phrase(rf"for {sum(p['q'] >= 19.99 for p in per)} of the {len(per)} participants, for whom", "sup")
    phrase(rf"For {len(per) - nb} of the {len(per)} participants, the fit is not", "sup")
    lt = RB["log_titer"]
    for g in ALL_GROUPS:
        r = lt[g]
        phrase(f"{neg(f'{r['shared']['r2']:.2f}')} & {g3(r['shared']['b'])} & {g3(r['shared']['c'])} & "
               f"{neg(f'{r['shared']['daicc_vs_V']:.1f}')} & {neg(f'{r['a_i']['r2']:.2f}')} & {g3(r['a_i']['b'])} & "
               f"{g3(r['a_i']['c'])} & {neg(f'{r['a_i']['daicc_vs_V']:.1f}')}", "sup")
    phrase(rf"$R^2$ is at most {max(lt[g]['shared']['r2'] for g in ALL_GROUPS):.2f}", "sup")
    true("sigmoid in log titer: b at its upper bound in four groups",
         sum(lt[g]["shared"]["b"] > 29.99 for g in ALL_GROUPS) == 4)
    true("sigmoid in log titer has a higher AICc than Eq. 1 in every group, both versions",
         all(lt[g][k]["daicc_vs_V"] > 0 for g in ALL_GROUPS for k in ("shared", "a_i")))
    row = lambda r: (f"{r['N']} & {r['n']} & {g3(r['q'])} {ci(r['ci']['q'])} & {g3(r['gamma'])} "
                     f"{ci(r['ci']['gamma'])} & {r['daicc']:.1f}")
    for g in ALL_GROUPS:
        for r in RB["inclusion"][g].values():
            phrase(row(r), "sup")
        for k in ("unadjusted", "step", "sublimit"):
            if g in RB[k]:
                phrase(row(RB[k][g]), "sup")
    inc = RB["inclusion"]
    phrase(rf"from {inc[g1]['shed >= 1 d']['gamma']:.2f} to {inc[g1]['shed >= 3 d']['gamma']:.2f}~day$^{{-1}}$ for "
           rf"RV39 (PCS1), from {inc[g2]['shed >= 1 d']['gamma']:.2f} to {inc[g2]['shed >= 3 d']['gamma']:.2f}"
           rf"~day$^{{-1}}$ for RV-Hanks and from {inc[g3_]['shed >= 1 d']['gamma']:.2f} to "
           rf"{inc[g3_]['shed >= 3 d']['gamma']:.2f}~day$^{{-1}}$ for RV39 (PCS3)", "sup")
    phrase(rf"exponent of {un['q']:.2f} and a resolution rate of {un['gamma']:.2f}~day$^{{-1}}$", "sup")
    for k, dd in C.items():
        phrase(f"{dd['ratio']['median']:.2f} ({dd['ratio']['ci'][0]:.2f}, {dd['ratio']['ci'][1]:.2f}) & "
               f"{dd['p']:.3f}", "sup")
    for p in sym:
        s, cc = Cv[p]["symptoms"], Cv[p]["ci"]
        bb = min(s[x]["aicc"] for x in FORMS)
        phrase(f"{p} & {Cv[p]['n_s']} & {g3(s['Vq']['q'])} {ci(cc['q_Vq'])} & {g3(s['Vq']['gamma'])} "
               f"{ci(cc['gamma_Vq'])} & {g3(s['I']['gamma'])} {ci(cc['gamma_I'])} & "
               + " & ".join(f"{s[x]['aicc'] - bb:.1f}" for x in FORMS), "sup")
    for p in pids:
        f = Cv[p]
        phrase(f"{p} & {f['n']} & {f['n_censored']} & {f['ssr']:.2f} &", "sup")
        phrase(f"Participant {p} & " + " & ".join(Pr[p][nm]["verdict"][0].upper() for nm in NAMES + ["c", "k"]), "sup")
    for g in GROUPS:
        f, cc, s = K[g], K[g]["ci"], K[g]["symptoms"]
        bb = min(s[x]["aicc"] for x in FORMS)
        phrase(f"{g3(f['delta'])} {ci(cc['delta'])} & {f2(np.log10(f['p']))} & {g3(f['R0'])} {ci(cc['R0'])} & "
               f"{f['rmse']:.2f} & " + " & ".join(f"{s[x]['aicc'] - bb:.1f}" for x in FORMS), "sup")
        phrase(f"{g} & " + " & ".join(Pr[g][nm]["verdict"][0].upper() for nm in NAMES + ["c", "k"]), "sup")
        true(f"power of the viral load is the best form for the pooled fit, {g}",
             min(FORMS, key=lambda x: s[x]["aicc"]) == "Vq")
    for r in sens:
        t = r["summed_aicc"]
        phrase(f"{r['delta_ratio']:.2f} & {r['R0_ratio']:.2f} & {r['gamma_I_ratio']:.2f} & {g3(r['q_median'])} & "
               + " & ".join(f"{t[x] - min(t.values()):.1f}" for x in FORMS), "sup")
    phrase(" & ".join(f"{tot[x] - min(tot.values()):.1f}" for x in FORMS), "sup")
    cs = [r["cos_aE_aI"] for r in ID["struct"]["EI"].values()]
    phrase(rf"between {min(cs):.2f} and {max(cs):.2f}, with {sum(x > 0.85 for x in cs)} of the {len(cs)} above 0.85",
           "sup")

    # ---------------------------------------------------------------- references to the supplement
    tabs = re.findall(r"\\label\{(tab:s_\w+)\}", sup_raw)
    figs = re.findall(r"\\label\{(fig:\w+)\}", sup_raw)
    refs = [("Table~S1", "tab:s_emp", tabs), ("Table~S2", "tab:s_persons", tabs), ("Table~S3", "tab:s_logtiter", tabs),
            ("Table~S4", "tab:s_gcmp", tabs), ("Table~S5", "tab:s_robust", tabs), ("Table~S6", "tab:s_sym", tabs),
            ("Table~S7", "tab:s_diag", tabs), ("Table~S8", "tab:s_struct", tabs), ("Table~S9", "tab:s_verdicts", tabs),
            ("Table~S10", "tab:s_sens", tabs), ("Table~S11", "tab:s_cold", tabs), ("Figs.~S1 and S2", "fig:digit_a", figs),
            ("Figs.~S3 and S4", "fig:prof_a", figs), ("Fig.~S5", "fig:cold", figs)]
    for ref, label, order in refs:
        want = int(re.search(r"S(\d+)", ref).group(1))
        checks.append((f"{ref} points at {label}", "main", label in order and order.index(label) + 1 == want
                       and ref in flat["main"]))

    fails = [c for c in checks if not c[2]]
    for text, doc, _ in fails:
        print(f"  FAIL [{doc}]  {text}")
    print(f"{len(checks) - len(fails)} of {len(checks)} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
