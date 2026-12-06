# checks every number in the tex files against results/*.json
import os, re, sys
import numpy as np
import fit_kinetic as FK
from common import GROUPS, COVID, ALL_GROUPS, J, paired, load_covid
from fit_kinetic import FORMS, NAMES
from fit_drive import CYTO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = list(GROUPS)[:3]
W = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def g3(x):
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


def s3(x):
    return "open" if x is None else g3(float(f"{x:.3g}"))


def pv3(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# a value that rounds to zero is printed without a sign
def nz(x, k):
    t = f"{x:.{k}f}"
    return neg(t.lstrip("-") if float(t) == 0 else t)


# rows of the tables on the timing of the score, the error in the titer and the personal resolution rate
def row_timing(label, r):
    c, d = r["ci"], r["daicc_boot"]["ci"]
    return (rf"{label} & {s3(r['q'])} ({s3(c['q'][0])}, {s3(c['q'][1])}) & {s3(r['gamma'])} "
            rf"({s3(c['gamma'][0])}, {s3(c['gamma'][1])}) & {s3(24 * r['delay'])} & {r['lam']:.2f} & "
            rf"{nz(r['daicc'], 1)} ({nz(d[0], 0)}, {nz(d[1], 0)}) & {r['ssr']:.1f} \\")


def lag_cell(r):
    c = r["ci"]["gamma"]
    dag = r"$^{\dagger}$" if c[1] > 99.9 or c[0] < 0.01001 else ""
    return f"{s3(24 * r['delay'])} ({s3(24 / c[1])}, {s3(24 / c[0])}){dag}"


def daicc_cell(r):
    d = r["daicc_boot"]["ci"]
    return f"{nz(r['daicc'], 1)} ({nz(d[0], 0)}, {nz(d[1], 0)})"


# the eight assumptions about the time of the wash and what a rating covers
def scenarios(RB):
    G = list(GROUPS)
    main = {g: RB["inclusion"][g]["shed >= 2 d"] for g in G}
    return ([("At the rating", "0", main)]
            + [("At the rating", h, {g: RB["offset"][g][h] for g in G}) for h in ("6", "9")]
            + [("24~h mean", h, {g: RB["recall"][g][h] for g in G}) for h in ("0", "6", "9", "12", "18")])


def timing_rows(RB):
    G, sc = list(GROUPS), scenarios(RB)
    lag = [f"{a} & {h} & " + " & ".join(lag_cell(m[g]) for g in G) + r" \\" for a, h, m in sc]
    dif = [f"{a} & {h} & " + " & ".join(daicc_cell(m[g]) for g in G) + r" \\" for a, h, m in sc]
    sup = {g: [row_timing(f"{'at the rating' if k < 3 else '24~h mean'} & {h}", m[g]) for k, (_, h, m) in enumerate(sc)]
           for g in G}
    return lag, dif, sup


RHOS = ("1", "0.75", "0.5", "0.25", "0")


def rows_noise(NZ, P, groups):
    rows = ["Weight from the data & " + " & ".join(f"{P[g]['shrunk']['lam']:.2f}" for g in groups) + r" \\",
            "Weight on the grid & " + " & ".join(f"{NZ[g]['observed_grid']:.1f}" for g in groups) + r" \\",
            r"$s$ ($\log_{10}$) & " + " & ".join(f"{NZ[g]['sd']:.2f}" for g in groups) + r" \\",
            "Quantified viral loads & " + " & ".join(str(NZ[g]["cells"]) for g in groups) + r" \\"]
    med, frac = [], []
    for k in RHOS:
        v = [NZ[g]["rho"][k] for g in groups]
        med.append(rf"$\rho={k}$ & " + " & ".join(f"{x['lam'][1]:.1f} ({x['lam'][0]:.1f}, {x['lam'][2]:.1f})" for x in v)
                   + r" \\")
        frac.append(rf"$\rho={k}$ & " + " & ".join(f"{x['at_or_below']:.3f}" for x in v) + r" \\")
    return rows, med, frac


def rows_readings(RD, groups):
    rows = []
    for g in groups:
        for h in ("0", "6", "9"):
            r = RD[g][h]
            rows.append(rf"{g if h == '0' else ''} & {h} & {nz(r['daicc'], 1)} ({nz(r['ci'][0], 1)}, {nz(r['ci'][1], 1)}) & "
                        rf"{r['r2_own']:.3f} & {r['r2_permuted']:.3f} & {r['p']:.4f} \\")
    return rows


def row_gvar(kind, v):
    dq = [24 * x for x in v["delay_quartiles"]]
    dag = r"$^{\dagger}$" if v["omega_gamma"] > 1.995 else ""
    return (rf"{kind} & {s3(v['q'])} & {s3(v['gamma'])} & {v['omega_gamma']:.2f}{dag} & {s3(dq[1])} ({s3(dq[0])}, "
            rf"{s3(dq[2])}) & {v['lr']:.1f} & {pv3(v['p'])} \\")


# verdict of a profile for another threshold
def verdict(pr, key):
    inside = np.where(np.array(pr["ssr"]) <= pr[key])[0]
    lo, hi = inside[0] > 0, inside[-1] < len(pr["ssr"]) - 1
    return "identifiable" if lo and hi else ("one-sided" if lo or hi else "unbounded")


def main():
    flat = {"main": " ".join(open(os.path.join(ROOT, "main.tex")).read().split()),
            "sup": " ".join(open(os.path.join(ROOT, "supplement.tex")).read().split())}
    sup_raw = open(os.path.join(ROOT, "supplement.tex")).read()
    E, D, K, ID, RB = (J("fit_empirical.json"), J("fit_drive.json"), J("fit_kinetic.json"),
                       J("identifiability.json"), J("robustness.json"))
    B, MX, FS = J("benchmarks.json"), J("fit_mixed.json"), J("forms_summary.json")
    checks = []

    def phrase(text, doc="main"):
        checks.append((text, doc, " ".join(text.split()) in flat[doc]))

    def true(label, condition):
        checks.append((label, "results", bool(condition)))

    pct = []
    for g in ALL_GROUPS:
        _, _, logv, s = paired(g)
        pct.append(100 * np.mean(s[logv <= 0] > 0))
        phrase(f"& {E[g]['N']} & {E[g]['n']} &")
    phrase(rf"between {min(pct):.0f}\% and {max(pct):.0f}\% of the days")
    phrase(rf"symptoms on {pct[1]:.0f}\% of such days")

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
        phrase(" & ".join(f"{g3(sh[k])} {ci(cc[k])}" for k in ("a", "logb", "q")), "sup")
    for k in F[g1]:
        phrase(" & ".join(cell(d(g, k)) for g in ALL_GROUPS) + r" \\")
    for k in ("personal constant", "shared", "a_i", "power, a_i"):
        phrase(" & ".join(neg(f"{F[g][k]['r2']:.2f}") for g in ALL_GROUPS) + r" \\")

    # model with memory
    P = D["power"]
    pm = lambda g: P[g]["memory"]
    cg = lambda g: P[g]["ci"]["gamma"]
    cq = lambda g: P[g]["ci"]["q"]
    sci = lambda v, f=g3, dag="": r"{\scriptsize (" + f(v[0]) + ", " + f(v[1]) + ")" + dag + "}"
    f1, f2_ = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}")
    dg = r"$^{\dagger}$"
    phrase(rf"data from {sum(E[g]['N'] for g in ALL_GROUPS)} volunteers")
    da = [P[g]["daicc"] for g in GROUPS]
    phrase(rf"between {min(da):.0f} and {max(da):.0f} for the rhinovirus and influenza groups and "
           rf"{P[COVID]['daicc']:.1f} for SARS-CoV-2")
    for g in ALL_GROUPS:
        p, c, m = P[g], P[g]["ci"], pm(g)
        eq = dg if c["q"][0] <= 0.01001 else ""
        eg = dg if c["gamma"][0] <= 0.01001 or c["gamma"][1] >= 99.9 else ""
        phrase(f"{g} & {g3(m['q'])} & {g3(m['gamma'])} & {m['r']:.2f} & {g3(24 * m['delay'])} & "
               f"{p['static']['r2']:.2f} & {m['r2']:.2f} & {neg(f1(p['daicc']))} & {neg(f1(p['daicc_r0']))}")
        phrase(f"& {sci(c['q'], g3, eq)} & {sci(c['gamma'], g3, eg)} & {sci(c['r'], f2_)} & "
               f"{sci([24 / c['gamma'][1], 24 / c['gamma'][0]], g3, eg)}")
    sim = {g: B["groups"][g]["simulations"] for g in ALL_GROUPS}
    phrase(rf"never preferred by more than {max(s['static']['daicc_max'] for s in sim.values()):.1f} \aicc{{}} units")
    true("simulated data without memory never reach the observed preference",
         all(sim[g]["static"]["daicc_max"] < P[g]["daicc"] for g in ALL_GROUPS))
    true("q and gamma are recovered from data simulated with memory",
         all(s["memory"][k][0] < s["truth"][k] < s["memory"][k][2] for s in sim.values() for k in ("q", "gamma")))
    rr = [pm(g)["r"] for g in RV]
    phrase(rf"is between {min(rr):.2f} and {max(rr):.2f}, which is closer")
    r0 = [P[g]["daicc_r0"] for g in RV]
    phrase(rf"by between {min(r0):.0f} and {max(r0):.0f} in these groups and by {P[COVID]['daicc_r0']:.1f} for SARS-CoV-2")
    true("r = 0 is preferred only for H1N1", [g for g in ALL_GROUPS if P[g]["daicc_r0"] < 0] == [g4])
    cu = B["culture"]
    phrase(rf"({cu[g1]['r_positive']:.2f} and {cu[g1]['r_negative']:.2f} for RV39, and {cu[g2]['r_positive']:.2f} "
           rf"for both in RV-Hanks), and allowing the two levels to differ raised the \aicc{{}} by "
           rf"{-cu[g1]['daicc']:.1f} and {-cu[g2]['daicc']:.1f}")
    true("culture levels equal for RV-Hanks", abs(cu[g2]["r_positive"] - cu[g2]["r_negative"]) < 0.005)
    npos = sum(c["n_positive"] for c in cu.values())
    nall = sum(c["n_positive"] + c["n_negative"] for c in cu.values())
    phrase(rf"from {npos} of the {nall} washes with a titer of 0")
    pcs = [F[g]["personal constant"]["aicc"] - P[g]["static"]["aicc"] for g in ALL_GROUPS if g != g4]
    phrase(rf"in every group except H1N1, by between {min(pcs):.0f} and {max(pcs):.0f}")
    true("static model is not better than the personal constant for H1N1",
         F[g4]["personal constant"]["aicc"] < P[g4]["static"]["aicc"])
    phrase(rf"{g3(pm(g1)['q'])} (95\% confidence interval (CI) {g3(cq(g1)[0])}, {g3(cq(g1)[1])}) for RV39 in PCS1, {g3(pm(g2)['q'])} "
           rf"({g3(cq(g2)[0])}, {g3(cq(g2)[1])}) for RV-Hanks and {g3(pm(g3_)['q'])} ({g3(cq(g3_)[0])}, "
           rf"{g3(cq(g3_)[1])}) for RV39 in PCS3")
    ten = [10 ** pm(g)["q"] for g in RV]
    phrase(rf"factor of only {min(ten):.1f} to {max(ten):.1f}")
    phrase(rf"The estimate is {g3(pm(g4)['q'])}, the confidence interval extends from the lower bound of the search "
           rf"to {g3(cq(g4)[1])}, and the exponent was at the lower bound in {100 * P[g4]['at_edge']['q']:.0f}\%")
    phrase(rf"{pm(g1)['gamma']:.2f}~day$^{{-1}}$ (95\% CI {g3(cg(g1)[0])}, {g3(cg(g1)[1])}) for RV39 and "
           rf"{pm(g2)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g2)[0])}, {g3(cg(g2)[1])}) for RV-Hanks")
    C = D["gamma_comparisons"]
    k12, k13 = C[f"{g1} | {g2}"], C[f"{g1} | {g3_}"]
    phrase(rf"($P={k12['p']:.2f}$), which correspond to mean lags of {24 * pm(g1)['delay']:.1f} and "
           rf"{24 * pm(g2)['delay']:.1f}~h")
    phrase(rf"{pm(g3_)['gamma']:.2f}~day$^{{-1}}$ ({g3(cg(g3_)[0])}, {g3(cg(g3_)[1])}), which corresponds to a mean "
           rf"lag of {24 * pm(g3_)['delay']:.0f}~h")
    phrase(rf"is {k13['ratio']['median']:.2f} (95\% CI {k13['ratio']['ci'][0]:.2f}, {k13['ratio']['ci'][1]:.2f}; "
           rf"$P<0.002$)")
    true("bootstrap p below 0.002 for the two rv39 studies, 1000 replicates each", k13["p"] < 0.002)
    phrase("we report values below 0.002 as $P<0.002$")
    true("RV39 comparison survives a Bonferroni correction for ten comparisons", 10 * k13["p"] < 0.05 and len(C) == 10)
    phrase(rf"{g3(pm(g4)['gamma'])}~day$^{{-1}}$, which corresponds to a mean lag of {pm(g4)['delay']:.1f}~days")
    phrase(rf"wide ({cg(g4)[0]:.2f}, {cg(g4)[1]:.2f})")
    phrase(rf"{g3(pm(COVID)['gamma'])}~day$^{{-1}}$, a mean lag of {24 * pm(COVID)['delay']:.0f}~h")
    phrase(rf"from {g3(cg(COVID)[0])}~day$^{{-1}}$ to the upper bound")
    phrase(rf"at the upper bound in {100 * P[COVID]['at_edge']['gamma']:.0f}\% of the bootstrap replicates")
    phrase(rf"lags the viral load by {24 * pm(g1)['delay']:.0f} to {24 * pm(g2)['delay']:.0f}~h in one rhinovirus study "
           rf"and {24 * pm(g3_)['delay']:.0f}~h in another")
    phrase(rf"The mean lag for rhinovirus was {24 * pm(g1)['delay']:.0f} to {24 * pm(g2)['delay']:.0f}~h in one study "
           rf"and {24 * pm(g3_)['delay']:.0f}~h in another")
    qa = [pm(g)["q"] for g in RV] + [P[g]["shrunk"]["q"] for g in RV]
    phrase("with an exponent of 0.2 to 0.4 for rhinovirus")
    true("abstract: exponent 0.2 to 0.4", 0.15 < min(qa) and max(qa) < 0.45)

    # input between samples
    lin = {g: pm(g)["ssr"] for g in ALL_GROUPS}
    nx, pv = RB["next"], RB["previous"]
    up = [100 * (nx[g]["ssr"] / lin[g] - 1) for g in GROUPS]
    phrase(rf"higher by {min(up):.0f}\% to {max(up):.0f}\% and the mean lag was {24 * nx[g1]['delay']:.0f}, "
           rf"{24 * nx[g2]['delay']:.0f} and {24 * nx[g3_]['delay']:.0f}~h")
    true("linear interpolation has the lowest ssr in the four cold groups",
         all(lin[g] < min(nx[g]["ssr"], pv[g]["ssr"]) for g in GROUPS))
    dn = [nx[g]["daicc"] for g in GROUPS]
    phrase(rf"by between {min(dn):.0f} and {max(dn):.0f} \aicc{{}} units in the four groups")
    true("rate at its upper bound with the sample held forward, rhinovirus", all(pv[g]["gamma"] > 40 for g in RV))
    pu = [100 * (pv[g]["ssr"] / lin[g] - 1) for g in RV]
    phrase(rf"by {pu[0]:.0f}\% and {pu[1]:.0f}\% in the two PCS1 groups and by {pu[2]:.0f}\% in PCS3")
    phrase(rf"It was {k13['ratio']['median']:.2f} with linear interpolation and "
           rf"{nx[g3_]['gamma'] / nx[g1]['gamma']:.2f} with each sample held")
    true("PCS3 delay about twice PCS1 in every version with a delay",
         all(RB[k][g3_]["gamma"] / RB[k][g1]["gamma"] < 0.6 for k in ("unadjusted", "step", "next"))
         and P[g3_]["shrunk"]["gamma"] / P[g1]["shrunk"]["gamma"] < 0.6)

    # transfer between the two rv39 studies
    t13, t31 = B["transfer"][f"{g1} -> {g3_}"], B["transfer"][f"{g3_} -> {g1}"]
    phrase(rf"$R^2={t13['memory']['r2']:.3f}$, compared to {t13['r2_own']:.3f} with the parameters estimated from PCS3 "
           rf"itself and to {P[g3_]['static']['r2']:.3f} for the model without memory fit to PCS3")
    phrase(rf"$R^2={t31['memory']['r2']:.3f}$, compared to {t31['r2_own']:.3f} with the parameters estimated from PCS1")
    phrase(rf"$R^2={t13['shrunk']['r2']:.3f}$ for PCS3 using the PCS1 parameters ({t13['shrunk']['r2_own']:.3f} with "
           rf"its own) and $R^2={t31['shrunk']['r2']:.3f}$ for PCS1 using the PCS3 parameters "
           rf"({t31['shrunk']['r2_own']:.3f} with its own)")
    tc13, tc31 = t13["time course"], t31["time course"]
    phrase(rf"describes the PCS3 data with $R^2={tc13['r2']:.3f}$, and that estimated from PCS3 describes the PCS1 data "
           rf"with $R^2={tc31['r2']:.3f}$")
    true("the common time course carries over less well than the model with memory",
         tc13["r2"] < t13["memory"]["r2"] and tc31["r2"] < t31["memory"]["r2"])

    # bootstrap interval of the aicc difference, logarithmic input
    db = [P[g]["daicc_boot"]["no memory - own"]["ci"] for g in ALL_GROUPS]
    phrase(rf"was {db[0][0]:.0f} to {db[0][1]:.0f} for RV39 (PCS1), {db[1][0]:.0f} to {db[1][1]:.0f} for RV-Hanks, "
           rf"{db[2][0]:.0f} to {db[2][1]:.0f} for RV39 (PCS3) and {db[3][0]:.0f} to {db[3][1]:.0f} for H1N1, and for "
           rf"SARS-CoV-2 it included zero (${db[4][0]:.0f}$ to {db[4][1]:.0f})")
    true("interval of the memory difference excludes zero in the four cold groups only",
         all(v[0] > 0 for v in db[:4]) and db[4][0] < 0)
    bmg = lambda g, k: B["groups"][g]["models"][k]["aicc"] - pm(g)["aicc"]
    l0, l1 = ([bmg(g, k) for g in ALL_GROUPS] for k in ("log input", "log input, free level"))
    phrase(rf"\aicc{{}} was higher than that of the power by {l0[0]:.0f}, {l0[1]:.0f} and {l0[2]:.0f} in the three "
           "rhinovirus groups")
    phrase(rf"power by {l1[0]:.1f}, {l1[1]:.1f} and {l1[2]:.1f} in the rhinovirus groups and by {l1[4]:.1f} for "
           rf"SARS-CoV-2, and it was lower by {-l1[3]:.1f} for H1N1")

    # random effects
    ga, nb_ = (lambda g: MX[g]["gaussian"]), (lambda g: MX[g]["negative binomial"])
    gv = lambda kind, g: kind(g)["gamma_varies"]
    phrase("(likelihood ratio statistics of {:.1f}, {:.1f} and {:.1f}; $P<0.001$)".format(*(gv(ga, g)["lr"] for g in RV)))
    phrase(rf"({gv(nb_, g1)['lr']:.1f} and {gv(nb_, g3_)['lr']:.1f}; $P<0.001$) but not for RV-Hanks "
           rf"({gv(nb_, g2)['lr']:.1f}; $P={gv(nb_, g2)['p']:.2f}$; Table~S22)")
    true("p below 0.001 where stated", all(gv(ga, g)["p"] < 0.001 for g in RV)
         and gv(nb_, g1)["p"] < 0.001 and gv(nb_, g3_)["p"] < 0.001)
    om = [gv(k, g)["omega_gamma"] for k in (ga, nb_) for g in RV]
    phrase(rf"$\ln\gamma_i$ was between {min(om):.2f} and {max(om):.2f}")
    true("a factor of two to three", 1.95 < np.exp(min(om)) < 2.1 and 2.9 < np.exp(max(om)) < 3.3)
    gm = [gv(ga, g)["gamma"] for g in RV]
    phrase(rf"were {g3(gm[0])}, {g3(gm[1])} and {g3(gm[2])}~day$^{{-1}}$ with normal errors, which correspond to "
           rf"lags of {24 / gm[0]:.1f}, {24 / gm[1]:.1f} and {24 / gm[2]:.0f}~h for the median volunteer")
    qv = [gv(k, g)["q"] for k in (ga, nb_) for g in RV]
    phrase(rf"the exponents were between {min(qv):.2f} and {max(qv):.2f}")
    true("lag longer in pcs3 with a personal rate", all(gv(k, g3_)["gamma"] < min(gv(k, g1)["gamma"], gv(k, g2)["gamma"])
                                                        for k in (ga, nb_)))
    for g in ALL_GROUPS:
        for k, name in ((ga, "normal"), (nb_, "neg.\\ binomial")):
            phrase(row_gvar(name, gv(k, g)), "sup")
    sup_ = lambda text: phrase(text, "sup")
    sup_(rf"$\ln\gamma_i$ is between {min(om):.2f} and {max(om):.2f}")
    ml = [24 / gv(k, g)["gamma"] for k in (ga, nb_) for g in (g1, g2)]
    sup_(rf"lag is {s3(min(ml))} to {s3(max(ml))}~h in the two PCS1 groups and {s3(24 / gv(ga, g3_)['gamma'])} and "
         rf"{s3(24 / gv(nb_, g3_)['gamma'])}~h for RV39")
    sup_(rf"The exponent is between {s3(min(qv))} and {s3(max(qv))}")
    sup_(rf"the statistic is {gv(nb_, COVID)['lr']:.1f} and the median lag is {s3(24 / gv(nb_, COVID)['gamma'])}~h")
    true("h1n1 with normal errors at the bound of the search", gv(ga, g4)["omega_gamma"] > 1.995)
    for kind, word in ((ga, "the estimates of $q$ are"), (nb_, "they are")):
        phrase(rf"{word} {g3(kind(g1)['memory']['q'])}, {g3(kind(g2)['memory']['q'])} and "
               rf"{g3(kind(g3_)['memory']['q'])}")
        phrase(rf"{g3(kind(g1)['memory']['gamma'])}, {g3(kind(g2)['memory']['gamma'])} and "
               rf"{g3(kind(g3_)['memory']['gamma'])}~day$^{{-1}}$")
    lr = [k(g)["lr_memory"] for k in (ga, nb_) for g in RV]
    phrase(rf"is between {min(lr):.1f} and {max(lr):.1f} in these fits")
    d1 = [24 / k(g1)["memory"]["gamma"] for k in (ga, nb_)]
    d3 = [24 / k(g3_)["memory"]["gamma"] for k in (ga, nb_)]
    phrase(rf"about {min(d1):.0f} to {max(d1):.0f}~h in PCS1 and {min(d3):.0f} to {max(d3):.0f}~h in PCS3")
    phrase(rf"(likelihood ratio statistics of {ga(g4)['lr_memory']:.1f} and {nb_(g4)['lr_memory']:.1f}), but the mean "
           rf"lag is {24 / ga(g4)['memory']['gamma']:.0f}~h with normal errors and "
           rf"{24 / nb_(g4)['memory']['gamma']:.0f}~h with the negative binomial")
    phrase(rf"supported with normal errors ({ga(COVID)['lr_memory']:.1f}) but not")
    true("no memory for SARS-CoV-2 with the negative binomial", nb_(COVID)["lr_memory"] < 2.71
         and nb_(COVID)["memory"]["gamma"] > 99)
    phrase(rf"changed from {24 / ga(g4)['memory']['gamma']:.0f}~h to {24 / nb_(g4)['memory']['gamma']:.0f}~h")

    # reference models
    a0 = {g: pm(g)["aicc"] for g in ALL_GROUPS}
    bm = lambda g, k: B["groups"][g]["models"][k]["aicc"] - a0[g]
    own = lambda g, k: P[g][k]["aicc"] - a0[g]
    rows = [("Constant for each volunteer", "$N$", lambda g: bm(g, "personal constant")),
            ("Constant input, with memory", "$N+1$", lambda g: bm(g, "constant input")),
            ("Viral load of the previous day", "$N+2$", lambda g: bm(g, "one-day lag")),
            ("Without memory", "$N+2$", lambda g: own(g, "static")),
            ("With memory, $r=0$", "$N+2$", lambda g: own(g, "memory_r0")),
            ("Logarithmic input above the limit", "$N+1$", lambda g: bm(g, "log input")),
            ("Logarithmic input, free level", "$N+3$", lambda g: bm(g, "log input, free level")),
            ("Common time course", "$N+J-1$", lambda g: own(g, "template")),
            (r"Group-mean input ($\lambda=0$)", "$N+3$", lambda g: own(g, "mean_drive")),
            (r"Shrunken input, Eq.~\eqref{eq:shrunk}", "$N+4$", lambda g: own(g, "shrunk"))]
    low = {g: min(min(f(g) for _, _, f in rows), 0.0) for g in ALL_GROUPS}
    for name, kk, f in rows:
        cells = [(r"\textbf{" + neg(f1(f(g))) + "}") if abs(f(g) - low[g]) < 1e-9 else neg(f1(f(g))) for g in ALL_GROUPS]
        phrase(name + " & " + kk + " & " + " & ".join(cells) + r" \\")
    pc_, ci_, lag_ = ([bm(g, k) for g in ALL_GROUPS] for k in ("personal constant", "constant input", "one-day lag"))
    phrase(rf"by between {min(pc_):.0f} and {max(pc_):.0f}. A constant input")
    phrase(rf"is higher by between {min(ci_):.0f} and {max(ci_):.0f}, so")
    phrase(rf"higher by {lag_[0]:.0f} and {lag_[1]:.0f} for the two PCS1 groups and by {lag_[3]:.0f} for H1N1")
    phrase(rf"higher by only {lag_[2]:.1f} and {lag_[4]:.1f}")
    tp = [own(g, "template") for g in ALL_GROUPS]
    phrase(rf"(by {-tp[0]:.1f} and {-tp[4]:.1f}), a similar \aicc{{}} for RV39 (PCS3) (higher by {tp[2]:.1f}), and a "
           rf"higher \aicc{{}} for RV-Hanks and H1N1 (by {tp[1]:.1f} and {tp[3]:.1f})")
    pe = {g: B["groups"][g]["permutation"] for g in ALL_GROUPS}
    nge = lambda g: round(pe[g]["p"] * (pe[g]["nperm"] + 1)) - 1
    true("no permutation as good as the data for rv39, four for rv-hanks", (nge(g1), nge(g2), nge(g3_)) == (0, 4, 0))
    phrase(rf"in all {pe[g1]['nperm']} permutations for RV39 in both PCS1 and PCS3 ($P={pe[g1]['p']:.4f}$) and in all "
           rf"but {nge(g2)} for RV-Hanks ($P={pe[g2]['p']:.3f}$")
    phrase(rf"from {pe[g1]['r2_own']:.2f} to a median of {pe[g1]['r2_permuted']:.2f} for RV39 (PCS1), from "
           rf"{pe[g2]['r2_own']:.2f} to {pe[g2]['r2_permuted']:.2f} for RV-Hanks, and from {pe[g3_]['r2_own']:.2f} to "
           rf"{pe[g3_]['r2_permuted']:.2f} for RV39 (PCS3)")
    phrase(rf"($P={pe[g4]['p']:.3f}$ and $P={pe[COVID]['p']:.2f}$)")
    pf = lambda p: f"{p:.4f}" if p < 0.0005 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")
    phrase("Permutation test, $P$ & & " + " & ".join(pf(pe[g]["p"]) for g in ALL_GROUPS))
    sk = [own(g, "shrunk") for g in ALL_GROUPS]
    phrase(rf"the model with memory by {-sk[0]:.1f}, {-sk[1]:.1f} and {-sk[2]:.1f}, and lower than the common time "
           rf"course by {tp[0] - sk[0]:.1f}, {tp[1] - sk[1]:.1f} and {tp[2] - sk[2]:.1f}")
    true("shrunken input has the lowest aicc for the three rhinovirus groups",
         all(abs(sk[i] - low[g]) < 1e-9 for i, g in enumerate(RV)))
    lam, cl = (lambda g: P[g]["shrunk"]["lam"]), (lambda g: P[g]["ci"]["lam"])
    phrase(rf"is {lam(g1):.2f} (95\% CI {cl(g1)[0]:.2f}, {cl(g1)[1]:.2f}) for RV39 (PCS1), {lam(g2):.2f} "
           rf"({cl(g2)[0]:.2f}, {cl(g2)[1]:.2f}) for RV-Hanks and {lam(g3_):.2f} ({cl(g3_)[0]:.2f}, {cl(g3_)[1]:.2f}) "
           rf"for RV39 (PCS3)")
    phrase(r"Weight $\lambda$ & & " + " & ".join(f"{lam(g):.2f}" for g in ALL_GROUPS))
    phrase(" & & " + " & ".join(sci(cl(g), f2_) for g in ALL_GROUPS))
    ml = [k(g)["shrunk"]["lam"] for k in (ga, nb_) for g in RV]
    phrase(rf"the estimates are between {min(ml):.2f} and {max(ml):.2f}")
    true("profile intervals of the weight exclude 0 and 1, rhinovirus",
         all(0 < k(g)["shrunk"]["lam_ci"][0] and k(g)["shrunk"]["lam_ci"][1] < 1 for k in (ga, nb_) for g in RV))
    phrase(rf"weight of {min(lam(g) for g in RV):.1f} to {max(lam(g) for g in RV):.1f}")
    qs_, ds_ = [P[g]["shrunk"]["q"] for g in RV], [24 * P[g]["shrunk"]["delay"] for g in RV]
    phrase(rf"between {min(qs_):.2f} and {max(qs_):.2f}, and the mean lag is shorter, {ds_[0]:.1f} and {ds_[1]:.1f}~h "
           rf"for the PCS1 groups and {ds_[2]:.0f}~h for RV39 (PCS3)")
    true("weight for H1N1 is 1 by least squares and at least 0.91 with random effects",
         lam(g4) > 0.999 and min(k(g4)["shrunk"]["lam"] for k in (ga, nb_)) >= 0.905)
    phrase(rf"not determined ({lam(COVID):.2f}; 95\% CI {cl(COVID)[0]:.2f}, {cl(COVID)[1]:.2f})")

    # cytokines
    lab = {"virus": "Viral titer", "il6": "IL-6", "il8": "IL-8", "il1b": r"IL-1$\beta$", "tnfa": r"TNF-$\alpha$",
           "ifna": r"IFN-$\alpha$"}
    r3, rh = D["signals"][g3_], D["signals"][g4]
    phrase(rf"to the {r3['N']} volunteers of the RV39 (PCS3) group and the {rh['N']} volunteers of the H1N1 group")
    rel = {}
    for g, s in D["signals"].items():
        f = {k.split(",")[0]: v for k, v in s["fits"].items() if k.endswith("power")}
        bo = min(v[kind]["own"]["aicc"] for v in s["fits"].values() for kind in ("memory", "static"))
        true(f"virus with memory is the best own input, {g}", abs(f["virus"]["memory"]["own"]["aicc"] - bo) < 1e-9)
        rel[g] = {k: (v["memory"]["own"]["aicc"] - bo, v["static"]["own"]["aicc"] - bo,
                      v["memory"]["shrunk"]["aicc"] - bo, v["memory"]["shrunk"]) for k, v in f.items()}
        for k, (mo, so, ms, sh) in rel[g].items():
            phrase(f"& {lab[k]} & {cell(mo)} & {so:.1f} & {neg(f1(ms))} & {sh['lam']:.2f} ({sh['lam_ci'][0]:.2f}, "
                   f"{sh['lam_ci'][1]:.2f})")
        true(f"IL-6 is the best cytokine, {g}", min((k for k in f if k != "virus"), key=lambda k: rel[g][k][0]) == "il6")
    a3, ah = rel[g3_], rel[g4]
    phrase(rf"IL-6, by {a3['il6'][0]:.1f} for rhinovirus and by {ah['il6'][0]:.1f} for influenza")
    phrase(rf"in all {r3['wins']['own']['virus, power, memory']} bootstrap replicates for rhinovirus and in "
           rf"{rh['wins']['own']['virus, power, memory']} for influenza")
    gap = min(v[1] for k, v in a3.items() if k != "virus") - a3["virus"][1]
    phrase(rf"by at least {gap:.1f}, and it is similar to IL-6 for influenza (lower by "
           rf"{ah['il6'][1] - ah['virus'][1]:.1f})")
    true("virus and TNF within 2 with the shrunken input", abs(a3["virus"][2] - a3["tnfa"][2]) < 2)
    true("weights 0.30 or less for every input, PCS3", max(v[3]["lam"] for v in a3.values()) <= 0.3001)
    true("IFN within 37 of the best shrunken model", a3["ifna"][2] - min(v[2] for v in a3.values()) < 37)
    ws = r3["wins"]["shrunk"]
    phrase(rf"in {ws['virus, power, memory']} of the {r3['nboot']} replicates and TNF-$\alpha$ in "
           rf"{sum(v for k, v in ws.items() if k.startswith('tnfa'))}")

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
    phrase(r"$10^{-7}$ (Table~S12)")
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
               f"{g3(f['tinf_h'])} & {rq[i]:.2f}", "sup")
        phrase(" & ".join(r"{\scriptsize " + x + "}" for x in (lc("beta"), ci(cc["delta"]), lc("p"), lc("V0"),
                                                                ci(cc["R0"]), ci(cc["tinf_h"]))), "sup")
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

    Pr = ID["profile"]
    cnt = Pr["counts"]
    for nm in NAMES + ["c", "k"]:
        n = cnt[nm]
        phrase(f"& {n['identifiable']} & {n['one-sided']} & {n['unbounded']} \\\\", "sup")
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
    phrase(rf"for {neither} of the {len(sym)} participants, neither")
    phrase(rf"alone are excluded for {W[sum(e['excludes_E_only'] for e in es)]} participants and productively infected "
           rf"cells alone for {W[sum(e['excludes_I_only'] for e in es)]}, including {W[both]} participant")
    for form, rows in ID["struct"].items():
        true(f"sensitivity matrix has full rank, {form}", all(r["rank"] == r["ncol"] for r in rows.values()))
        true(f"control loses exactly one rank, {form}",
             all(r["control"]["rank"] == r["control"]["ncol"] - 1 for r in rows.values()))

    phrase(rf"at most {100 * max(r2s):.0f}\%")
    phrase(rf"explained {100 * min(r2c):.0f}\% to {100 * max(r2c):.0f}\% of the variation")
    phrase(rf"median of {np.median(arr('delta')):.1f}~day$^{{-1}}$")
    phrase(rf"from {g3(arr('R0').min())} to {g3(arr('R0').max())} with a median of {np.median(arr('R0')):.0f}")

    # further numbers in the kinetic sections
    at10 = np.mean(np.abs(np.array(Cv["10"]["draws"])[:, 3] - lo) < 1e-4)
    phrase(rf"is uncertain (95\% CI {g3(Cv['10']['ci']['R0'][0])}, {g3(Cv['10']['ci']['R0'][1])}), and the initial "
           rf"viral load of this participant was at its lower bound in {100 * at10:.0f}\%")
    one = [p for p in pids if Pr[p]["delta"]["verdict"] == "one-sided"]
    phrase("lower limit for the other three, who are participants " + ", ".join(one[:-1]) + f" and {one[-1]}")
    phrase(rf"({int(sum(Cv[p]['n_s'] for p in sym))} symptom scores)")
    true("power of the viral load is the best form when one or two participants are left out",
         all(v["best"] == "Vq" for v in FS["leave_one_out"].values()) and FS["leave_two_out"]["changed"] == [])
    w917 = FS["sum_daicc_without_9_17"]
    true("without 9 and 17 the form a_I I has the lowest summed aicc", min(w917, key=w917.get) == "I")
    phrase(rf"was higher by {w917['Vq']:.1f}. For participants {FS['constant_wins'][0]} and {FS['constant_wins'][1]}")
    qsh = M["Vq, shared"]["q"]
    inq = sum(Cv[p]["ci"]["q_Vq"][0] <= qsh <= Cv[p]["ci"]["q_Vq"][1] for p in sym)
    phrase(rf"shared estimate of {g3(qsh)} for {inq} of the {len(sym)} participants")
    six = NAMES + ["c", "k"]
    changed = [(p, nm) for p in pids for nm in six if verdict(Pr[p][nm], "thr_F") != Pr[p][nm]["verdict"]]
    idF = lambda nm: sum(verdict(Pr[p][nm], "thr_F") == "identifiable" for p in pids)
    true("the chi-square verdicts are reproduced from the stored profiles",
         all(verdict(Pr[p][nm], "thr_chi2") == Pr[p][nm]["verdict"] for p in pids for nm in six))
    phrase(rf"{len(changed)} of these {len(pids) * len(six)} classifications changed, and the death rate was "
           rf"identifiable for {idF('delta')} participants and the initial viral load for {idF('V0')}")
    v = load_covid()
    v = v[(v.series == "nose_pcr") & (v.value >= 2.87)].copy()
    v["sday"] = np.floor(v.t + 1.0 / 3.0 + 1e-9)
    pair = v.groupby(["participant", "sday"]).value.agg(["count", "min", "max"])
    pair = pair[pair["count"] == 2]
    phrase(rf"differed by a median of {np.median(pair['max'] - pair['min']):.2f}~$\log_{{10}}$ copies per mL")

    # supplement: tables s1 to s15 and the numbers quoted around them
    sup = lambda text: phrase(text, "sup")
    r3 = lambda x: "open" if x is None else g3(float(f"{x:.3g}"))
    o2 = lambda x: "open" if x is None else f"{x:.2f}"
    e3 = lambda x, c, f=r3: f"{f(x)} ({f(c[0])}, {f(c[1])})"
    dl = lambda c: [None if c[1] is None else 24 / c[1], None if c[0] is None else 24 / c[0]]
    m1 = lambda x: neg(f1(x))

    # s1, extraction
    X = J("check_extraction.json")["stats"]
    for k, s in X.items():
        f = (lambda x: f"{x:.0f}") if "(h)" in k else f2_
        sup("& {} & {} ({}, {}) & {} ({}, {}) \\\\".format(s["n"], *map(f, s["extracted"]), *map(f, s["reported"])))
    true("extracted times equal the reported ones and the peaks agree to 0.01",
         all(max(abs(a - b) for a, b in zip(s["extracted"], s["reported"])) < (1e-9 if "(h)" in k else 0.01)
             for k, s in X.items()))
    cal = np.genfromtxt(os.path.join(ROOT, "data", "killingley", "calibration.csv"), delimiter=",", names=True,
                        dtype=None, encoding=None)
    sup(rf"at most $2\times10^{{-4}}$ in the units of the axis in all {len(cal)} panels, with between "
        rf"{cal['y_labels'].min()} and {cal['y_labels'].max()} tick marks")
    true("calibration: tick residuals below 2e-4, day 0 exact, every vertex on a marker",
         cal["y_residual"].max() <= 2e-4 and cal["day0_tick_error"].max() == 0
         and cal["markers_without_vertex"].sum() == cal["vertices_without_marker"].sum() == 0)
    nv = load_covid().series.value_counts()
    sup(rf"In total, {nv.sum()} values were extracted: {nv['nose_pcr']} for the nose qPCR, {nv['throat_pcr']} for each")
    sup(rf"and {nv['symptom']} for the symptom score")
    true("the other three series have as many values as the throat qPCR",
         nv["throat_culture"] == nv["nose_culture"] == nv["throat_pcr"])

    # s2 to s4, empirical relationship
    for g in ALL_GROUPS:
        a = np.array(F[g]["a_i"]["a"])
        o = np.array(E[g]["peak_offset"])
        lg = [E[g]["lags"][k]["aicc"] - E[g]["lags"]["0"]["aicc"] if k in E[g]["lags"] else None for k in ("1", "2")]
        sup(f"{g} & {r3(F[g]['a_i']['logb'])} & {r3(F[g]['a_i']['q'])} & {r3(np.median(a))} "
            f"({r3(np.percentile(a, 25))}, {r3(np.percentile(a, 75))}) & {r3(F[g]['power, a_i']['q'])} & {m1(lg[0])} & "
            f"{'' if lg[1] is None else m1(lg[1])} & {100 * np.mean(o > 0):.0f} / {100 * np.mean(o == 0):.0f} / "
            f"{100 * np.mean(o < 0):.0f} \\\\")
    a = np.array(F[g1]["a_i"]["a"])
    sup(rf"$a_i$ are {r3(np.percentile(a, 25))} and {r3(np.percentile(a, 75))}, and $a_i$ is zero for {sum(a == 0)} of "
        rf"the {len(a)} volunteers")
    true("h1n1 sigmoid is a step at the smallest quantified titer",
         F[g4]["a_i"]["q"] > 19.99 and abs(F[g4]["a_i"]["logb"] - 0.67) < 0.01 and F[g4]["power, a_i"]["q"] < 0.01001)
    for i, p in enumerate(E[COVID]["persons"]):
        if not np.isfinite(p.get("r2", np.nan)):
            sup(rf"{i + 1} & {p['n']} & \multicolumn{{5}}{{c}}{{no symptoms}}")
            continue
        sup(f"{i + 1} & {p['n']} & {r3(p['a'])} & {r3(p['logb'])} & {r3(p['q'])} & {abs(p['r2']):.2f} & "
            f"{m1(p['daicc'])} \\\\")
    sup(rf"for {sum(p['q'] >= 19.99 for p in per)} of the {len(per)} participants, for whom")
    sup(rf"0 and {E[COVID]['lbmax']:.0f} for $\log_{{10}}b$, 0.1 and 20 for $q$, and {E[COVID]['amax']:.0f} for $a$")
    sup(rf"For {sum(p['daicc'] > -2 for p in per)} of the {len(per)} participants, the fit is not")
    LT = RB["log_titer"]
    for g in ALL_GROUPS:
        sup(f"{g} & " + " & ".join(f"{neg(f2_(r['r2']))} & {r3(r['b'])} & {r3(r['c'])} & {r['daicc_vs_V']:.1f}"
                                 for r in (LT[g]["shared"], LT[g]["a_i"])) + " \\\\")
    sup(rf"$R^2$ is at most {max(LT[g]['shared']['r2'] for g in ALL_GROUPS):.2f}, and $b$ is at its upper bound in "
        rf"{W[sum(LT[g]['shared']['b'] > 29.9 for g in ALL_GROUPS)]} of the five groups")
    true("sigmoid in log titer has a higher aicc in every group, both versions",
         all(LT[g][k]["daicc_vs_V"] > 0 for g in ALL_GROUPS for k in ("shared", "a_i")))

    # s5, resolution rate between groups
    for k, c in C.items():
        a, b = k.split(" | ")
        sup(f"{b} / {a} & {e3(c['ratio']['median'], c['ratio']['ci'])} & "
            f"{'$<$0.002' if c['p'] < 0.002 else format(c['p'], '.3f')} \\\\")
    sup(rf"with a ratio of {r3(k13['ratio']['median'])} and $P<0.002$")
    sup(rf"($P={C[f'{g2} | {g3_}']['p']:.3f}$) and that of H1N1 with RV39 (PCS1) ($P={C[f'{g1} | {g4}']['p']:.3f}$)")
    true("three comparisons of gamma have p below 0.05 and one survives the correction",
         sum(c["p"] < 0.05 for c in C.values()) == 3 and sum(c["p"] < 0.005 for c in C.values()) == 1)

    # s6, shrunken input
    sh, cs = (lambda g: P[g]["shrunk"]), (lambda g: P[g]["ci"])
    for g in ALL_GROUPS:
        s, c = sh(g), cs(g)
        sup(f"{g} & {e3(s['q'], c['q_shrunk'])} & {e3(s['gamma'], c['gamma_shrunk'])} & "
            f"{e3(s['r'], c['r_shrunk'], o2)} & {e3(s['lam'], c['lam'], o2)} & "
            f"{e3(24 / s['gamma'], dl(c['gamma_shrunk']))} & {s['r2']:.2f} \\\\")
    sup(rf"is {sh(g1)['lam']:.2f}, {sh(g2)['lam']:.2f} and {sh(g3_)['lam']:.2f} in the three rhinovirus groups")
    true("lambda interval excludes 1 for the two rv39 groups and 0 for rv-hanks and pcs3",
         [g for g in RV if cs(g)["lam"][1] < 1] == [g1, g3_] and [g for g in RV if cs(g)["lam"][0] > 0] == [g2, g3_])
    sup("({}, {} and {}~h, compared to {}, {} and {}~h)".format(*(r3(24 / sh(g)["gamma"]) for g in RV),
                                                               *(r3(24 * pm(g)["delay"]) for g in RV)))
    true("shrunken input: larger exponent, still below 1, and pcs3 delay the longest",
         all(pm(g)["q"] < sh(g)["q"] and cs(g)["q_shrunk"][1] < 1 for g in RV)
         and sh(g3_)["gamma"] < min(sh(g1)["gamma"], sh(g2)["gamma"]))
    true("r is not determined with the shrunken input", all(cs(g)["r_shrunk"] == [0.0, 1.0] for g in ALL_GROUPS))
    true("h1n1 weight is 1 with an interval from 0 to 1", sh(g4)["lam"] == 1 and cs(g4)["lam"] == [0.0, 1.0])
    sup(rf"the weight is {sh(COVID)['lam']:.2f} with a confidence interval from 0 to {cs(COVID)['lam'][1]:.2f}")

    # s7, simulations
    for g in ALL_GROUPS:
        s = sim[g]
        mm, st, tr = s["memory"], s["static"], s["truth"]
        sup(f"{g} & {r3(tr['gamma'])} & {r3(mm['gamma'][1])} ({r3(mm['gamma'][0])}, {r3(mm['gamma'][2])}) & "
            f"{r3(tr['q'])} & {r3(mm['q'][1])} ({r3(mm['q'][0])}, {r3(mm['q'][2])}) & {m1(st['daicc'][1])} & "
            f"{m1(st['daicc'][2])} & {m1(st['daicc_max'])} & {m1(P[g]['daicc'])} \\\\")
    gb = [100 * (s["memory"]["gamma"][1] / s["truth"]["gamma"] - 1) for s in sim.values()]
    qb = [100 * (1 - s["memory"]["q"][1] / s["truth"]["q"]) for s in sim.values()]
    sup(rf"used by {min(gb):.0f}\% to {max(gb):.0f}\%, the median estimate of $q$ is lower by {min(qb):.0f}\% to "
        rf"{max(qb):.0f}\%")
    sup(rf"percentile is at most {max(s['static']['daicc'][2] for s in sim.values()):.1f}, and the largest value in "
        rf"the 500 data sets of a group is at most {max(s['static']['daicc_max'] for s in sim.values()):.1f}")
    da5 = [P[g]["daicc"] for g in ALL_GROUPS]
    sup(rf"between {min(da5):.1f} and {max(da5):.1f}, are larger than every simulated value")
    true("500 simulations of each kind, median null difference near -3",
         all(s[k]["nsim"] == 500 for s in sim.values() for k in ("memory", "static"))
         and all(-3.5 < s["static"]["daicc"][1] < -2 for s in sim.values()))

    # s8, random effects
    both = [k(g) for g in RV for k in (ga, nb_)]
    for g in ALL_GROUPS:
        for k, word in ((ga, "normal"), (nb_, r"neg.\ binomial")):
            m, s, a = k(g)["memory"], k(g)["shrunk"], k(g)["memory"]["aic"]
            lead = f"{g if k is ga else ''} & {word} &"
            sup(f"{lead} {e3(m['q'], m['q_ci'])} & {e3(m['gamma'], m['gamma_ci'])} & "
                f"{e3(24 / m['gamma'], dl(m['gamma_ci']))} & {e3(s['lam'], s['lam_ci'], o2)} \\\\")
            lrs = m1(k(g)["lr_memory"]) if k(g)["lr_memory"] > 0 else r"0.0$^{\ast}$"
            sup(f"{lead} {lrs} & " + " & ".join(m1(k(g)[x]["aic"] - a)
                                                for x in ("static", "mean_drive", "shrunk", "template")) + " \\\\")
    sup(rf"The statistic was ${nb_(COVID)['lr_memory']:.1f}$ and is given as zero")
    true("quadrature agrees with the brute-force integral to 0.0004",
         max(abs(k(g)["logl_check"] - k(g)["memory"]["logl"]) for g in ALL_GROUPS for k in (ga, nb_)) < 0.00045)
    true("random-effects models have 6 parameters and 7 with the shrunken input",
         all(k(g)["memory"]["K"] == 6 and k(g)["shrunk"]["K"] == 7 for g in ALL_GROUPS for k in (ga, nb_)))
    qm = [m["memory"]["q"] for m in both]
    sup(rf"estimates of $q$ are between {r3(min(qm))} and {r3(max(qm))}")
    d1 = [24 / k(g)["memory"]["gamma"] for g in (g1, g2) for k in (ga, nb_)]
    sup(rf"is between {r3(min(d1))} and {r3(max(d1))}~h in the two PCS1 groups and is "
        rf"{r3(24 / ga(g3_)['memory']['gamma'])} and {r3(24 / nb_(g3_)['memory']['gamma'])}~h for RV39 in PCS3, "
        rf"compared to least-squares estimates of " + ", ".join(r3(24 * pm(g)["delay"]) for g in (g1, g2))
        + rf" and {r3(24 * pm(g3_)['delay'])}~h")
    sup(rf"is between {min(lr):.1f} and {max(lr):.1f}, compared to a value of 2.71")
    sup(rf"load is between {min(ml):.2f} and {max(ml):.2f}, and its confidence interval excludes both 0")
    true("random-effects lambda interval excludes 0 and 1 in the rhinovirus groups",
         all(m["shrunk"]["lam_ci"][0] > 0 and m["shrunk"]["lam_ci"][1] < 1 for m in both))
    gs = [m["memory"]["aic"] - m["shrunk"]["aic"] for m in both]
    sup(rf"by {min(gs):.1f} to {max(gs):.1f} relative to the model with the person's own input")
    true("shrunken input has the lowest aic in the rhinovirus groups, both error models",
         all(m["shrunk"]["aic"] < min(m[x]["aic"] for x in ("memory", "static", "mean_drive", "template"))
             for m in both))
    a = nb_(g1)["memory"]["aic"]
    sup(rf"for which they are lower by {a - nb_(g1)['mean_drive']['aic']:.1f} and {a - nb_(g1)['template']['aic']:.1f}")
    true("group-mean input and common time course are worse elsewhere in the rhinovirus groups",
         all(m[x]["aic"] > m["memory"]["aic"] for m in both if m is not nb_(g1) for x in ("mean_drive", "template")))
    sup(rf"lag is {r3(24 / ga(g4)['memory']['gamma'])}~h with normally distributed errors and "
        rf"{r3(24 / nb_(g4)['memory']['gamma'])}~h with the negative")
    true("h1n1: memory supported with both error models, no lower limit on q",
         all(k(g4)["lr_memory"] > 2.71 and k(g4)["memory"]["q_ci"][0] is None for k in (ga, nb_)))
    gl = nb_(COVID)["memory"]["gamma_ci"][0]
    sup(rf"with a mean lag of {r3(24 / ga(COVID)['memory']['gamma'])}~h. With the negative")
    sup(rf"resolution rate is {r3(gl)}~day$^{{-1}}$, which corresponds to a lag of at most {r3(24 / gl)}~h")

    # s9, choices of the analysis
    inc, un, st0 = RB["inclusion"], RB["unadjusted"], RB["step"]

    def rob(label, r):
        sup(rf"\quad {label} & {r['N']} & {r['n']} & {e3(r['q'], r['ci']['q'])} & {e3(r['gamma'], r['ci']['gamma'])} & "
            rf"{r3(24 * r['delay'])} & {r['lam']:.2f} & {m1(r['daicc'])} & {r['ssr']:.1f} \\")

    for g in ALL_GROUPS:
        if g == COVID:
            rob("all 18 (main)", inc[g]["all 18"])
            rob("untreated 12", inc[g]["untreated 12"])
            rob("daily means as input", inc[g]["daily means"])
            rob("input constant to first swab", st0[g])
        else:
            for n_, word in ((1, "day"), (2, "days (main)"), (3, "days")):
                rob(rf"quantified on $\geq$ {n_} {word}", inc[g][f"shed >= {n_} d"])
            rob("unadjusted score", un[g])
            rob("input constant to day 1", st0[g])
        rob("input held at next sample", RB["next"][g])
        rob("input held at previous sample", pv[g])
    true("main rows of table s9 are the main fits",
         all(abs(inc[g]["shed >= 2 d"]["ssr"] - lin[g]) < 1e-6 for g in GROUPS)
         and abs(inc[COVID]["all 18"]["ssr"] - lin[COVID]) < 1e-6)
    for g, name in zip(RV, ("RV39 (PCS1)", "RV-Hanks", "RV39 (PCS3)")):
        qs, gs = ([r[k] for r in inc[g].values()] for k in ("q", "gamma"))
        sup(rf"between {r3(min(qs))} and {r3(max(qs))} for {name}")
        sup(rf"{r3(min(gs))} and {r3(max(gs))}~day$^{{-1}}$ for {name}")
    true("pcs3 rate below pcs1 for all three inclusion criteria",
         all(inc[g3_][k]["gamma"] < inc[g1][k]["gamma"] for k in inc[g1]))
    u12 = inc[COVID]["untreated 12"]
    sup(rf"it has an exponent of {r3(u12['q'])} and a resolution rate of {r3(u12['gamma'])}~day$^{{-1}}$")
    true("unadjusted score: q and gamma inside the intervals of the main analysis",
         all(P[g]["ci"][k][0] <= un[g][k] <= P[g]["ci"][k][1] for g in GROUPS for k in ("q", "gamma")))
    true("input constant to the first sample: lower rate, higher exponent, worse fit",
         all(st0[g]["gamma"] < pm(g)["gamma"] and st0[g]["q"] > pm(g)["q"] and st0[g]["ssr"] > lin[g]
             for g in ALL_GROUPS))
    sup(rf"{r3(24 * pm(g1)['delay'])} to {r3(24 * pm(g3_)['delay'])}~h in the rhinovirus groups")
    three = lambda g: (lin[g], RB["next"][g]["ssr"], pv[g]["ssr"])
    sup("it is {:.1f}, compared to {:.1f} with the input held at the next sample and {:.1f} with".format(*three(g1)))
    sup("The corresponding values are {:.1f}, {:.1f} and {:.1f} for RV-Hanks, {:.1f}, {:.1f} and {:.1f} for RV39 "
        "(PCS3), and {:.1f}, {:.1f} and {:.1f} for H1N1".format(*three(g2), *three(g3_), *three(g4)))
    sup("differ by about 1\\% ({:.1f}, {:.1f} and {:.1f})".format(*three(COVID)))
    true("sars-cov-2 ssr within 1.5% for the three inputs", max(three(COVID)) / min(three(COVID)) < 1.015)
    sup("to {}, {} and {}~h in the three rhinovirus groups".format(*(r3(24 * RB["next"][g]["delay"]) for g in RV)))
    dn = [RB["next"][g]["daicc"] for g in RV]
    sup(rf"by {min(dn):.1f} to {max(dn):.1f} \aicc{{}} units")
    gp = [pv[g]["gamma"] for g in RV]
    sup(rf"({r3(min(gp))} to {r3(max(gp))}~day$^{{-1}}$")
    true("previous-sample input reduces to the one-day lag model and fits worse, rhinovirus",
         all(abs(pv[g]["ssr"] - B["groups"][g]["models"]["one-day lag"]["ssr"]) < 1e-6 and pv[g]["ssr"] > lin[g]
             and pv[g]["daicc"] < 0 for g in RV))
    sup(rf"is {pm(g3_)['gamma'] / pm(g1)['gamma']:.2f} with linear interpolation and "
        rf"{RB['next'][g3_]['gamma'] / RB['next'][g1]['gamma']:.2f} with the input held at the next sample")
    true("memory preferred in every other row of table s9",
         min([r["daicc"] for k in ("unadjusted", "step", "next") for r in RB[k].values()]
             + [r["daicc"] for g in ALL_GROUPS for r in inc[g].values()] + [pv[g4]["daicc"], pv[COVID]["daicc"]]) > 0)

    # s10, cytokines in both forms
    wsum = lambda w, name: sum(n for k, n in w.items() if k.startswith(name))
    for g, s in D["signals"].items():
        fits = s["fits"]
        bo = fits["virus, power"]["memory"]["own"]["aicc"]
        sup(rf"\textit{{{g}}} ($N={s['N']}$, $n={s['n']}$)")
        for k, f in fits.items():
            name, form = k.split(", ")
            mo, so, ms = f["memory"]["own"], f["static"]["own"], f["memory"]["shrunk"]
            sup(rf"\quad {'virus' if name == 'virus' else lab[name]} & {form} & {m1(mo['aicc'] - bo)} & "
                rf"{m1(so['aicc'] - bo)} & {m1(ms['aicc'] - bo)} & {e3(ms['lam'], ms['lam_ci'], o2)} \\")
        true(f"virus with memory is the best own-input model and il-6 the best cytokine in both forms, {g}",
             bo == min(f[x]["own"]["aicc"] for f in fits.values() for x in ("memory", "static"))
             and all(min((k for k in fits if k.endswith(form) and "virus" not in k),
                         key=lambda k: fits[k]["memory"]["own"]["aicc"]).startswith("il6")
                     for form in ("power", "log")))
    w3, w4 = D["signals"][g3_]["wins"], D["signals"][g4]["wins"]
    true("virus with memory wins every own-input replicate for pcs3", w3["own"] == {"virus, power, memory": 1000})
    sup(rf"RV39 (PCS3) and in {w4['own']['virus, power, memory']} for H1N1")
    sup(rf"in {wsum(w3['shrunk'], 'virus')} of the 1000 replicates, TNF-$\alpha$ in {wsum(w3['shrunk'], 'tnfa')}, "
        rf"IL-6 in {wsum(w3['shrunk'], 'il6')}, IFN-$\alpha$ in {wsum(w3['shrunk'], 'ifna')} and IL-1$\beta$ in "
        rf"{wsum(w3['shrunk'], 'il1b')}")
    sup(rf"input in {wsum(w4['shrunk'], 'virus')} of the 1000 replicates")

    # s11 and s12, sars-cov-2 participants
    for p in sym:
        s, c = Cv[p]["symptoms"], Cv[p]["ci"]
        lowest = min(x["aicc"] for x in s.values())
        sup(f"{p} & {Cv[p]['n_s']} & {e3(s['Vq']['q'], c['q_Vq'])} & {e3(s['Vq']['gamma'], c['gamma_Vq'])} & "
            f"{e3(s['I']['gamma'], c['gamma_I'])} & " + " & ".join(f1(s[x]["aicc"] - lowest) for x in FORMS) + " \\\\")
    top = [p for p in sym if Cv[p]["symptoms"]["Vq"]["gamma"] >= 99.9]
    sup(rf"For {W[len(top)]} participants ({', '.join(top[:-1])} and {top[-1]})")
    rel = lambda p: abs(Cv[p]["ssr"] - Cv[p]["ssr_other_seed"]) / Cv[p]["ssr"]
    for p in pids:
        f = Cv[p]
        sup(f"{p} & {f['n']} & {f['n_censored']} & {f['ssr']:.2f} & {rel(p):.1e} & "
            + " & ".join(f1(100 * f["at_bound"][x]) for x in NAMES)
            + f" & {f['t_peak']:.1f} & {f['log10_peak']:.2f} \\\\")
    true("two searches agree to a relative difference of 1e-7", max(rel(p) for p in pids) < 1e-7)
    sup(rf"in at most {100 * max(Cv[p]['at_bound'][x] for p in pids for x in NAMES[:3]):.1f}\% of the replicates")

    # s13 to s15, identifiability
    ten = lambda x: "${}\\times10^{{{}}}$".format(*(lambda m, e: (m, int(e)))(*f"{x:.2e}".split("e")))
    for form, name in (("EI", "$a_EE+a_II$"), ("Vq", "$a_VV^{q}$")):
        rows = list(ID["struct"][form].values())
        s, c = [r["smin_over_smax"] for r in rows], [r["control"]["smin_over_smax"] for r in rows]
        sup(f"{name} & {rows[0]['rank']}/{rows[0]['ncol']} & {ten(min(s))} to {ten(max(s))} & "
            f"{rows[0]['control']['rank']}/{rows[0]['control']['ncol']} & {ten(min(c))} to {ten(max(c))} \\\\")
        true(f"control singular value two orders below the test, {form}", max(c) < 0.01 * min(s) and len(rows) == 12)
    cos = [r["cos_aE_aI"] for r in ID["struct"]["EI"].values()]
    sup(rf"between {min(cos):.2f} and {max(cos):.2f}, with {sum(x > 0.85 for x in cos)} of the {len(cos)} above 0.85")
    for p in pids:
        sup(f"{p} & " + " & ".join(Pr[p][nm]["verdict"][0].upper() for nm in six) + " \\\\")
    sup(rf"With the threshold from the $F$ distribution, {len(changed)} of the {len(pids) * len(six)} classifications")
    true("the four classifications that change are the ones named in the supplement",
         sorted(changed) == sorted([("17", "delta"), ("13", "V0"), ("18", "V0"), ("12", "c")])
         and verdict(Pr["12"]["c"], "thr_F") == "unbounded"
         and all(verdict(Pr[p][nm], "thr_F") == "one-sided" for p, nm in changed if nm != "c"))
    sup(rf"identifiable for {idF('delta')} of the {len(pids)} participants and the initial viral load for {idF('V0')}")
    sup(rf"profile rises and then levels off, and for participants {', '.join(one[:-1])} and {one[-1]} it")
    sup(rf"for {W[len(pids) - nid('V0')]} of the participants, since the first swab")
    lows = [10 ** Pr[p][nm]["ci_log10"][0] for p in pids for nm in ("c", "k") if (p, nm) != ("12", "k")]
    true("lower limits of c and k are about 1 per day", 0.5 < min(lows) and max(lows) < 2.5)
    sup(rf"fixed to $c={K['c']:.0f}$~day$^{{-1}}$ and $k={K['k']:.0f}$~day$^{{-1}}$")
    true("k of participant 12 is the one unbounded profile",
         [(p, nm) for p in pids for nm in six if Pr[p][nm]["verdict"] == "unbounded"] == [("12", "k")])
    sup(f"10 & 4 & 0 & 1 & 1 & 1 & {np.median(q):.3f} & "
        + " & ".join(f1(tot[x] - min(tot.values())) for x in FORMS) + " \\\\")
    for r in sens:
        a = r["summed_aicc"]
        sup(f"{r['c']:.0f} & {r['k']:.0f} & {'+' if r['d_ssr'] > 0 else '$-$'}{abs(r['d_ssr']):.2f} & "
            f"{r['delta_ratio']:.2f} & {r['R0_ratio']:.2f} & {r['gamma_I_ratio']:.2f} & {r['q_median']:.3f} & "
            + " & ".join(f1(a[x] - min(a.values())) for x in FORMS) + " \\\\")
    sup(rf"changing by at most {max(abs(r['d_ssr']) for r in sens):.2f}")
    sup(rf"the death rate of infected cells is at most {100 * max(abs(r['delta_ratio'] - 1) for r in sens):.0f}\%")
    sup(rf"factor of between {min(r['R0_ratio'] for r in sens):.2f} and {max(r['R0_ratio'] for r in sens):.2f}")
    true("median exponent stays at 0.25 when c or k is changed", all(f2_(r["q_median"]) == "0.25" for r in sens))

    # time of the wash and recall period: main table, table s19 and the text
    sc = scenarios(RB)
    lagr, difr, supr = timing_rows(RB)
    for row in lagr + difr:
        phrase(row)
    for g in GROUPS:
        for row in supr[g]:
            sup(row)
    rc, of = RB["recall"], RB["offset"]
    hrs = lambda r: 24 * r["delay"]
    o1 = [hrs(of[g][h]) for g in (g1, g2) for h in ("6", "9")]
    o3 = [hrs(of[g3_][h]) for h in ("6", "9")]
    phrase(rf"to {min(o1):.0f} to {max(o1):.0f}~h in the PCS1 groups and {min(o3):.0f} to {max(o3):.0f}~h in PCS3")
    true("offset: memory rejected more strongly in the rhinovirus groups",
         all(of[g][h]["daicc"] > P[g]["daicc"] for g in RV for h in ("6", "9")))
    phrase(rf"(differences in \aicc{{}} of {nz(rc[g1]['6']['daicc'], 1)} and {nz(rc[g2]['6']['daicc'], 1)}), and the "
           rf"mean lag is {hrs(rc[g1]['6']):.1f} and {hrs(rc[g2]['6']):.1f}~h")
    true("recall 6 h: interval of the lag reaches the bound without memory in pcs1",
         all(rc[g]["6"]["ci"]["gamma"][1] > 99.9 for g in (g1, g2)))
    phrase(rf"the lag is {hrs(rc[g1]['9']):.1f} and {hrs(rc[g2]['9']):.1f}~h and the difference in \aicc{{}} is "
           rf"{rc[g1]['9']['daicc']:.1f} and {rc[g2]['9']['daicc']:.1f}, with intervals that include zero")
    bz = lambda g, h: rc[g][h]["daicc_boot"]["ci"][0]
    true("recall: intervals of the difference include zero at 9 h and exclude it at 12 and 18 h in pcs1",
         all(bz(g, "9") < 0 and bz(g, "6") < 0 and bz(g, "12") > 0 and bz(g, "18") > 0 for g in (g1, g2)))
    r3 = rc[g3_]
    phrase(rf"the difference in \aicc{{}} is {r3['6']['daicc']:.0f} and {r3['9']['daicc']:.0f} and the mean lag is "
           rf"{s3(hrs(r3['6']))}~h (95\% CI {s3(24 / r3['6']['ci']['gamma'][1])}, {s3(24 / r3['6']['ci']['gamma'][0])}) "
           rf"and {s3(hrs(r3['9']))}~h ({s3(24 / r3['9']['ci']['gamma'][1])}, {s3(24 / r3['9']['ci']['gamma'][0])})")
    phrase(rf"the lag is {hrs(r3['0']):.1f}~h ({s3(24 / r3['0']['ci']['gamma'][1])}, "
           rf"{s3(24 / r3['0']['ci']['gamma'][0])}) and the interval")
    true("pcs3: memory preferred with an interval that excludes zero in every row",
         all(m[g3_]["daicc_boot"]["ci"][0] > 0 for _, _, m in sc))
    d4 = [m[g4]["daicc"] for _, _, m in sc]
    l4 = [hrs(m[g4]) for _, _, m in sc]
    phrase(rf"is between {min(d4):.0f} and {max(d4):.0f} and the mean lag is {min(l4):.0f}~h or more")
    true("h1n1: interval reaches zero under recall up to 12 h only",
         all(bz(g4, h) < 0.5 for h in ("0", "6", "9", "12")) and bz(g4, "18") > 1
         and all(of[g4][h]["daicc_boot"]["ci"][0] > 1 for h in ("6", "9")) and min(l4) > 24)
    dn = [100 * (1 - rc[g][h]["ssr"] / pm(g)["ssr"]) for g in GROUPS for h in ("6", "9")]
    phrase(rf"by {min(dn):.1f}\% to {max(dn):.1f}\%")
    true("recall with the wash 6 or 9 h before fits better than the main analysis in every group", min(dn) > 0)
    back = lambda g: ([hrs(sc[0][2][g])] + [hrs(of[g][h]) - int(h) for h in ("6", "9")]
                      + [hrs(rc[g][h]) + 12 - int(h) for h in ("0", "6", "9", "12", "18")])
    b1, b2, b3 = back(g1), back(g2), back(g3_)
    s1, s2 = sorted(b1)[:7], sorted(b2)[:7]
    phrase(rf"This time was {min(b3):.0f} to {max(b3):.0f}~h for RV39 (PCS3) in all eight rows of the table, and it "
           rf"was {min(s1):.1f} to {max(s1):.1f}~h for RV39 (PCS1) and {min(s2):.1f} to {max(s2):.1f}~h for RV-Hanks")
    true("the eighth row in pcs1 is the recall with the wash at the rating, with the highest ssr",
         all(np.argmax(back(g)) == 3 and np.argmax([m[g]["ssr"] for _, _, m in sc]) == 3 for g in (g1, g2)))
    true("about 5 to 9 h in pcs1, 16 to 24 h in pcs3", 4.5 < min(s1 + s2) and max(s1 + s2) < 9.5
         and 15.5 < min(b3) and max(b3) < 24.5)
    true("pcs3 lag at least 6 h in every row", min(hrs(m[g3_]) for _, _, m in sc) > 5.95)
    qs = lambda g: [m[g]["q"] for _, _, m in sc]
    ls = lambda g: [m[g]["lam"] for _, _, m in sc]
    phrase(rf"between {min(qs(g1)):.2f} and {max(qs(g1)):.2f} for RV39 (PCS1), between {min(qs(g2)):.2f} and "
           rf"{max(qs(g2)):.2f} for RV-Hanks and between {min(qs(g3_)):.2f} and {max(qs(g3_)):.2f} for RV39 (PCS3)")
    phrase(rf"was between {min(ls(g1)):.2f} and {max(ls(g1)):.2f}, {min(ls(g2)):.2f} and {max(ls(g2)):.2f}, and "
           rf"{min(ls(g3_)):.2f} and {max(ls(g3_)):.2f}")
    true("rate for rv39 lower in pcs3 than in pcs1 in every row", all(m[g3_]["gamma"] < m[g1]["gamma"] for _, _, m in sc))
    sup(rf"groups is {s3(hrs(rc[g1]['6']))} and {s3(hrs(rc[g2]['6']))}~h with the wash 6~h before the rating and "
        rf"{s3(hrs(rc[g1]['9']))} and {s3(hrs(rc[g2]['9']))}~h with the wash 9~h before it")
    sup(rf"For RV39 (PCS3) the lag is {s3(min(hrs(m[g3_]) for _, _, m in sc))}~h or more")
    true("pcs1: memory not preferred with the wash at the rating or 6 h before",
         all(rc[g][h]["daicc"] < 2 for g in (g1, g2) for h in ("0", "6")))
    # discussion and abstract
    l69 = [hrs(rc[g][h]) for g in (g1, g2) for h in ("6", "9")]
    true("discussion: 14 to 18 h, 1 to 4 h, 11 to 13 h", 13.5 < min(o1) and max(o1) < 18.5 and 1 < min(l69)
         and round(max(l69)) == 4 and round(min(l69)) == 1 and round(hrs(r3["6"])) == 11 and round(hrs(r3["9"])) == 13)
    phrase("14 to 18~h in PCS1")
    phrase("where it falls to 1 to 4~h")
    phrase("a lag of 11 to 13~h remains")
    phrase("about 5 to 9~h in PCS1 and 16 to 24~h in PCS3", "main")
    u = RB["inclusion"][COVID]["untreated 12"]
    phrase(rf"the estimates were $q={u['q']:.3f}$ and $\gamma={u['gamma']:.3f}$~day$^{{-1}}$")
    uq, ug = P[COVID]["ci"]["q"], P[COVID]["ci"]["gamma"]
    true("untreated estimates within the intervals of all 18", uq[0] < u["q"] < uq[1] and ug[0] < u["gamma"] < ug[1])

    # error in the measured viral load: main text, discussion and table s21
    NZ = B["noise"]
    top, med_rows, frac_rows = rows_noise(NZ, P, ALL_GROUPS)
    for r in top + med_rows + frac_rows:
        sup(r)
    md = lambda g, k: NZ[g]["rho"][k]["lam"][1]
    fr = lambda g, k: NZ[g]["rho"][k]["at_or_below"]
    cnt = lambda g, k: round(500 * fr(g, k))
    true("500 simulations", all(NZ[g]["rho"][k]["nsim"] == 500 for g in ALL_GROUPS for k in RHOS))
    sd = [NZ[g]["sd"] for g in RV]
    phrase(rf"is {sd[0]:.2f}, {sd[1]:.2f} and {sd[2]:.2f}~$\log_{{10}}$ for" "\n" "RV39 (PCS1), RV-Hanks and RV39 (PCS3)")
    true("no error: median 0.9 in the rv39 groups and 1.0 for rv-hanks",
         [round(md(g, "1"), 2) for g in RV] == [0.9, 1.0, 0.9])
    phrase("median of the estimated weight was 0.9 in the two RV39 groups and 1.0 for\nRV-Hanks")
    phrase(rf"the median was {md(g1, '0.5'):.1f}, {md(g2, '0.5'):.1f} and" "\n" rf"{md(g3_, '0.5'):.1f}")
    true("half error: none for rv39 (pcs1)", cnt(g1, "0.5") == 0)
    phrase(rf"the 500 simulated data sets for RV39 (PCS1), in {cnt(g3_, '0.5')} for RV39 (PCS3) and in" "\n"
           rf"{100 * fr(g2, '0.5'):.0f}\% of them for RV-Hanks")
    phrase(rf"was {md(g1, '0'):.1f}, {md(g2, '0'):.1f} and {md(g3_, '0'):.1f}, and the weight was as low as that estimated from the" "\n"
           rf"data in {100 * fr(g1, '0'):.0f}\%, {100 * fr(g2, '0'):.0f}\% and {100 * fr(g3_, '0'):.0f}\% of the simulated data sets")
    true("discussion: half error gives medians 0.7 to 0.8 and below 1% for rv39; all error 8% and 16%",
         {round(md(g, "0.5"), 2) for g in (g1, g3_)} == {0.7, 0.8} and max(fr(g1, "0.5"), fr(g3_, "0.5")) < 0.01
         and round(100 * fr(g1, "0")) == 8 and round(100 * fr(g3_, "0")) == 16)
    phrase("the estimated weight fell only to a median of 0.7\nto 0.8")
    phrase("fewer than 1\\% of the simulated data sets")
    phrase("they occurred in 8\\% and 16\\%")
    sup(rf"of the remainder is real, in {cnt(g1, '0.25')} of the 500 when a quarter is real and in {cnt(g1, '0')}")
    true("rv39 (pcs1): none when half or more is real", max(fr(g1, k) for k in ("1", "0.75", "0.5")) == 0)
    sup(rf"For RV39 (PCS3), it occurs in {cnt(g3_, '0.5')} of the 500 when half is")
    sup(rf"real, in {cnt(g3_, '0.25')} when a quarter is real and in {cnt(g3_, '0')} when none is real")
    sup(rf"RV-Hanks, it occurs in {cnt(g2, '0.5')} of the 500 when half is real and in {cnt(g2, '0')} when none")
    sup(rf"estimate occurs in {cnt(COVID, '0')} of the 500 data sets when none of the remainder is")
    sup(rf"real and in {cnt(COVID, '0.5')} when half is real")
    true("no error: median 0.9 or 1.0 in every group", all(round(md(g, "1"), 2) in (0.9, 1.0) for g in ALL_GROUPS))
    true("h1n1 weight 1", NZ[g4]["observed_grid"] == 1.0)

    # the two readings of the score at the same time of the wash, and the volunteers without symptoms
    RD, ZR = RB["readings"], RB["zero"]
    for r in rows_readings(RD, GROUPS):
        sup(r)
    d = lambda g, h: RD[g][h]["daicc"]
    phrase(rf"by {d(g1, '6'):.1f}" "\n" rf"and {d(g1, '9'):.1f} for RV39 (PCS1) and by {d(g3_, '6'):.1f} and {d(g3_, '9'):.1f} for RV39 (PCS3)")
    true("rv39 intervals exclude zero with the wash 6 or 9 h before", all(RD[g][h]["ci"][0] > 0 for g in (g1, g3_) for h in ("6", "9")))
    oth = [d(g, h) for g in (g2, g4) for h in ("6", "9")]
    true("rv-hanks and h1n1 between 5.1 and 6.8 with intervals that include zero",
         f"{min(oth):.1f}" == "5.1" and f"{max(oth):.1f}" == "6.8"
         and all(RD[g][h]["ci"][0] < 0 < RD[g][h]["ci"][1] for g in (g2, g4) for h in ("6", "9")))
    phrase("the differences were between 5.1 and 6.8")
    true("wash at the rating: intervals include zero except for rv39 (pcs3)",
         [RD[g]["0"]["ci"][0] > 0 for g in GROUPS] == [False, False, True, False])
    low = [100 * (1 - RB["recall"][g][h]["ssr"] / P[g]["memory"]["ssr"]) for g in GROUPS for h in ("6", "9")]
    true("24 h mean with the wash 6 or 9 h before: ssr lower by 0.3% to 3.5%", f"{min(low):.1f}" == "0.3" and f"{max(low):.1f}" == "3.5")
    phrase("by 0.3\\% to 3.5\\%")
    pr = [RD[g][h]["p"] for g in RV for h in ("0", "6", "9")]
    ph = [RD[g4][h]["p"] for h in ("0", "6", "9")]
    true("permutation under the 24 h mean: 0.0006 or less, and 0.05 to 0.07 for h1n1",
         f"{max(pr):.4f}" == "0.0006" and 0.05 <= min(ph) and max(ph) < 0.07)
    phrase("the $P$-value was 0.0006 or less in the three rhinovirus groups")
    sup("The $P$-value is 0.0006 or less in the three rhinovirus groups")
    phrase(rf"({ZR[g1]['volunteers']} of the 110 for RV39 (PCS1)," "\n" rf"{ZR[g3_]['volunteers']} of the 144 for RV39 (PCS3) and one in each of the other groups)")
    true("one volunteer without symptoms in each other group", all(ZR[g]["volunteers"] == 1 for g in (g2, g4, COVID)))
    phrase("differences in \\aicc{} are " + ", ".join(f"{ZR[g]['daicc']:.1f}" for g in ALL_GROUPS[:4])
           + f" and {ZR[COVID]['daicc']:.1f}")
    cl = P[COVID]["ci"]["lam"]
    sup(rf"extends from {cl[0]:.2f} to {cl[1]:.2f} (Table~7 of the main text)")

    # numbering that the main text cites
    tabs = re.findall(r"\\label\{(tab:s_\w+)\}", sup_raw)
    figs = re.findall(r"\\label\{(fig:\w+)\}", sup_raw)
    want = ["extract", "emp", "persons", "logtiter", "gcmp", "shrunk", "sim", "mixed", "robust", "cyto", "sym", "diag",
            "struct", "verdicts", "sens", "shared", "kinetic", "ident", "timing", "readings", "noise", "gvar"]
    for i, name in enumerate(want):
        true(f"Table~S{i + 1} is tab:s_{name}", i < len(tabs) and tabs[i] == f"tab:s_{name}")
    true("no further tables in the supplement", len(tabs) == len(want))
    true("Figs. S1 to S5 are the digitisation checks, the profiles and the forms",
         figs == ["fig:digit_a", "fig:digit_b", "fig:prof_a", "fig:prof_b", "fig:s_forms"])
    cited = {int(n) for n in re.findall(r"S(\d+)", " ".join(re.findall(r"Tables?~S\d+(?:(?:,| and|,? to) S\d+)*",
                                                                     flat["main"])))}
    true("every supplementary table is cited in the main text and no other", cited == set(range(1, len(want) + 1)))
    phrase("Figs.~S1 and S2")
    phrase("Figs.~S3 and S4")
    for text in ("Fig.~2 of the main text", "Fig.~6 of the main text", "Eq.~(3) of the main text",
                 "Eq.~(5) of the main text", "Eq.~(9) of the main text", "Table~7 of the main text"):
        sup(text)
    phrase("Fig.~S5")
    eqs = re.findall(r"\\label\{(eq:\w+)\}", open(os.path.join(ROOT, "main.tex")).read())
    true("Eq. (1) is the sigmoid, (3) the model with memory, (5) the shrunken input and (9) the recall mean",
         eqs.index("eq:hill") == 0 and eqs.index("eq:memory") == 2 and eqs.index("eq:shrunk") == 4
         and eqs.index("eq:recall") == 8)
    mt = re.findall(r"\\label\{((?:tab|fig):\w+)\}", open(os.path.join(ROOT, "main.tex")).read())
    true("Fig. 2 is the empirical fits and Fig. 6 the kinetic fits in the main text",
         [x for x in mt if x.startswith("fig")] == ["fig:schematic", "fig:empirical", "fig:memory", "fig:reference",
                                                    "fig:individuals", "fig:kinetic"])
    both = "\n".join(x for x in (open(os.path.join(ROOT, "main.tex")).read() + sup_raw).split("\n")
                     if not x.startswith("%"))
    true("no em or en dash used as punctuation, no leftover placeholder",
         "---" not in both and "\u2014" not in both and "@@" not in both)
    return report(checks)


def report(checks):
    fails = [c for c in checks if not c[2]]
    for text, doc, _ in fails:
        print(f"  FAIL [{doc}]  {text}")
    print(f"{len(checks) - len(fails)} of {len(checks)} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

