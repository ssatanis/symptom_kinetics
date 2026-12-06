# how much the comparison of symptom drives in the kinetic model rests on single participants
import numpy as np
from itertools import combinations
import fit_kinetic as FK
from common import COVID, aicc, J, save


def joint(ssr, n, K, keep):
    return aicc(float(ssr[keep].sum()), int(n[keep].sum()), int(K[keep].sum()))


if __name__ == "__main__":
    KIN = J("fit_kinetic.json")
    people = FK.covid_people()
    forms = KIN["forms"]
    sym = [p for p in KIN[COVID] if KIN[COVID][p]["symptomatic"]]
    F = lambda key: np.array([[KIN[COVID][p]["symptoms"][f][key] for f in forms] for p in sym], float)
    A, SSR, K = F("aicc"), F("ssr"), F("K")
    n = np.array([KIN[COVID][p]["n_s"] for p in sym])
    s = [people[int(p)]["s"] for p in sym]
    ss0 = np.array([float(np.sum((x - x.mean()) ** 2)) for x in s])
    const = np.array([aicc(f, len(x), 1) for f, x in zip(ss0, s)])

    print("SYMPTOM DRIVES IN THE KINETIC MODEL, PARTICIPANT BY PARTICIPANT")
    out = {"forms": forms, "participants": {}}
    for i, p in enumerate(sym):
        best = forms[int(np.argmin(A[i]))]
        out["participants"][p] = dict(best=best, daicc={f: float(A[i, j] - A[i].min()) for j, f in enumerate(forms)},
                                      constant_minus_best=float(const[i] - A[i].min()),
                                      r2={f: float(1.0 - SSR[i, j] / ss0[i]) for j, f in enumerate(forms)})
        print(f"  P{p:3s} best {best:3s}  " + "  ".join(f"{f} {A[i, j] - A[i].min():5.1f}" for j, f in enumerate(forms))
              + f"   constant score {const[i] - A[i].min():+6.1f}")
    out["best_counts"] = {f: int(np.sum(np.argmin(A, 1) == j)) for j, f in enumerate(forms)}
    out["constant_wins"] = [p for i, p in enumerate(sym) if const[i] < A[i].min()]
    out["within_2"] = {f: int(np.sum(A[:, j] - A.min(1) < 2.0)) for j, f in enumerate(forms)}

    every = np.ones(len(sym), bool)
    tot = np.array([joint(SSR[:, j], n, K[:, j], every) for j in range(len(forms))])
    out["joint_daicc"] = {f: float(tot[j] - tot.min()) for j, f in enumerate(forms)}
    out["sum_daicc"] = {f: float(A[:, j].sum() - A.sum(0).min()) for j, f in enumerate(forms)}
    print("\n  best form for", out["best_counts"], "; within 2 of the best for", out["within_2"])
    print("  a constant score has a lower AICc than every form for participants", out["constant_wins"])
    print("  all participants, AICc minus the best:", {f: round(v, 1) for f, v in out["joint_daicc"].items()})

    # leave participants out and see which form comes out best
    def winner(drop):
        keep = every.copy()
        keep[list(drop)] = False
        t = np.array([joint(SSR[:, j], n, K[:, j], keep) for j in range(len(forms))])
        o = np.argsort(t)
        return forms[o[0]], float(t[o[1]] - t[o[0]])

    out["leave_one_out"] = {sym[i]: dict(zip(("best", "margin"), winner([i]))) for i in range(len(sym))}
    pairs = {f"{sym[i]}, {sym[j]}": winner([i, j])[0] for i, j in combinations(range(len(sym)), 2)}
    out["leave_two_out"] = dict(counts={f: sum(v == f for v in pairs.values()) for f in forms},
                                changed=[k for k, v in pairs.items() if v != forms[int(np.argmin(tot))]])
    print("  leaving one out:", {p: f"{v['best']} ({v['margin']:.1f})" for p, v in out["leave_one_out"].items()})
    print("  leaving two out:", out["leave_two_out"]["counts"], "; best form changes w/o", out["leave_two_out"]["changed"])
    wo = [i for i, p in enumerate(sym) if p not in ("9", "17")]
    out["sum_daicc_without_9_17"] = {f: float(A[wo, j].sum() - A[wo].sum(0).min()) for j, f in enumerate(forms)}
    print("  sum of the participants' own AICc minus the best:", {f: round(v, 1) for f, v in out["sum_daicc"].items()},
          "; w/o 9 and 17:", {f: round(v, 1) for f, v in out["sum_daicc_without_9_17"].items()})
    save(out, "forms_summary.json")
