"""
Does the symptom resolution rate depend on who is included?

The memory model, dS/dt = a_i V^q - gamma S, is refitted with
  * the cold study groups restricted to volunteers who shed virus on at least
    1 day or at least 3 days (2 in the main analysis), and
  * SARS-CoV-2 restricted to the 12 participants who did not receive
    remdesivir (all 18 in the main analysis).

The rows of the main analysis use the seeds of fit_drive.py, so they repeat
its values exactly. Run from the code/ directory, after fit_drive.py.
"""
import os
import numpy as np
import common
import fit_drive as FD
from common import GROUPS, COVID, SEED, MIN_SHED_DAYS, save

NB = int(os.environ.get("NBOOT", "1000"))
_load_cold, _covid_daily = common.load_cold, common.covid_daily


def run(group, label, seed):
    r = FD.part_a(group, NB, seed)
    m, ci = r["memory"], r["ci"]
    print(f"  {group:16s} {label:14s} N = {r['N']:3d}  n = {r['n']:3d}  q = {m['q']:.3f} "
          f"({ci['q'][0]:.3f} - {ci['q'][1]:.3f})  gamma = {m['gamma']:.3g} ({ci['gamma'][0]:.3g} - "
          f"{ci['gamma'][1]:.3g}) /day  dAICc = {r['daicc']:.1f}")
    return dict(N=r["N"], n=r["n"], q=m["q"], gamma=m["gamma"], half_life=m["half_life"],
                ci=ci, daicc=r["daicc"], q_static=r["static"]["q"])


if __name__ == "__main__":
    print("MEMORY MODEL UNDER DIFFERENT INCLUSION RULES")
    out = {}
    for gi, g in enumerate(GROUPS):
        out[g] = {}
        for ms in (1, MIN_SHED_DAYS, 3):
            FD.load_cold = lambda group, ms=ms: _load_cold(group, min_shed=ms)
            seed = SEED + 300 + gi if ms == MIN_SHED_DAYS else SEED + 700 + 10 * gi + ms
            out[g][f"shed >= {ms} d"] = run(g, f"shed >= {ms} d", seed)
    FD.load_cold = _load_cold
    out[COVID] = {"all 18": run(COVID, "all 18", SEED + 300 + len(GROUPS))}
    FD.covid_daily = lambda: _covid_daily(common.load_covid(untreated_only=True))
    out[COVID]["untreated 12"] = run(COVID, "untreated 12", SEED + 791)
    FD.covid_daily = _covid_daily
    save(out, "robustness.json")
