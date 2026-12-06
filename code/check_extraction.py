# summary statistics of the extracted sars-cov-2 data next to the ones the study reports
import numpy as np
from scipy.stats import binom
from common import QPCR_LLOQ, load_covid, save

# medians and 95% limits given in Killingley et al. (2022); times in h, loads in log10 copies/mL
REPORTED = {"throat, first quantifiable (h)": (40, 40, 52), "nose, first quantifiable (h)": (58, 40, 76),
            "throat, time of peak (h)": (112, 76, 160), "nose, time of peak (h)": (148, 112, 184),
            "throat, peak": (7.65, 7.39, 8.24), "nose, peak": (8.87, 8.41, 9.53),
            "symptoms, time of peak (h)": (112, 88, 208)}


# median w/ the distribution-free interval from the order statistics
def median_ci(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    k = int(binom.ppf(0.025, n, 0.5))
    return float(np.median(x)), float(x[k - 1]), float(x[n - k])


if __name__ == "__main__":
    d = load_covid()
    d = d[d.t > 0]
    out, rows = {}, {}
    for site in ("throat", "nose"):
        v = d[d.series == f"{site}_pcr"].sort_values(["participant", "t"])
        g = v.groupby("participant")
        rows[f"{site}, first quantifiable (h)"] = [24 * x.t[x.value >= QPCR_LLOQ].min() for _, x in g]
        rows[f"{site}, time of peak (h)"] = [24 * x.t.values[np.argmax(x.value.values)] for _, x in g]
        rows[f"{site}, peak"] = [x.value.max() for _, x in g]
        grid = np.unique(np.round(24 * v.t.values, 6))
        out[f"{site}_swab_times_on_12h_grid"] = bool(np.allclose((grid - 4) % 12, 0))
    s = d[d.series == "symptom"].sort_values(["participant", "t"])
    # the study gives the day of the peak as the time of its morning swab
    rows["symptoms, time of peak (h)"] = [24 * x.t.values[np.argmax(x.value.values)] - 6
                                         for _, x in s.groupby("participant") if x.value.max() > 0]
    out["symptom_max"] = float(s.value.max())
    print("EXTRACTED DATA AGAINST THE SUMMARY STATISTICS OF THE STUDY (median, 95% limits)")
    out["stats"] = {}
    for k, x in rows.items():
        m = median_ci(x)
        out["stats"][k] = dict(n=len(x), extracted=m, reported=REPORTED[k])
        f = (lambda v: f"{v:.0f}") if "(h)" in k else (lambda v: f"{v:.2f}")
        print(f"  {k:32s} n = {len(x):2d}  extracted {f(m[0])} ({f(m[1])}, {f(m[2])})   reported "
              + "{} ({}, {})".format(*REPORTED[k]))
    save(out, "check_extraction.json")
