# main figs
import os, sys
import numpy as np
import matplotlib
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
import seaborn as sns
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
FIGDIR = os.path.join(PROJECT, "results", "figures")
os.makedirs(FIGDIR, exist_ok=True)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "code"))
from figstyle import despine
from model import hill
import fit_kinetic as FK
import fit_drive as FD
from common import COVID, ALL_GROUPS, QPCR_LLOQ, QPCR_BELOW, TITER_LOD, paired, J

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm",
                     "savefig.bbox": "tight"})

DATA_COLOR = '#E53935'
FIT_COLOR = '#1565C0'
CI_COLOR = '#90CAF9'
ALT_COLOR = '0.35'
FIT_LW = 2.5

COL = {"RV39 (PCS1)": "#1b6ca8", "RV-Hanks (PCS1)": "#3a9679", "RV39 (PCS3)": "#8172B3",
       "H1N1 (PMBC)": "#c0392b", COVID: "#e07b39"}
FCOL = {"EI": "#8172B3", "I": "#1b6ca8", "E": "#3a9679", "V": "#c0392b", "Vq": "#e07b39"}
FLAB = {"EI": r"$a_E E + a_I I$", "I": r"$a_I I$", "E": r"$a_E E$", "V": r"$a_V V$",
        "Vq": r"$a_V V^{q}$"}
LOGV = r"Viral Load (log$_{10}$ copies/mL)"
LOGT = r"Viral Titer (log$_{10}$ per mL)"


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)
    print("  saved", stem)


def plabel(p):
    if p < 0.00095:
        return f"$P={p:.4f}$"
    return f"$P={p:.3f}$" if p < 0.0095 else f"$P={p:.2f}$"


def note(ax, text, loc="right", fs=9.5):
    x, ha = (0.96, "right") if loc == "right" else (0.04, "left")
    ax.text(x, 0.96, text, transform=ax.transAxes, fontsize=fs, va="top", ha=ha,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.92))


def plot_panel(ax, t_model, y_model, t_data, y_data, ci_low=None, ci_high=None,
               yerr=None, ylabel="", xlabel="Time (days)", show_legend=False, s=42, lw=FIT_LW):
    if ci_low is not None and ci_high is not None:
        ax.fill_between(t_model, ci_low, ci_high, color=CI_COLOR, alpha=0.45, label="95% CI")
    ax.plot(t_model, y_model, color=FIT_COLOR, lw=lw, label="Model", zorder=3)
    if yerr is not None:
        ax.errorbar(t_data, y_data, yerr=yerr, fmt="none", ecolor=DATA_COLOR, capsize=3, lw=1.3,
                    zorder=4)
    ax.scatter(t_data, y_data, color=DATA_COLOR, s=s, zorder=5, label="Data")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    despine(ax)
    if show_legend:
        ax.legend(fontsize=9, framealpha=0.7)


def fig_empirical():
    E = J("fit_empirical.json")
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4))
    A = axes.ravel()
    rng = np.random.default_rng(1)
    for k, g in enumerate(ALL_GROUPS):
        ax, r = A[k], E[g]
        _, _, logv, s = paired(g)
        ax.plot(logv + rng.uniform(-0.07, 0.07, len(s)), s + rng.uniform(-0.2, 0.2, len(s)), "o",
                ms=2.8, color=DATA_COLOR, alpha=0.25, mew=0)
        lod = QPCR_BELOW / 2 if g == COVID else TITER_LOD
        x = np.linspace(lod, logv.max(), 300)
        sh = r["fits"]["shared"]
        ax.plot(x, hill(x, sh["a"], sh["logb"], sh["q"]), "--", color=ALT_COLOR, lw=1.8)
        f = r["fits"]["a_i"]
        a = np.array(f["a"])
        ax.fill_between(x, hill(x, np.percentile(a, 10), f["logb"], f["q"]),
                        hill(x, np.percentile(a, 90), f["logb"], f["q"]), color=CI_COLOR, alpha=0.45)
        ax.plot(x, hill(x, np.median(a), f["logb"], f["q"]), "-", color=FIT_COLOR, lw=FIT_LW)
        ax.set_xlabel(LOGV if g == COVID else LOGT)
        ax.set_ylabel("Symptom Score")
        ax.set_ylim(-0.6, np.percentile(s, 99.5) * 1.12)
        ax.set_title(g, fontsize=12, fontweight="bold", pad=6)
        despine(ax)
    h = [plt.Line2D([], [], marker="o", ls="", color=DATA_COLOR, alpha=0.6, ms=5),
         plt.Line2D([], [], ls="--", color=ALT_COLOR, lw=1.8),
         plt.Line2D([], [], ls="-", color=FIT_COLOR, lw=FIT_LW),
         plt.Rectangle((0, 0), 1, 1, color=CI_COLOR, alpha=0.45)]
    A[5].legend(h, ["Data", "Shared parameters", r"Personal scale $a_i$ (median)",
                    r"Personal scale $a_i$ (10% to 90%)"], loc="center", frameon=False, fontsize=11)
    A[5].axis("off")
    fig.tight_layout()
    save(fig, "empirical_fits")


def _mean_curves(g, P):
    b = FD.load(g)
    W, S = b["W"], b["S"]
    cols = [S]
    for f in (P["static"], P["memory"]):
        R = FD.curves(b, f["q"], f.get("gamma"), f["r"])
        cols.append(FD._ssr(R, S)[1][:, None] * R)
    n = W.sum(0)
    keep = n >= 0.5 * n.max()
    mean = [(Y * W).sum(0) / n for Y in cols]
    sem = np.sqrt((W * (S - mean[0]) ** 2).sum(0) / (n - 1) / n)
    return np.column_stack([b["tout"], *mean, sem])[keep]


def fig_memory():
    D = J("fit_drive.json")["power"]
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4))
    A = axes.ravel()
    for k, g in enumerate(ALL_GROUPS):
        ax, P = A[k], D[g]
        m = _mean_curves(g, P)
        ax.plot(m[:, 0], m[:, 2], "--", color=ALT_COLOR, lw=1.8, label="Static")
        plot_panel(ax, m[:, 0], m[:, 3], m[:, 0], m[:, 1], yerr=m[:, 4],
                   ylabel="Mean Symptom Score")
        ax.set_ylim(0, 1.28 * max((m[:, 1] + m[:, 4]).max(), m[:, 2].max(), m[:, 3].max()))
        note(ax, rf"$\Delta$AIC$_c$ = {P['daicc']:.0f}", fs=9)
        ax.set_title(g, fontsize=12, fontweight="bold", pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    h, l = A[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("Data", "Model", "Static")]
    A[5].legend([h[i] for i in order], ["Data (mean and s.e.m.)", "Model with memory",
                                         "Model without memory"],
                loc="center", frameon=False, fontsize=11)
    A[5].axis("off")
    fig.tight_layout()
    save(fig, "memory_fits")


# six volunteers of each rhinovirus group, drawn at random w/ a fixed seed
def fig_individuals(n=6, seed=2026):
    D = J("fit_drive.json")["power"]
    groups = ALL_GROUPS[:3]
    fig, axes = plt.subplots(len(groups), n, figsize=(11.8, 6.6), sharex=True)
    tf = np.linspace(0.0, 5.0, 201)
    rng = np.random.default_rng(seed)
    for k, g in enumerate(groups):
        b, P = FD.load(g), D[g]
        S, W = b["S"], b["W"]
        fine = {}
        for key, lam in (("memory", 1.0), ("shrunk", P["shrunk"]["lam"])):
            f = P[key]
            Dq, M = FD.parts(b, f["q"])
            X = Dq + f["r"] * FD.below_level(b, f["q"]) * M
            R = FD.response(tf, np.array([np.interp(tf, b["t"], x) for x in X]), f["gamma"])
            R = lam * R + (1.0 - lam) * R.mean(0)
            a = FD._ssr(FD.curves(b, f["q"], f["gamma"], f["r"], lam), S)[1]
            fine[key] = a[:, None] * R
        _, at, m = FD.template(S, W)
        for c, i in enumerate(np.sort(rng.choice(b["N"], n, replace=False))):
            ax = axes[k, c]
            av = ax.twinx()
            lv = b["logv"][i, 1:]
            av.bar(b["tout"], lv, width=0.5, color="0.86", zorder=0)
            av.set_ylim(0, 6.5)
            av.set_yticks([0, 2, 4, 6] if c == n - 1 else [])
            av.spines["top"].set_visible(False)
            av.spines["right"].set_visible(c == n - 1)
            if c == n - 1:
                av.set_ylabel(r"Titer (log$_{10}$)", color="0.45")
                av.tick_params(axis="y", colors="0.45")
            ax.set_zorder(av.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax.plot(b["tout"], at[i] * m, ":", color="0.25", lw=1.6)
            ax.plot(tf, fine["shrunk"][i], "--", color="#e07b39", lw=1.9)
            ax.plot(tf, fine["memory"][i], "-", color=FIT_COLOR, lw=1.9)
            ax.scatter(b["tout"], S[i], color=DATA_COLOR, s=26, zorder=5)
            top = max(S[i].max(), fine["memory"][i].max(), fine["shrunk"][i].max(), (at[i] * m).max(), 3.0)
            ax.set_ylim(-0.04 * top, 1.25 * top)
            ax.set_xlim(0, 5.4)
            ax.set_xticks([0, 1, 2, 3, 4, 5])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.spines["top"].set_visible(False)
            if c == 0:
                ax.set_ylabel(f"{g}\nSymptom Score", fontsize=10.5)
            if k == len(groups) - 1:
                ax.set_xlabel("Time (days)")
    h = [plt.Line2D([], [], marker="o", ls="", color=DATA_COLOR, ms=5.5),
         plt.Line2D([], [], color=FIT_COLOR, lw=1.9),
         plt.Line2D([], [], ls="--", color="#e07b39", lw=1.9),
         plt.Line2D([], [], ls=":", color="0.25", lw=1.6),
         plt.Rectangle((0, 0), 1, 1, color="0.86")]
    fig.legend(h, ["Symptom score", "Own viral load", "Shrunken input", "Common time course",
                   "Viral titer"], loc="lower center", ncol=5, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=0.6, h_pad=0.9)
    save(fig, "individual_fits")


MCOL = {"ls": "0.15", "gaussian": "#1b6ca8", "negative binomial": "#e07b39"}
MLAB = {"ls": "Least squares", "gaussian": "Random effects, normal",
        "negative binomial": "Random effects, negative binomial"}


def _forest(ax, rows, lo, hi, log=False):
    for y, (v, ci, key) in rows:
        a = lo if ci[0] is None else max(ci[0], lo)
        b = hi if ci[1] is None else min(ci[1], hi)
        ax.plot([a, b], [y, y], "-", color=MCOL[key], lw=1.5)
        if lo <= v <= hi:
            ax.plot(v, y, "o", color=MCOL[key], ms=4.5)
        else:
            ax.plot(hi if v > hi else lo, y, ">" if v > hi else "<", color=MCOL[key], ms=5)
    if log:
        ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    despine(ax)


def fig_benchmarks():
    D, B, M = J("fit_drive.json")["power"], J("benchmarks.json")["groups"], J("fit_mixed.json")
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.5))
    y0 = np.arange(len(ALL_GROUPS))[::-1].astype(float)
    off = {"ls": 0.24, "gaussian": 0.0, "negative binomial": -0.24}

    ax = axes[0, 0]
    names = ["Constant for each volunteer", "Constant input, with memory", "Viral load of the previous day",
             "Without memory", r"With memory, $r=0$", "Logarithmic input above the limit",
             "Logarithmic input, free level", "Common time course", "Group-mean input", "Shrunken input"]
    for g in ALL_GROUPS:
        P, R = D[g], B[g]["models"]
        ref = P["memory"]["aicc"]
        d = [R["personal constant"]["aicc"], R["constant input"]["aicc"], R["one-day lag"]["aicc"],
             P["static"]["aicc"], P["memory_r0"]["aicc"], R["log input"]["aicc"],
             R["log input, free level"]["aicc"], R["time course"]["aicc"],
             P["mean_drive"]["aicc"],
             P["shrunk"]["aicc"]]
        ax.plot(np.array(d) - ref, np.arange(len(names))[::-1], "o", color=COL[g], ms=6, alpha=0.9,
                mew=0, label=g)
    ax.axvline(0, color="0.35", ls="--", lw=1.1)
    ax.set_yticks(np.arange(len(names))[::-1], names, fontsize=9.5)
    ax.set_xlabel(r"$\Delta$AIC$_c$ from the Model with Memory")
    ax.set_xlim(-90, 420)
    despine(ax)

    ax = axes[0, 1]
    for y, g in zip(y0, ALL_GROUPS):
        p = B[g]["permutation"]
        qv = p["r2_quantiles"]
        ax.plot([qv[0], qv[-1]], [y, y], "-", color="0.6", lw=1.2)
        ax.plot([qv[1], qv[-2]], [y, y], "-", color="0.45", lw=5, solid_capstyle="butt")
        ax.plot(qv[3], y, "|", color="white", ms=7, mew=1.4)
        ax.plot(p["r2_own"], y, "D", color=COL[g], ms=7, zorder=5)
        ax.text(0.9, y + 0.22, plabel(p["p"]), fontsize=8.5, ha="right", va="center")
    ax.set_yticks(y0, ALL_GROUPS, fontsize=9.5)
    ax.set_xlim(0.45, 0.9)
    ax.set_ylim(-0.6, len(ALL_GROUPS) - 0.4)
    ax.set_xlabel(r"$R^2$ of the Model with Memory")
    despine(ax)

    def rows(get_ls, get_re):
        out = []
        for y, g in zip(y0, ALL_GROUPS):
            out.append((y + off["ls"], (*get_ls(D[g]), "ls")))
            for kind in ("gaussian", "negative binomial"):
                out.append((y + off[kind], (*get_re(M[g][kind]), kind)))
        return out

    inv = lambda ci: [None if ci[1] is None else 24.0 / ci[1], None if ci[0] is None else 24.0 / ci[0]]
    panels = [(axes[0, 2], r"Weight of the Person's Own Viral Load, $\lambda$", 0.0, 1.0, False,
               rows(lambda P: (P["shrunk"]["lam"], P["ci"]["lam"]),
                    lambda m: (m["shrunk"]["lam"], m["shrunk"]["lam_ci"]))),
              (axes[1, 0], r"Exponent $q$", 0.01, 1.2, True,
               rows(lambda P: (P["memory"]["q"], P["ci"]["q"]),
                    lambda m: (m["memory"]["q"], m["memory"]["q_ci"]))),
              (axes[1, 1], r"Mean Lag $1/\gamma$ (h)", 0.2, 200.0, True,
               rows(lambda P: (24.0 / P["memory"]["gamma"], inv(P["ci"]["gamma"])),
                    lambda m: (24.0 / m["memory"]["gamma"], inv(m["memory"]["gamma_ci"]))))]
    for ax, lab, lo, hi, lg, rw in panels:
        _forest(ax, rw, lo, hi, lg)
        ax.set_yticks(y0, ALL_GROUPS, fontsize=9.5)
        ax.set_ylim(-0.6, len(ALL_GROUPS) - 0.4)
        ax.set_xlabel(lab)
        if lg:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
    for ax, tag in zip(axes.ravel()[:5], "ABCDE"):
        ax.text(-0.02, 1.06, tag, transform=ax.transAxes, fontsize=13, fontweight="bold",
                ha="right", va="bottom")
    h = [plt.Line2D([], [], marker="o", color=MCOL[k], lw=1.5, ms=4.5) for k in MCOL]
    h += [plt.Line2D([], [], marker="D", ls="", color="0.3", ms=7),
          plt.Line2D([], [], color="0.45", lw=5)]
    hg = [plt.Line2D([], [], marker="o", ls="", color=COL[g], ms=6, mew=0) for g in ALL_GROUPS]
    top = axes[1, 2].legend(hg, ALL_GROUPS, loc="upper center", frameon=False, fontsize=10, ncol=2,
                            columnspacing=1.2, handletextpad=0.3)
    axes[1, 2].add_artist(top)
    axes[1, 2].legend(h, [MLAB[k] for k in MCOL] + ["Observed viral loads",
                                                    "Viral loads exchanged between people"],
                      loc="lower center", frameon=False, fontsize=10)
    axes[1, 2].axis("off")
    fig.tight_layout(w_pad=1.6, h_pad=1.8)
    save(fig, "reference_models")


def _bands(f, form, n=200, seed=0):
    dr, cols = np.array(f["draws"]), FK.boot_columns()
    idx = np.random.default_rng(seed).choice(len(dr), min(n, len(dr)), replace=False)
    V, S = [], []
    for j in idx:
        traj = FK.trajectories(dr[j, :4])
        V.append(np.log10(np.maximum(traj["V"], 1e-30)))
        q = dr[j, cols.index("q_Vq")] if form == "Vq" else 1.0
        S.append(FK.symptom_curve(FK.drives(traj, form, q), [dr[j, cols.index(f"a_{form}")]],
                                  dr[j, cols.index(f"gamma_{form}")]))
    pc = lambda X: np.percentile(np.array(X), [2.5, 97.5], axis=0)
    return pc(V), pc(S)


def fig_kinetic():
    K = J("fit_kinetic.json")[COVID]
    people = FK.covid_people()
    pids = sorted(int(k) for k in K)
    fig, axes = plt.subplots(4, 6, figsize=(13.2, 9.4))
    for n, pid in enumerate(pids):
        r, c = divmod(n, 6)
        av, as_ = axes[2 * r, c], axes[2 * r + 1, c]
        f, d = K[str(pid)], people[pid]
        traj = FK.trajectories(f["log10_theta"])
        (vlo, vhi), (slo, shi) = _bands(f, "Vq")
        q = ~d["cens"]
        plot_panel(av, FK.GRID, np.log10(np.maximum(traj["V"], 1e-30)), d["t"][q], d["logv"][q],
                   ci_low=vlo, ci_high=vhi, xlabel="", s=24, lw=2.0)
        av.scatter(d["t"][~q], d["logv"][~q], s=24, facecolor="white", edgecolor=DATA_COLOR,
                   linewidth=1.0, zorder=4, label="Below limit")
        av.axhline(QPCR_LLOQ, color="0.6", lw=0.9, ls=":")
        av.set_ylim(-0.4, 11); av.set_xlim(0, 19)
        av.set_title(f"Participant {pid}", fontsize=12, fontweight="bold", pad=6)
        sy = f["symptoms"]
        if f["symptomatic"]:
            as_.plot(FK.GRID, FK.symptom_curve(FK.drives(traj, "I"), sy["I"]["a"], sy["I"]["gamma"]),
                     "--", color=ALT_COLOR, lw=1.5, zorder=2)
            plot_panel(as_, FK.GRID, FK.symptom_curve(FK.drives(traj, "Vq", sy["Vq"]["q"]),
                                                      sy["Vq"]["a"], sy["Vq"]["gamma"]),
                       d["ts"], d["s"], ci_low=slo, ci_high=shi, xlabel="", s=24, lw=2.0)
        else:
            as_.scatter(d["ts"], d["s"], color=DATA_COLOR, s=24, zorder=5)
            despine(as_)
        as_.set_xlim(0, 19)
        as_.set_ylim(-0.04 * max(d["s"].max(), 4), max(d["s"].max(), 4) * 1.3)
        for ax in (av, as_):
            ax.set_xticks([0, 6, 12, 18])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        if c == 0:
            av.set_ylabel(LOGV)
            as_.set_ylabel("Symptom Score")
        if r == 1:
            as_.set_xlabel("Time (days)")
    h = [plt.Line2D([], [], marker="o", ls="", color=DATA_COLOR, ms=5.5),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=DATA_COLOR, ms=5.5),
         plt.Line2D([], [], color=FIT_COLOR, lw=2.0),
         plt.Rectangle((0, 0), 1, 1, color=CI_COLOR, alpha=0.45),
         plt.Line2D([], [], ls="--", color=ALT_COLOR, lw=1.5),
         plt.Line2D([], [], ls=":", color="0.6", lw=0.9)]
    axes[3, 5].legend(h, ["Data", "Below limit", "Model", "95% CI", r"Symptoms from $a_I I$",
                          "Limit of quantification"], loc="upper center", frameon=False, fontsize=9.5)
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    save(fig, "kinetic_fits")


def fig_forms():
    K = J("fit_kinetic.json")[COVID]
    ID = J("identifiability.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    sym = [k for k in sorted(K, key=int) if K[k]["symptomatic"]]

    ax = axes[0]
    for j, form in enumerate(FK.FORMS):
        d = [K[k]["symptoms"][form]["aicc"] - min(K[k]["symptoms"][v]["aicc"] for v in FK.FORMS)
             for k in sym]
        ax.plot(np.full(len(d), j) + np.linspace(-0.22, 0.22, len(d)), d, "o", ms=5,
                color=FCOL[form], alpha=0.85, mew=0)
        ax.plot([j - 0.3, j + 0.3], [np.median(d)] * 2, "-", color="0.15", lw=1.6)
    ax.axhline(2, color="0.35", ls="--", lw=1.1)
    ax.set_xticks(range(5), [FLAB[f] for f in FK.FORMS], fontsize=10, rotation=25)
    ax.set_ylabel(r"$\Delta$AIC$_c$")
    ax.set_title("Forms of the Symptom Term", fontsize=12, fontweight="bold", pad=6)
    despine(ax)

    ax = axes[1]
    for k in sym:
        pr = ID["profile"][k]["symptoms"]["eclipse_share"]
        ax.plot(pr["grid"], np.array(pr["ssr"]) / pr["ref"], "-", color=FIT_COLOR, lw=1.4, alpha=0.8)
    thr = np.exp(chi2.ppf(0.95, 1) / np.median([K[k]["n_s"] for k in sym]))
    ax.axhline(thr, color="0.35", ls="--", lw=1.2)
    ax.text(0.5, thr * 1.03, "95% threshold", fontsize=9, color="0.35", va="bottom", ha="center")
    ax.set_yscale("log")
    ax.set_ylim(0.97, 5)
    ax.set_yticks([1, 2, 3, 4], ["1", "2", "3", "4"]); ax.minorticks_off()
    ax.set_xlabel("Fraction Due to Eclipse Cells")
    ax.set_ylabel(r"SSR$\,/\,$SSR$_{\min}$")
    ax.set_title("Eclipse or Infected Cells", fontsize=12, fontweight="bold", pad=6)
    despine(ax)
    fig.tight_layout(w_pad=2.0)
    save(fig, "drive_forms")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["empirical", "memory", "individuals", "benchmarks", "kinetic", "forms"]
    for t in todo:
        try:
            globals()[f"fig_{t}"]()
        except FileNotFoundError as e:
            print(f"  skip {t}: {e}")
        except Exception as e:
            print(f"  FAILED {t}: {type(e).__name__}: {e}")
