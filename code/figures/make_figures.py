"""
Main-text figures for the symptom kinetics manuscript.

Style follows Satani & Dobrovolny, "Modeling the interferon response to avian
influenza" and Satani, Suri & Dobrovolny, J. R. Soc. Interface 22:20250481:
model fits are drawn with red data, a blue model line and a light blue 95%
bootstrap band, and bootstrap distributions as shared-bin histograms with the
p-value of each comparison in the corner.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})  # embed fonts: publishers reject Type 3
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, NullFormatter
import seaborn as sns
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))          # .../code/figures
PROJECT = os.path.dirname(os.path.dirname(HERE))
FIGDIR = os.path.join(PROJECT, "results", "figures")
os.makedirs(FIGDIR, exist_ok=True)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "code"))
from figstyle import tidy_log, tidy_linear, despine
from model import hill, response
import fit_kinetic as FK
import fit_drive as FD
from common import GROUPS, COVID, ALL_GROUPS, QPCR_LLOQ, QPCR_BELOW, TITER_LOD, paired, J

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm",
                     "savefig.bbox": "tight"})

# model-fit panels
DATA_COLOR = '#E53935'   # red for data points
FIT_COLOR = '#1565C0'    # dark blue for model line
CI_COLOR = '#90CAF9'     # light blue for 95% ci shading
ALT_COLOR = '0.35'       # alternative model, dashed
FIT_LW = 2.5

COL = {"RV39 (PCS1)": "#1b6ca8", "RV-Hanks (PCS1)": "#3a9679", "RV39 (PCS3)": "#8172B3",
       "H1N1 (PMBC)": "#c0392b", COVID: "#e07b39"}
FCOL = {"EI": "#8172B3", "I": "#1b6ca8", "E": "#3a9679", "V": "#c0392b", "Vq": "#e07b39"}
FLAB = {"EI": r"$a_E E + a_I I$", "I": r"$a_I I$", "E": r"$a_E E$", "V": r"$a_V V$",
        "Vq": r"$a_V V^{q}$"}
LOGV = r"Viral Load (log$_{10}$)"


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)
    print("  saved", stem)


def plabel(p, bounded=False):
    """Label for a two-sided bootstrap p-value."""
    if bounded or p < 0.001:
        return r"$p<0.001$"
    return r"$p<0.01$" if p < 0.01 else f"$p={p:.2f}$"


def note(ax, text, loc="right", fs=9.5):
    x, ha = (0.96, "right") if loc == "right" else (0.04, "left")
    ax.text(x, 0.96, text, transform=ax.transAxes, fontsize=fs, va="top", ha=ha,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.92))


def plot_panel(ax, t_model, y_model, t_data, y_data, ci_low=None, ci_high=None,
               yerr=None, ylabel="", xlabel="Time (days)", show_legend=False, s=42, lw=FIT_LW):
    # one subplot: model fit + data + optional ci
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


# --------------------------------------------------------------------- Fig: empirical
def fig_empirical():
    """Symptom score against same-day viral load, with the shared sigmoid and
    the version with a personal scale."""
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
        ax.set_xlabel(LOGV)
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


# --------------------------------------------------------------------- Fig: memory
def _mean_curves(g, P):
    """Daily means of the data and of the static and memory fits."""
    top, m = P["top"], P["memory"]
    rows = []
    for ids, t, X, S in FD.blocks(g):
        Ds = FD.power_drive(X["titer"], P["static"]["q"], top)
        Dm = FD.power_drive(X["titer"], m["q"], top)
        _, a_s = FD._ssr(Ds, S)
        R = response(t, Dm, m["gamma"])
        _, a_m = FD._ssr(R, S)
        for i in range(len(ids)):
            for j in range(1, len(t)):
                rows.append((t[j], S[i, j], a_s[i] * Ds[i, j], a_m[i] * R[i, j]))
    r = np.array(rows)
    days = np.unique(r[:, 0])
    most = max(np.sum(r[:, 0] == x) for x in days)
    keep = [d for d in days if np.sum(r[:, 0] == d) >= 0.5 * most]
    return np.array([[d, *(r[r[:, 0] == d, 1:].mean(0)),
                      r[r[:, 0] == d, 1].std(ddof=1) / np.sqrt(np.sum(r[:, 0] == d))] for d in keep])


def fig_memory():
    """Daily mean symptom score of each group with the static power law and the
    model with memory, both fitted person by person."""
    D = J("fit_drive.json")["power"]
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 6.4))
    A = axes.ravel()
    for k, g in enumerate(ALL_GROUPS):
        ax, P = A[k], D[g]
        m = _mean_curves(g, P)
        ax.plot(m[:, 0], m[:, 2], "--", color=ALT_COLOR, lw=1.8, label="Static")
        plot_panel(ax, m[:, 0], m[:, 3], m[:, 0], m[:, 1], yerr=m[:, 4],
                   ylabel="Mean Symptom Score")
        # headroom so that the label clears the data and the error bars
        ax.set_ylim(0, 1.28 * max((m[:, 1] + m[:, 4]).max(), m[:, 2].max(), m[:, 3].max()))
        note(ax, rf"$\Delta$AIC$_c$ = {P['daicc']:.0f}", fs=9)
        ax.set_title(g, fontsize=12, fontweight="bold", pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    h, l = A[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("Data", "Model", "Static")]
    A[5].legend([h[i] for i in order], ["Data (mean and s.e.m.)", "Model with memory", "Static model"],
                loc="center", frameon=False, fontsize=11)
    A[5].axis("off")
    fig.tight_layout()
    save(fig, "memory_fits")


def fig_resolution():
    """Bootstrap distributions of the resolution rate and of the exponent, with
    the p-value of each comparison between groups (random pairs)."""
    D = J("fit_drive.json")
    P, C = D["power"], D["gamma_comparisons"]
    fig, axes = plt.subplots(1, 3, figsize=(12.9, 3.5))
    tags = {g: f"G{i + 1}" for i, g in enumerate(GROUPS)}
    for ax, (col, lab, lo, hi) in zip(axes, [(1, r"$\gamma$ (day$^{-1}$)", 0.03, 12),
                                             (0, r"$q$", 0.01, 1.0)]):
        bins = np.logspace(np.log10(lo), np.log10(hi), 30)
        for g in GROUPS:
            d = np.array(P[g]["draws"])[:, col]
            ax.hist(np.clip(d, lo, hi), bins=bins, alpha=0.55, color=COL[g], edgecolor="white",
                    linewidth=0.3)
        ax.set_xscale("log"); ax.set_xlim(lo, hi)
        ax.set_xticks([t for t in (0.01, 0.1, 1, 10) if lo <= t <= hi])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        tidy_linear(ax, "y", n=4, prune="both")
        ax.set_xlabel(lab)
        sns.despine(ax=ax)
    axes[0].set_ylabel("Count")
    gs = list(GROUPS)
    pairs = [(gs[i], gs[j]) for i in range(4) for j in range(i + 1, 4)]
    lines = [f"{tags[a]},{tags[b]}: {plabel(C[f'{a} | {b}']['p'], C[f'{a} | {b}']['p_bounded'])}"
             for a, b in pairs]
    note(axes[0], "\n".join(lines), loc="left", fs=8.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[g], alpha=0.6) for g in GROUPS]
    axes[2].legend(handles, [f"{tags[g]}: {g}" for g in GROUPS], loc="center", frameon=False,
                   fontsize=12)
    axes[2].axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
    fig.suptitle("Symptom Model with Memory: Bootstrap Distributions", fontsize=14,
                 fontweight="bold", y=0.985)
    save(fig, "resolution_rate")


# --------------------------------------------------------------------- Fig: kinetic fits
def _bands(f, form, n=200, seed=0):
    """95% bootstrap envelopes of log10 V and of the symptom curve of one form."""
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
    """Viral load and symptom fits for each untreated SARS-CoV-2 participant."""
    K = J("fit_kinetic.json")[COVID]
    people = FK.covid_people()
    pids = sorted(int(k) for k in K)
    fig, axes = plt.subplots(4, 6, figsize=(15.5, 10.4))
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


# --------------------------------------------------------------------- Fig: forms of the drive
def fig_forms():
    """AICc of the five forms of the symptom drive for each participant, and the
    likelihood profile of the eclipse share of the drive."""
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
    todo = sys.argv[1:] or ["empirical", "memory", "resolution", "kinetic", "forms"]
    for t in todo:
        try:
            globals()[f"fig_{t}"]()
        except FileNotFoundError as e:
            print(f"  skip {t}: {e}")
        except Exception as e:
            print(f"  FAILED {t}: {type(e).__name__}: {e}")
