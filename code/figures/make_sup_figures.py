"""
Supplementary figures: digitisation check, likelihood profiles of the
SARS-CoV-2 fits, and the pooled fits to the cold studies.

Style matches make_figures.py.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})  # embed fonts: publishers reject Type 3
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pymupdf
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "code"))
from figstyle import despine
import fit_kinetic as FK
from common import GROUPS, COVID, TITER_LODS, DATA, load_cold, load_covid, J
from make_figures import (FCOL, FLAB, LOGV, ALT_COLOR, CI_COLOR, FIT_COLOR, plot_panel, save)

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm",
                     "savefig.bbox": "tight"})

SYM = {"beta": r"$\beta$", "delta": r"$\delta$", "p": "$p$", "V0": "$V(0)$", "c": "$c$", "k": "$k$"}


# ---------------------------------------------------------------- digitisation
# crop boxes (x0, y0, x1, y1) in page points that isolate the panels of each
# source page, excluding the page heading and caption.
CROP = {"extended_fig4a.pdf": (14, 44, 582, 690), "extended_fig4b.pdf": (14, 36, 828, 494)}


def fig_digitisation():
    """The source figure with every recovered value re-plotted on it as an open
    circle. A value that did not sit on its marker would be visible at once."""
    cal = pd.read_csv(os.path.join(DATA, "killingley", "calibration.csv"))
    d = load_covid()
    zoom = 3.0
    for tag, fname in (("a", "extended_fig4a.pdf"), ("b", "extended_fig4b.pdf")):
        page = pymupdf.open(os.path.join(DATA, "raw", "killingley", fname))[0]
        x0, y0, x1, y1 = CROP[fname]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(x0, y0, x1, y1))
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        w = 9.4
        fig, ax = plt.subplots(figsize=(w, w * (y1 - y0) / (x1 - x0)))
        ax.imshow(img, extent=(x0, x1, y1, y0), interpolation="lanczos")
        for _, c in cal[cal.file == fname].iterrows():
            series = (["symptom"] if c.panel == "symptom"
                      else ["nose_pcr", "nose_culture", "throat_pcr", "throat_culture"])
            g = d[(d.participant == c.participant) & d.series.isin(series)]
            ax.plot((g.day - c.bx) / c.ax, (g.value - c.by) / c.ay, "o", ms=2.6 if tag == "a" else 1.7,
                    mfc="none", mec="k", mew=0.45)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        save(fig, f"digitisation_check_{tag}")


# ---------------------------------------------------------------- profiles
def _profile_panel(ax, d, title, ylab=True):
    """One profile panel, plotted as SSR relative to the profile's own reference
    level so that the two thresholds sit at fixed, legible heights."""
    ref = d["ref"]
    g = 10.0 ** np.asarray(d["grid"], float)
    s = np.asarray(d["ssr"], float) / ref
    ok = np.isfinite(s) & (s < 1e6)
    lo, hi = d["ci_log10"]
    xlo = 10 ** lo if np.isfinite(lo) else g[ok].min()
    xhi = 10 ** hi if np.isfinite(hi) else g[ok].max()
    if xhi > xlo:
        ax.axvspan(xlo, xhi, color="#4c72b0", alpha=0.16, lw=0, zorder=1)
    ax.axhline(d["thr_chi2"] / ref, ls="--", color="0.40", lw=1.1, zorder=2)
    ax.axhline(d["thr_F"] / ref, ls=":", color="0.40", lw=1.1, zorder=2)
    ax.plot(g[ok], s[ok], "-", color="0.20", lw=1.7, zorder=3)
    ax.axvline(10 ** d["best_log10"], color="#c44e52", lw=1.3, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(g[ok].min(), g[ok].max())
    span = np.log10(g[ok].max() / g[ok].min())
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=3 if span > 4 else 4))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter())
    top = max(3.0 * d["thr_F"] / ref, min(float(np.nanmax(s[ok])), 60.0))
    ax.set_ylim(0.93, top)
    ax.set_yticks([t for t in (1, 2, 3, 4, 6) if t <= top])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, fontsize=10, pad=15)
    if ylab:
        ax.set_ylabel(r"SSR$\,/\,$SSR$_{\min}$", fontsize=8.5)
    ax.tick_params(labelsize=8)
    despine(ax)
    # classification above the axes, where it cannot cover the profile
    ax.text(0.5, 1.03, d["verdict"], transform=ax.transAxes, fontsize=8.5, ha="center", va="bottom",
            color="0.25")


def fig_profiles():
    """Every viral parameter of every SARS-CoV-2 fit, one row per participant."""
    P, K = J("identifiability.json")["profile"], J("fit_kinetic.json")[COVID]
    pids = sorted(K, key=int)
    names = FK.NAMES + ["c", "k"]
    for part, sel in (("a", pids[:6]), ("b", pids[6:])):
        fig, axes = plt.subplots(len(sel), 6, figsize=(12.6, 2.1 * len(sel)))
        for i, pid in enumerate(sel):
            for j, nm in enumerate(names):
                d = P[pid][nm]
                t = SYM[nm] + (r"$^{\dagger}$" if d["fixed_in_fit"] else "") + f"  (P{pid})"
                _profile_panel(axes[i, j], d, t, ylab=(j == 0))
        fig.tight_layout(w_pad=1.0, h_pad=1.3)
        save(fig, f"profiles_covid_{part}")


# ---------------------------------------------------------------- cold studies, pooled
def fig_kinetic_cold():
    """Pooled kinetic fits to the cold study groups."""
    K = J("fit_kinetic.json")
    fig, axes = plt.subplots(2, 4, figsize=(12.9, 6.0))
    for j, g in enumerate(GROUPS):
        f = K[g]
        d = load_cold(g)
        post = d[d.day > 0]
        traj = FK.trajectories(f["log10_theta"])
        dr = np.array(f["draws"])
        idx = np.random.default_rng(0).choice(len(dr), min(200, len(dr)), replace=False)
        C = np.array([np.log10(np.maximum(FK.trajectories(dr[i, :4])["V"], 1e-30)) for i in idx])
        ax = axes[0, j]
        m = post.groupby("day").titer.agg(["mean", "sem"])
        plot_panel(ax, FK.GRID, np.log10(np.maximum(traj["V"], 1e-30)), m.index, m["mean"],
                   ci_low=np.percentile(C, 2.5, axis=0), ci_high=np.percentile(C, 97.5, axis=0),
                   yerr=m["sem"], ylabel=LOGV if j == 0 else "", show_legend=(j == 0))
        ax.axhline(TITER_LODS[g], color="0.6", lw=1.0, ls=":")
        ax.set_xlim(0, 6.5); ax.set_ylim(-0.25, 4.6)
        ax.set_title(f"{g}, $N = {f['N']}$", fontsize=12, fontweight="bold", pad=6)
        ax2 = axes[1, j]
        s = d[d.day > 0].groupby("day").jackson_adj.agg(["mean", "sem"])
        for form in FK.FORMS:
            sy = f["symptoms"][form]
            ax2.plot(FK.GRID, FK.symptom_curve(FK.drives(traj, form, sy.get("q", 1.0)), sy["a"],
                                               sy["gamma"]),
                     "-", color=FCOL[form], lw=1.6, label=FLAB[form], zorder=3)
        ax2.errorbar(s.index, s["mean"], yerr=s["sem"], fmt="o", ms=6.5, capsize=3, color="#E53935",
                     zorder=5)
        ax2.set_xlim(0, 6.5); ax2.set_ylim(0, 9.5)
        ax2.set_xlabel("Time (days)")
        if j == 0:
            ax2.set_ylabel("Mean Symptom Score")
            ax2.legend(fontsize=8.5, framealpha=0.7, loc="upper left")
        despine(ax2)
    fig.tight_layout(w_pad=1.4)
    save(fig, "kinetic_cold")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["digitisation", "profiles", "kinetic_cold"]
    for t in todo:
        try:
            globals()[f"fig_{t}"]()
        except FileNotFoundError as e:
            print(f"  skip {t}: {e}")
        except Exception as e:
            print(f"  FAILED {t}: {type(e).__name__}: {e}")
