# extra figs: digitization check, profiles
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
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
from common import COVID, DATA, load_covid, J
from make_figures import save

sns.set_theme(style="ticks", context="paper", font_scale=1.15)
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm",
                     "savefig.bbox": "tight"})

SYM = {"beta": r"$\beta$", "delta": r"$\delta$", "p": "$p$", "V0": "$V(0)$", "c": "$c$", "k": "$k$"}


CROP = {"extended_fig4a.pdf": (14, 44, 582, 690), "extended_fig4b.pdf": (14, 36, 828, 494)}


def fig_digitisation():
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


def _profile_panel(ax, d, title, ylab=True):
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
    ax.text(0.5, 1.03, d["verdict"], transform=ax.transAxes, fontsize=8.5, ha="center", va="bottom",
            color="0.25")


def fig_profiles():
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


if __name__ == "__main__":
    todo = sys.argv[1:] or ["digitisation", "profiles"]
    for t in todo:
        try:
            globals()[f"fig_{t}"]()
        except FileNotFoundError as e:
            print(f"  skip {t}: {e}")
        except Exception as e:
            print(f"  FAILED {t}: {type(e).__name__}: {e}")
