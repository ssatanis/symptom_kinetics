import numpy as np
from matplotlib.ticker import (LogLocator, NullFormatter, NullLocator,
                               MaxNLocator, FuncFormatter, FixedLocator)

RC = {
    # Springer Nature requires fonts to be embedded; matplotlib's default
    # pdf.fonttype 3 emits Type 3 fonts, which publishers reject and which
    # render poorly on screen. 42 selects TrueType and embeds it.
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
}


def _fmt(v):
    return f'{v:.3g}'


def tidy_log(ax, lo, hi, which='x', maxticks=4, margin=0.12):
    # matplotlib labels minor ticks whenever a log axis spans under a decade,
    # and those labels collide in small panels. use few major ticks, never
    # label minors, and keep ticks away from the panel edges so the outermost
    # label cannot run into the neighbouring panel. LogLocator has no prune
    # option, so do the pruning by hand.
    axis = ax.xaxis if which == 'x' else ax.yaxis
    axis.set_minor_formatter(NullFormatter())
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0 or hi <= lo:
        return
    span = np.log10(hi / lo)
    edge = margin * span
    if span >= 1.5:
        locs = [v for v in LogLocator(base=10.0, numticks=maxticks).tick_values(lo, hi)
                if lo < v < hi]
        keep = [v for v in locs
                if np.log10(v / lo) > edge and np.log10(hi / v) > edge]
        if len(keep) >= 2:
            axis.set_minor_locator(LogLocator(base=10.0,
                                              subs=tuple(np.arange(2, 10)),
                                              numticks=maxticks * 8))
            axis.set_major_locator(FixedLocator(keep))
            return
    # narrow span, or pruning left too few ticks: two interior ticks with plain
    # labels. three collide once a panel is narrower than about two inches,
    # which is where these profile grids sit.
    t = np.geomspace(lo, hi, 4)[1:-1]
    axis.set_minor_locator(NullLocator())
    axis.set_major_locator(FixedLocator(t))
    axis.set_major_formatter(FuncFormatter(lambda v, p: _fmt(v)))


def tidy_linear(ax, which='x', n=4, prune='both'):
    axis = ax.xaxis if which == 'x' else ax.yaxis
    axis.set_major_locator(MaxNLocator(nbins=n, prune=prune))
    axis.set_major_formatter(FuncFormatter(lambda v, p: _fmt(v)))


def despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def corner_note(ax, text, loc='upper right', fs=8.5):
    va, ha = ('top', 'right') if 'right' in loc else ('top', 'left')
    x, y = (0.96, 0.94) if 'right' in loc else (0.04, 0.94)
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, va=va, ha=ha,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.75', alpha=0.9))
