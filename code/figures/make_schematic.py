# model diagram
import os
import numpy as np
import matplotlib
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Circle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(PROJECT, "results", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "cm"})

TARGET      = "#5B9BD5"; TARGET_N   = "#1F4E8C"
ECLIPSE     = "#8FBF6A"; ECLIPSE_N  = "#C9E4A6"
INFECTED    = "#0B7A2E"; INFECTED_N = "#41E256"
VIRION      = "#5FD92B"; VIRION_E   = "#2E8B12"
SYMPTOM     = "#F2A541"; SYMPTOM_N  = "#FBD9A0"
INK         = "#111111"; ALT = "#8a8a8a"


def blob(ax, cx, cy, rx, ry, face, edge, seed=0, lw=2.0, z=2, harmonics=(3, 5, 7)):
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    r = np.ones_like(th)
    for n in harmonics:
        r += rng.uniform(0.06, 0.15) * np.cos(n * th + rng.uniform(0, 2 * np.pi))
    x, y = cx + rx * r * np.cos(th), cy + ry * r * np.sin(th)
    ax.add_patch(Polygon(np.column_stack([x, y]), closed=True, facecolor=face,
                         edgecolor=edge, linewidth=lw, zorder=z, joinstyle="round"))


def virion(ax, cx, cy, r=0.085, z=4):
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        ax.plot([cx + r * 0.95 * np.cos(a), cx + r * 1.5 * np.cos(a)],
                [cy + r * 0.95 * np.sin(a), cy + r * 1.5 * np.sin(a)],
                color=VIRION_E, lw=1.5, solid_capstyle="round", zorder=z)
        ax.add_patch(Circle((cx + r * 1.55 * np.cos(a), cy + r * 1.55 * np.sin(a)),
                            r * 0.19, facecolor=VIRION_E, edgecolor="none", zorder=z))
    ax.add_patch(Circle((cx, cy), r, facecolor=VIRION, edgecolor=VIRION_E,
                        linewidth=1.3, zorder=z + 1))
    rng = np.random.default_rng(int(abs(cx * 977 + cy * 131)))
    for _ in range(5):
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.55) * r
        ax.add_patch(Circle((cx + rr * np.cos(a), cy + rr * np.sin(a)), r * 0.16,
                            facecolor=VIRION_E, edgecolor="none", alpha=0.75, zorder=z + 2))


def arrow(ax, a, b, label=None, rad=0.0, lw=2.6, off=(0, 0.16), fs=20, z=6,
          color=INK, ms=26):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}",
                                 arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                                 color=color, zorder=z, shrinkA=0, shrinkB=0,
                                 joinstyle="miter", capstyle="butt"))
    if label:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label,
                ha="center", va="center", fontsize=fs, color=color, zorder=z + 1)


def box(ax, cx, cy, w, h, text, fs=19):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor="#F4F4F4", edgecolor=INK, linewidth=1.8, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.25)


fig, ax = plt.subplots(figsize=(13.6, 10.6))

# A: symptom compartment driven by the measured viral load
Y = 9.05
box(ax, 2.05, Y, 3.0, 1.05, "Measured viral\nload $V_i(t)$")
box(ax, 6.20, Y, 1.9, 1.05, "Input")
box(ax, 6.20, Y - 1.55, 2.6, 0.8, "Mean of the group", fs=17)
arrow(ax, (3.65, Y), (5.15, Y), r"$\lambda\,V_i^{\,q}$", off=(0, 0.34))
arrow(ax, (6.20, Y - 1.12), (6.20, Y - 0.58), r"$1-\lambda$", off=(0.78, 0.0), ms=22)
arrow(ax, (7.25, Y), (8.80, Y), r"$a_i$", off=(0, 0.30))
blob(ax, 9.70, Y, 0.78, 0.50, SYMPTOM, SYMPTOM, seed=31, harmonics=(2, 3, 5))
blob(ax, 9.70, Y, 0.46, 0.27, SYMPTOM_N, "#FFFFFF", seed=37, lw=1.8, z=3, harmonics=(2, 3))
ax.text(9.70, Y, r"$S_i$", ha="center", va="center", fontsize=22, color=INK, zorder=5)
ax.text(9.70, Y - 0.98, "Symptoms", ha="center", va="bottom", fontsize=21, color=INK)
arrow(ax, (10.60, Y), (12.00, Y), r"$\gamma$", off=(0, 0.30))
ax.text(0.35, 9.95, "A", ha="left", va="top", fontsize=24, fontweight="bold", color=INK)
ax.text(0.35, 6.55, "B", ha="left", va="top", fontsize=24, fontweight="bold", color=INK)

blob(ax, 1.25, 3.95, 0.62, 0.50, TARGET, TARGET, seed=3)
blob(ax, 1.38, 3.98, 0.33, 0.26, TARGET_N, "#DCE9F7", seed=9, lw=1.8, z=3)
ax.text(1.25, 4.82, "Target", ha="center", va="bottom", fontsize=21, color=INK)

blob(ax, 4.05, 3.95, 0.56, 0.46, ECLIPSE, ECLIPSE, seed=11)
blob(ax, 4.17, 3.98, 0.30, 0.24, ECLIPSE_N, "#FFFFFF", seed=5, lw=1.8, z=3)
ax.text(4.05, 4.82, "Eclipse", ha="center", va="bottom", fontsize=21, color=INK)

blob(ax, 7.05, 3.95, 0.62, 0.50, INFECTED, INFECTED, seed=17)
blob(ax, 7.18, 3.98, 0.33, 0.26, INFECTED_N, "#FFFFFF", seed=23, lw=1.8, z=3)
ax.text(7.05, 4.82, "Infected", ha="center", va="bottom", fontsize=21, color=INK)

for (vx, vy) in [(9.35, 2.55), (10.00, 2.85), (10.55, 2.45), (9.75, 2.05),
                 (10.35, 1.90), (9.15, 1.95), (10.85, 3.00)]:
    virion(ax, vx, vy)
ax.text(10.0, 1.30, "Virus", ha="center", va="bottom", fontsize=21, color=INK)

blob(ax, 5.20, 0.95, 0.78, 0.50, SYMPTOM, SYMPTOM, seed=31, harmonics=(2, 3, 5))
blob(ax, 5.20, 0.95, 0.46, 0.27, SYMPTOM_N, "#FFFFFF", seed=37, lw=1.8, z=3, harmonics=(2, 3))
ax.text(5.20, 0.95, r"$S$", ha="center", va="center", fontsize=22, color=INK, zorder=5)
ax.text(5.20, 0.02, "Symptoms", ha="center", va="bottom", fontsize=21, color=INK)

arrow(ax, (2.05, 3.95), (3.32, 3.95), r"$\beta$", off=(0, -0.34))
arrow(ax, (4.75, 3.95), (6.28, 3.95), r"$k$", off=(0, 0.30))
arrow(ax, (7.80, 3.95), (9.05, 3.95), r"$\delta$", off=(0, 0.30))
arrow(ax, (7.55, 3.42), (9.00, 2.75), r"$p$", off=(0.10, 0.32))
arrow(ax, (11.15, 2.40), (12.25, 2.40), r"$c$", off=(0, 0.30))

ax.add_patch(FancyArrowPatch(path=Path([(10.25, 3.30), (9.6, 6.75), (2.72, 7.05), (2.70, 4.12)],
                                       [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                             arrowstyle="-|>", mutation_scale=26, linewidth=3.0,
                             color=INK, zorder=6, shrinkA=0, shrinkB=0))

arrow(ax, (4.15, 3.38), (4.85, 1.55), r"$a_E$", off=(-0.38, 0.05))
arrow(ax, (6.75, 3.35), (5.65, 1.55), r"$a_I$", off=(0.40, 0.05))
arrow(ax, (8.95, 2.05), (6.12, 1.05), r"$a_V$", off=(0.10, -0.36), color=ALT)
arrow(ax, (4.35, 0.95), (2.95, 0.95), r"$\gamma$", off=(0, 0.30))

ax.set_xlim(0.3, 12.5)
ax.set_ylim(-0.15, 10.0)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"model_schematic.{ext}"),
                dpi=300, bbox_inches="tight", facecolor="white")
print("saved model_schematic.pdf/.png")
