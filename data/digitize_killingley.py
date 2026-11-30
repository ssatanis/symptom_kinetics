"""Read the individual SARS-CoV-2 challenge data of Killingley et al. (2022).

The preprint (Research Square rs-1121993/v1, CC BY 4.0) ships Extended
Figure 4 as two vector PDFs: panel a (participants 1-6, remdesivir) and
panel b (participants 7-18). Every data point is a vertex of a coloured
polyline, so values come straight from the drawing commands.

  red solid     nose qPCR       log10 copies/mL
  red dashed    nose culture    log10 FFU/mL
  blue solid    throat qPCR     log10 copies/mL
  blue dashed   throat culture  log10 FFU/mL
  green         daily total symptom score

Calibration
  y  tick marks on the left axis (viral load) or right axis (symptoms),
     each paired with its printed label.
  x  the main x axis segment runs between two break marks from day -2 to
     day 19. The day 0 tick and the label centres are used as checks.
Points past the axis break (the day 28 follow up) are dropped.

Each vertex is also matched to a filled marker of the same colour, so a
vertex without a marker (or the reverse) is reported. A marker whose own line
has a gap at that point (two nose qPCR zeros that coincide with a culture
marker, and the throat culture points of one participant) is added from the
marker itself.
"""
import csv
import re
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "killingley"
OUT = ROOT / "data" / "killingley"
FILES = ["extended_fig4a.pdf", "extended_fig4b.pdf"]

RED = (0.94, 0.26, 0.17)
BLUE = (0.14, 0.35, 0.66)
GREEN = (0.04, 0.43, 0.22)
X_LEFT, X_RIGHT = -2.0, 19.0


def same(c, ref, tol=0.04):
    return c is not None and len(c) == 3 and all(abs(a - b) < tol for a, b in zip(c, ref))


def is_black(c):
    return c is not None and len(c) == 3 and max(c) < 0.05


def solid(d):
    return d.get("dashes") in (None, "[] 0")


def black_segments(drawings):
    segs = []
    for d in drawings:
        if d["type"] == "s" and is_black(d.get("color")) and solid(d):
            for it in d["items"]:
                if it[0] == "l":
                    segs.append((it[1].x, it[1].y, it[2].x, it[2].y))
    return np.array(segs)


def numbers(page):
    out = []
    for w in page.get_text("words"):
        s = w[4].replace("−", "-")
        if re.fullmatch(r"-?\d+", s):
            out.append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, int(s)))
    return out


def find_panels(segs):
    vert = segs[(np.abs(segs[:, 0] - segs[:, 2]) < 0.05) & (np.abs(segs[:, 1] - segs[:, 3]) > 60)]
    vert = sorted([(v[0], min(v[1], v[3]), max(v[1], v[3])) for v in vert], key=lambda v: (round(v[2]), v[0]))
    panels, used = [], set()
    for i, a in enumerate(vert):
        if i in used:
            continue
        # right axis: nearest vertical line to the right with the same extent
        best = None
        for j, b in enumerate(vert):
            if j != i and j not in used and 30 < b[0] - a[0] < 140 and abs(b[2] - a[2]) < 2:
                best = j if best is None or b[0] < vert[best][0] else best
        if best is not None:
            used |= {i, best}
            b = vert[best]
            panels.append(dict(x0=a[0], x1=b[0], ytop=min(a[1], b[1]), ybot=max(a[2], b[2])))
    return panels


def participant_ids(page, panels):
    words = page.get_text("words")
    titles = []
    for i, w in enumerate(words[:-1]):
        if w[4] == "Participant":
            titles.append(((w[0] + words[i + 1][2]) / 2, w[3], int(words[i + 1][4])))
    for p in panels:
        cx = (p["x0"] + p["x1"]) / 2
        above = [t for t in titles if 0 <= p["ytop"] - t[1] < 40 and abs(t[0] - cx) < 60]
        p["pid"] = min(above, key=lambda t: p["ytop"] - t[1])[2] if above else None


def y_calibration(segs, nums, p, side):
    """Pair each labelled tick on one vertical axis with its label."""
    axis = p["x0"] if side == "left" else p["x1"]
    h = segs[(np.abs(segs[:, 1] - segs[:, 3]) < 0.05) & (np.abs(segs[:, 0] - segs[:, 2]) < 4)]
    tick_y = []
    for s in h:
        lo, hi = min(s[0], s[2]), max(s[0], s[2])
        if (abs(hi - axis) < 0.4 if side == "left" else abs(lo - axis) < 0.4) and hi - lo > 0.3:
            if p["ytop"] - 1 <= s[1] <= p["ybot"] + 1:
                tick_y.append(s[1])
    tick_y = np.unique(np.round(tick_y, 3))
    labels = [n for n in nums if (0 < axis - n[0] < 12 if side == "left" else 0 < n[0] - axis < 12)
              and p["ytop"] - 4 <= n[1] <= p["ybot"] + 4]
    pairs = []
    for n in labels:
        t = tick_y[np.argmin(np.abs(tick_y - n[1]))]
        if abs(t - n[1]) < 1.5:
            pairs.append((t, n[2]))
    pairs = np.array(sorted(set(pairs)), float)
    a, b = np.polyfit(pairs[:, 0], pairs[:, 1], 1)
    res = np.abs(np.polyval([a, b], pairs[:, 0]) - pairs[:, 1]).max()
    return a, b, float(res), len(pairs)


def x_calibration(segs, nums, p):
    """Map the main x axis segment onto [X_LEFT, X_RIGHT] and check it."""
    yb = p["ybot"]
    h = segs[(np.abs(segs[:, 1] - segs[:, 3]) < 0.05) & (np.abs(segs[:, 1] - yb) < 0.6)]
    h = [(min(s[0], s[2]), max(s[0], s[2])) for s in h if p["x0"] - 1 <= min(s[0], s[2]) <= p["x1"]]
    lo, hi = max(h, key=lambda s: s[1] - s[0])
    a = (X_RIGHT - X_LEFT) / (hi - lo)
    b = X_LEFT - a * lo
    # check 1: the day 0 tick, a short vertical line under the axis
    v = segs[(np.abs(segs[:, 0] - segs[:, 2]) < 0.05) & (np.abs(segs[:, 1] - segs[:, 3]) < 2.5)]
    zero = [s[0] for s in v if abs(min(s[1], s[3]) - yb) < 0.05 and lo + 1 < s[0] < hi - 1]
    tick_err = float(min(abs(a * z + b) for z in zero)) if zero else np.nan
    # check 2: label centres 0..18 (text placement is only good to ~0.2 day)
    lab = [n for n in nums if 0 < n[1] - yb < 12 and lo - 2 <= n[0] <= hi and 0 <= n[2] <= 18]
    lab_err = float(max(abs(a * n[0] + b - n[2]) for n in lab))
    return a, b, hi, tick_err, lab_err, len(lab)


def markers(drawings, colour, box, shape=None):
    """Filled markers of one colour; shape is "square" (qPCR, throat) or "circle"."""
    x0, x1, ytop, ybot = box
    out = []
    for d in drawings:
        if d["type"] in ("f", "fs") and same(d.get("fill"), colour):
            r = d["rect"]
            kind = "square" if d["items"][0][0] == "re" else "circle"
            if r.width < 3.5 and r.height < 3.5 and (shape is None or kind == shape):
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                if x0 - 1 <= cx <= x1 and ytop - 2 <= cy <= ybot + 2:
                    out.append((cx, cy))
    return np.array(out).reshape(-1, 2)


def vertices(drawings, colour, want_solid, box):
    x0, x1, ytop, ybot = box
    pts = set()
    for d in drawings:
        if d["type"] != "s" or not same(d.get("color"), colour) or solid(d) != want_solid:
            continue
        for it in d["items"]:
            if it[0] == "l":
                for q in (it[1], it[2]):
                    if x0 - 1 <= q.x <= x1 and ytop - 2 <= q.y <= ybot + 2:
                        pts.add((round(q.x, 3), round(q.y, 3)))
    return np.array(sorted(pts)).reshape(-1, 2)


def matched(a, b, tol=0.35):
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), bool)
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return d.min(1) < tol


def doubled(mk, tol=0.35):
    """Positions at which two markers of the same colour are drawn."""
    out = []
    for i in range(len(mk)):
        d = np.hypot(mk[:, 0] - mk[i, 0], mk[:, 1] - mk[i, 1])
        j = np.where(d < tol)[0]
        if len(j) >= 2 and j[0] == i:
            out.append(mk[i])
    return np.array(out).reshape(-1, 2)


def extract():
    rows, checks = [], []
    for fname in FILES:
        page = pymupdf.open(RAW / fname)[0]
        drawings = page.get_drawings()
        segs = black_segments(drawings)
        nums = numbers(page)
        panels = find_panels(segs)
        participant_ids(page, panels)
        vl = [p for p in panels if p["pid"] is not None]
        for p in vl:
            p["kind"] = "vl"
        sy = [p for p in panels if p["pid"] is None]
        for s in sy:  # each symptom panel sits under its viral load panel
            above = [v for v in vl if abs(v["x0"] - s["x0"]) < 3 and v["ybot"] < s["ytop"]]
            s["pid"] = max(above, key=lambda v: v["ybot"])["pid"]
            s["kind"] = "symptom"
        for p in vl + sy:
            ax, bx, xend, tick_err, lab_err, nlab = x_calibration(segs, nums, p)
            side = "left" if p["kind"] == "vl" else "right"
            ay, by, ry, ny = y_calibration(segs, nums, p, side)
            box = (p["x0"], xend, p["ytop"], p["ybot"])
            if p["kind"] == "vl":
                series = [("nose_pcr", RED, True), ("nose_culture", RED, False),
                          ("throat_pcr", BLUE, True), ("throat_culture", BLUE, False)]
            else:
                series = [("symptom", GREEN, True)]
            unmatched_marks = 0
            for colour in {s[1] for s in series}:
                mk = markers(drawings, colour, box)
                allv = np.vstack([vertices(drawings, colour, sol, box) for _, c, sol in series if c == colour]
                                 + ([markers(drawings, colour, box, "circle")] if colour == BLUE else []))
                unmatched_marks += int((~matched(mk, allv)).sum())
            orphan_vertices = 0
            for name, colour, sol in series:
                v = vertices(drawings, colour, sol, box)
                mk = markers(drawings, colour, box)
                orphan_vertices += int((~matched(v, mk)).sum())
                if name == "throat_culture":
                    # a gap in the dashed line leaves circles with no vertex;
                    # throat culture is the only blue circle, so add them back
                    circ = markers(drawings, colour, box, "circle")
                    v = np.vstack([v, circ[~matched(circ, v)]])
                if name == "nose_pcr":
                    # both nose series use the same red marker. Where two red
                    # markers coincide but only the culture line has a vertex,
                    # the second marker is a nose qPCR point at a gap in its line
                    dash = vertices(drawings, colour, False, box)
                    twice = doubled(mk)
                    if len(twice):
                        v = np.vstack([v, twice[~matched(twice, v) & matched(twice, dash)]])
                for x, y in v:
                    val = ay * y + by
                    if name == "symptom":
                        val = round(val)  # daily totals of integer item scores
                    rows.append(dict(participant=p["pid"], series=name,
                                     day=round(ax * x + bx, 3), value=round(val, 3) + 0.0))
            checks.append(dict(participant=p["pid"], panel=p["kind"], file=fname,
                               ax=ax, bx=bx, ay=ay, by=by, y_labels=ny,
                               y_residual=round(ry, 4), day0_tick_error=round(tick_err, 4),
                               x_label_error=round(lab_err, 3), x_labels=nlab,
                               markers_without_vertex=unmatched_marks,
                               vertices_without_marker=orphan_vertices))
    return rows, checks


def main():
    rows, checks = extract()
    OUT.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["participant"], r["series"], r["day"]))
    with open(OUT / "killingley_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    checks.sort(key=lambda c: (c["participant"], c["panel"]))
    with open(OUT / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    print(f"{len(rows)} points from {len(checks)} panels")
    print("max y residual", max(c["y_residual"] for c in checks))
    print("max day-0 tick error", np.nanmax([c["day0_tick_error"] for c in checks]))
    print("max label error", max(c["x_label_error"] for c in checks))
    print("markers without vertex", sum(c["markers_without_vertex"] for c in checks),
          "vertices without marker", sum(c["vertices_without_marker"] for c in checks))


if __name__ == "__main__":
    main()
