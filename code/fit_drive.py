# symptoms w/ memory: dS/dt = a_i*X - gamma*S, X built from V^q (r * limit^q below the assay limit)
import os, warnings
import numpy as np
from itertools import combinations
from model import response
from common import (GROUPS, COVID, ALL_GROUPS, SEED, TITER_LODS, QPCR_LLOQ, QPCR_BELOW, MIN_SHED_DAYS,
                    load_cold, load_covid, covid_daily, aicc, polish, diff_distribution, save)
warnings.filterwarnings("ignore")

QS = np.logspace(-2, np.log10(3.0), 61)
GS = np.logspace(-2, 2, 97)
RS = np.linspace(0.0, 1.0, 11)
LS = np.linspace(0.0, 1.0, 11)
QC, GC, RC = QS[::2], GS[::2], RS[::2]
EPS = 1e-6
CYTO = {"RV39 (PCS3)": ["il6", "il8", "il1b", "tnfa", "ifna"],
        "H1N1 (PMBC)": ["il6", "il1b", "tnfa", "ifna"]}


# weights that give the input at time tq from the samples taken at ts
def weights(tq, ts, interp="linear"):
    w = np.zeros(len(ts))
    j = int(np.searchsorted(ts, tq))
    if interp == "previous":
        w[max(j - 1, 0)] = 1.0
    elif interp == "next":
        w[min(j, len(ts) - 1)] = 1.0
    elif j == 0:
        w[0] = 1.0
    elif j == len(ts):
        w[-1] = 1.0
    else:
        f = (tq - ts[j - 1]) / (ts[j] - ts[j - 1])
        w[j - 1], w[j] = 1.0 - f, f
    return w


# one group on a common time grid. people = list of (id, sample times, log10 values, below limit, score times, scores),
# with the time of inoculation as the first sample. window > 0: a score is the mean of S over the window before it
def build(people, top, lod, interp="linear", step0=False, window=0.0):
    N, m = len(people), max(len(p[1]) for p in people)
    tout = np.unique(np.concatenate([p[4] for p in people]))
    extra = [] if interp == "linear" else [np.concatenate([p[1] for p in people]) + EPS]
    if window:
        extra.append(np.maximum(tout - window, 0.0))
    t = np.unique(np.concatenate([p[1] for p in people] + [tout] + extra))
    P, logv, below = np.zeros((N, len(t), m)), np.zeros((N, m)), np.zeros((N, m), bool)
    S, W = np.zeros((N, len(tout))), np.zeros((N, len(tout)))
    for i, (_, ts, lv, low, to, s) in enumerate(people):
        k = len(ts)
        P[i, :, :k] = [weights(x, ts, interp) for x in t]
        logv[i, :k], below[i, 1:k] = lv, low[1:]
        j = np.searchsorted(tout, to)
        S[i, j], W[i, j] = s, 1.0
    if step0:
        P[:, :, 1] += P[:, :, 0]
        P[:, :, 0] = 0.0
    if all(len(p[1]) == m and np.array_equal(p[1], people[0][1]) for p in people):
        P = P[:1]
    b = dict(ids=np.array([p[0] for p in people]), t=t, P=P, logv=logv, below=below,
             out=np.searchsorted(t, tout), tout=tout, S=S, W=W, top=float(top), lod=float(lod),
             N=N, n=int(W.sum()))
    if window:
        b["lo"] = np.searchsorted(t, np.maximum(tout - window, 0.0))
    return b


# tau = time from the nasal wash to the rating of the same day (cold studies)
def load(group, signals=(), min_shed=MIN_SHED_DAYS, score="jackson_adj", daily=False, untreated=False,
         tau=0.0, **kw):
    if group == COVID:
        d = load_covid(untreated_only=untreated)
        v = d[d.series == "nose_pcr"].sort_values("t")
        people = []
        for pid, g in covid_daily(d).groupby("participant"):
            tout = g.sday.values.astype(float) - 1.0 / 12.0
            w = v[v.participant == pid]
            ts, lv = (tout, g.logv.values) if daily else (w.t.values, w.value.values)
            low = lv < QPCR_LLOQ if daily else lv <= QPCR_BELOW + 1e-6
            people.append((int(pid), np.r_[0.0, ts], np.r_[0.0, lv], np.r_[False, low], tout,
                           g.symptom.values.astype(float)))
        return build(people, max(p[2].max() for p in people), QPCR_LLOQ, **kw)
    d = load_cold(group, min_shed)
    if signals:
        ok = d.groupby("subject")[list(signals)].apply(lambda g: g.notna().all().all())
        d = d[d.subject.isin(ok.index[ok])]
    ids = np.unique(d.subject)
    days = np.sort(d.day.unique()).astype(float)
    wide = lambda col: d.pivot(index="subject", columns="day", values=col).loc[ids].values
    V = np.nan_to_num(wide("titer"), nan=0.0)
    Sc = wide(score)
    ts = np.r_[days[0], days[1:] - tau]
    b = build([(i, ts, V[k], V[k] <= 0, days[1:], Sc[k, 1:]) for k, i in enumerate(ids)],
              V.max(), TITER_LODS[group], **kw)
    b["X"] = {s: wide(s) for s in signals}
    return b


def to_grid(b, A):
    return A @ b["P"][0].T if len(b["P"]) == 1 else np.einsum("nts,ns->nt", b["P"], A)


# input from the quantified samples, and the indicator of samples below the limit, on the time grid
def parts(b, q):
    D = np.where(b["below"], 0.0, 10.0 ** (q * (b["logv"] - b["top"])))
    D[:, 0] = 0.0
    return to_grid(b, D), to_grid(b, b["below"].astype(float))


def below_level(b, q):
    return 10.0 ** (q * (b["lod"] - b["top"]))


# model at the score times: S itself, or its mean over the recall window (from the integral of dS/dt = X - gamma S)
def observe(b, X, g):
    S = X if g is None else response(b["t"], X, g)
    o = b["out"]
    if "lo" not in b:
        return S[:, o]
    t, lo = b["t"], b["lo"]
    c = np.concatenate([np.zeros((len(X), 1)), np.cumsum(0.5 * np.diff(t) * (X[:, 1:] + X[:, :-1]), axis=1)], axis=1)
    I = c[:, o] - c[:, lo]
    if g is not None:
        I = (I - S[:, o] + S[:, lo]) / g
    return I / (t[o] - t[lo])


# model curves at the score times. lam < 1 shrinks each person's input toward the group mean
def curves(b, q, g, r, lam=1.0, w=None):
    D, M = parts(b, q)
    X = D + r * below_level(b, q) * M
    R = observe(b, X, g)
    if lam != 1.0:
        w = np.ones(b["N"]) if w is None else w
        R = lam * R + (1.0 - lam) * (w @ R) / w.sum()
    return R * b["W"]


def _ssr(R, S):
    rr = np.sum(R * R, axis=1)
    a = np.where(rr > 0, np.maximum(np.sum(R * S, axis=1) / np.where(rr > 0, rr, 1.0), 0.0), 0.0)
    return np.sum((a[:, None] * R - S) ** 2, axis=1), a


def total(b, q, g, r, lam=1.0):
    f, a = _ssr(curves(b, q, g, r, lam), b["S"])
    return float(f.sum()), a.tolist()


# model curves of every person on a (q, gamma, r) grid; gamma = None is the model w/o memory
def curve_grid(b, qs, gs, rs, mask=True):
    o, W = b["out"], (b["W"] if mask else 1.0)
    M = parts(b, 1.0)[1]
    gl = [None] if gs is None else list(gs)
    RM = [observe(b, M, g) for g in gl]
    out = np.empty((len(qs), len(RM), len(rs), b["N"], len(o)), np.float32)
    for iq, q in enumerate(qs):
        D, u = parts(b, q)[0], below_level(b, q)
        for ig in range(len(RM)):
            RD = observe(b, D, gl[ig])
            for ir, r in enumerate(rs):
                out[iq, ig, ir] = (RD + r * u * RM[ig]) * W
    return out


# ssr per person on the grid, so that the bootstrap over people is just re-summing
def ssr_grid(R, S):
    rr = np.einsum("...nt,...nt->...n", R, R)
    rs = np.einsum("...nt,nt->...n", R, S)
    return np.sum(S * S, axis=1) - np.where(rr > 0, np.maximum(rs, 0.0) ** 2 / np.where(rr > 0, rr, 1.0), 0.0)


def refine(grid, vals, i, log=True):
    if i == 0 or i == len(grid) - 1:
        return float(grid[i])
    x, y = (np.log(grid[i - 1:i + 2]) if log else grid[i - 1:i + 2]), vals[i - 1:i + 2]
    den = (y[0] - 2 * y[1] + y[2])
    if den <= 0:
        return float(grid[i])
    z = x[1] + 0.5 * (x[1] - x[0]) * (y[0] - y[2]) / den
    return float(np.exp(z) if log else z)


def argmin_grid(tab, grids, logs):
    idx = np.unravel_index(np.argmin(tab), tab.shape)
    out = []
    for ax, (grid, lg) in enumerate(zip(grids, logs)):
        if len(grid) == 1:
            out.append(float(grid[0]))
            continue
        sl = list(idx)
        sl[ax] = slice(None)
        out.append(refine(grid, tab[tuple(sl)], idx[ax], lg))
    return out


# ssr of the model with the shrunken input, for every grid point and every lam, for people weights w
def shrunk_ssr(R, S, W, w, lams):
    m = np.tensordot(R, w, axes=([3], [0])) / w.sum()
    A, C = np.einsum("...nt,nt->...n", R, S), np.einsum("...nt,...nt->...n", R, R)
    B, E = np.einsum("...t,nt->...n", m, S), np.einsum("...nt,...t->...n", R, m)
    F = np.einsum("...t,nt->...n", m * m, W)
    ss = np.sum(S * S, axis=1)
    out = np.empty(R.shape[:3] + (len(lams),))
    for il, lam in enumerate(lams):
        rs = lam * A + (1 - lam) * B
        rr = lam * lam * C + 2 * lam * (1 - lam) * E + (1 - lam) ** 2 * F
        f = ss - np.where(rr > 0, np.maximum(rs, 0.0) ** 2 / np.where(rr > 0, rr, 1.0), 0.0)
        out[..., il] = f @ w
    return out


# a common time course scaled for each person, S_i(t) = a_i m(t), w/o any viral load
def template(S, W, w=None, iters=300):
    w = np.ones(len(S)) if w is None else w
    m = (w @ S) / np.maximum(w @ W, 1e-12) + 1e-9
    a = np.ones(len(S))
    for _ in range(iters):
        a = np.maximum(S @ m / np.maximum(W @ (m * m), 1e-12), 0.0)
        m = np.maximum((w * a) @ S / np.maximum((w * a * a) @ W, 1e-12), 0.0)
    return np.sum(W * (a[:, None] * m[None, :] - S) ** 2, axis=1), a, m


LO = np.array([np.log10(QS[0]), np.log10(GS[0]), 0.0, LS[0]])
HI = np.array([np.log10(QS[-1]), np.log10(GS[-1]), 1.0, LS[-1]])


# polish a grid minimum. z0 = (log10 q, log10 gamma, r, lam), free = indices that are searched
def fit(b, z0, free, memory=True):
    z0 = np.array(z0, float)

    def unpack(x):
        z = z0.copy()
        z[free] = x
        z = np.clip(z, LO, HI)
        return 10.0 ** z[0], (10.0 ** z[1] if memory else None), z[2], z[3]

    x, _ = polish(lambda x: total(b, *unpack(x))[0], z0[free], rounds=3, maxiter=800)
    q, g, r, lam = unpack(x)
    f, a = total(b, q, g, r, lam)
    K = b["N"] + len(free)
    out = dict(q=float(q), r=float(r), lam=float(lam), ssr=f, K=K, aicc=aicc(f, b["n"], K), a=a,
               r2=1.0 - f / b["ss0"])
    if memory:
        out.update(gamma=float(g), half_life=float(np.log(2) / g), delay=float(1.0 / g))
    return out


def start(tab, grids):
    idx = np.unravel_index(np.argmin(tab), tab.shape)
    return [g[i] for g, i in zip(grids, idx)]


def power_fits(b):
    S = b["S"]
    b["ss0"] = float(np.sum(b["W"] * (S - S.sum() / b["n"]) ** 2))
    dyn = ssr_grid(curve_grid(b, QS, GS, RS), S)
    sta = ssr_grid(curve_grid(b, QS, None, RS), S)[:, 0]
    Rc = curve_grid(b, QC, GC, RC)
    lq, lg = np.log10(QS), np.log10(GS)
    one = np.ones(b["N"])
    cal = shrunk_ssr(Rc, S, b["W"], one, LS)
    out = dict(N=b["N"], n=b["n"], top=b["top"], lod=b["lod"])
    q, r = start(sta.sum(-1), (lq, RS))
    out["static"] = fit(b, [q, 0.0, r, 1.0], [0, 2], memory=False)
    q, = start(sta.sum(-1)[:, :1], (lq,))
    out["static_r0"] = fit(b, [q, 0.0, 0.0, 1.0], [0], memory=False)
    q, g, r = start(dyn.sum(-1), (lq, lg, RS))
    out["memory"] = fit(b, [q, g, r, 1.0], [0, 1, 2])
    q, g = start(dyn.sum(-1)[:, :, 0], (lq, lg))
    out["memory_r0"] = fit(b, [q, g, 0.0, 1.0], [0, 1])
    q, g, r = start(cal[..., 0], (np.log10(QC), np.log10(GC), RC))
    out["mean_drive"] = fit(b, [q, g, r, 0.0], [0, 1, 2])
    q, g, r, lam = start(cal, (np.log10(QC), np.log10(GC), RC, LS))
    out["shrunk"] = fit(b, [q, g, r, lam], [0, 1, 2, 3])
    f = float(template(S, b["W"])[0].sum())
    K = b["N"] + S.shape[1] - 1
    out["template"] = dict(ssr=f, K=K, aicc=aicc(f, b["n"], K), r2=1.0 - f / b["ss0"])
    out["daicc"] = out["static"]["aicc"] - out["memory"]["aicc"]
    out["daicc_r0"] = out["memory_r0"]["aicc"] - out["memory"]["aicc"]
    return out, dyn, sta, Rc


def part_a(group, nboot, seed, **kw):
    b = load(group, **kw)
    out, dyn, sta, Rc = power_fits(b)
    N = b["N"]
    rng = np.random.default_rng(seed)
    draws, cmp = np.empty((nboot, 9)), np.empty((nboot, 5))
    n, il = b["n"], int(np.argmin(np.abs(LS - 1.0)))
    for k in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        dw, sw = dyn @ w, sta @ w
        draws[k, :3] = argmin_grid(dw, (QS, GS, RS), (True, True, False))
        draws[k, 3:5] = argmin_grid(sw, (QS, RS), (True, False))
        cal = shrunk_ssr(Rc, b["S"], b["W"], w, LS)
        draws[k, 5:] = argmin_grid(cal, (QC, GC, RC, LS), (True, True, False, False))
        tm = aicc(float(template(b["S"], b["W"], w, iters=60)[0] @ w), n, out["template"]["K"])
        sh = aicc(cal.min(), n, N + 4)
        cmp[k] = (tm - sh, aicc(cal[..., 0].min(), n, N + 3) - sh, aicc(cal[..., il].min(), n, N + 3) - sh,
                  tm - aicc(cal[..., il].min(), n, N + 3), aicc(sw.min(), n, N + 2) - aicc(dw.min(), n, N + 3))
    pc = lambda v: np.percentile(v, [2.5, 97.5]).tolist()
    names = ["q", "gamma", "r", "q_static", "r_static", "q_shrunk", "gamma_shrunk", "r_shrunk", "lam"]
    out["ci"] = {nm: pc(draws[:, j]) for j, nm in enumerate(names)}
    out["at_edge"] = dict(gamma=float(np.mean((draws[:, 1] <= GS[0] * 1.001) | (draws[:, 1] >= GS[-1] * 0.999))),
                          q=float(np.mean(draws[:, 0] <= QS[0] * 1.001)),
                          r0=float(np.mean(draws[:, 2] <= 0.0)), r1=float(np.mean(draws[:, 2] >= 1.0)),
                          lam0=float(np.mean(draws[:, 8] <= 0.0)), lam1=float(np.mean(draws[:, 8] >= 1.0)))
    out["draw_names"] = names
    out["draws"] = np.round(draws, 5).tolist()
    cn = ["template - shrunk", "mean - shrunk", "own - shrunk", "template - own", "no memory - own"]
    out["daicc_boot"] = {nm: dict(ci=pc(cmp[:, j]), frac_positive=float(np.mean(cmp[:, j] > 0)))
                         for j, nm in enumerate(cn)}
    return out


def cyto_drive(C, q=None):
    x = np.log10(C + 1.0) if q is None else (C / np.nanmax(C)) ** q
    return np.maximum(x - x[:, :1], 0.0)


# virus and each cytokine as the input, w/ the person's own signal (lam = 1) or shrunk toward the group mean
def part_b(group, nboot, seed):
    b = load(group, signals=CYTO[group])
    t, o, S, W = b["t"], b["out"], b["S"], b["W"]
    N, n = b["N"], b["n"]
    one = np.ones(N)
    R, K = {}, {}
    R["virus, power"] = dict(memory=curve_grid(b, QC, GC, RC), static=curve_grid(b, QC, None, RC))
    K["virus, power"] = 2
    lin = lambda D: dict(memory=np.array([response(t, D, g)[:, o] for g in GC])[None, :, None],
                         static=D[:, o][None, None, None])
    for s in CYTO[group]:
        R[f"{s}, log"], K[f"{s}, log"] = lin(cyto_drive(b["X"][s])), 0
        Dq = [cyto_drive(b["X"][s], q) for q in QC]
        R[f"{s}, power"] = dict(memory=np.array([[response(t, D, g)[:, o] for g in GC] for D in Dq])[:, :, None],
                                static=np.array([D[:, o] for D in Dq])[:, None, None])
        K[f"{s}, power"] = 1
    lam1 = np.array([1.0])

    def scores(w):
        sc = {}
        for key in R:
            for kind in ("memory", "static"):
                k0 = N + K[key] + (kind == "memory")
                Rk = R[key][kind].astype(float)
                own = shrunk_ssr(Rk, S, W, w, lam1)[..., 0]
                cal = shrunk_ssr(Rk, S, W, w, LS)
                sc[(key, kind, "own")] = (own, k0)
                sc[(key, kind, "shrunk")] = (cal, k0 + 1)
        return sc

    full = scores(one)
    fits = {}
    for (key, kind, var), (tab, k) in full.items():
        idx = np.unravel_index(np.argmin(tab), tab.shape)
        f = dict(ssr=float(tab[idx]), K=k, aicc=aicc(float(tab[idx]), n, k))
        if tab.shape[0] > 1:
            f["q"] = float(QC[idx[0]])
        if kind == "memory":
            f["gamma"] = float(GC[idx[1]])
        if key == "virus, power":
            f["r"] = float(RC[idx[2]])
        if var == "shrunk":
            f["lam"] = float(LS[idx[3]])
        fits.setdefault(key, {}).setdefault(kind, {})[var] = f
    rng = np.random.default_rng(seed)
    wins = {"own": {}, "shrunk": {}}
    lam = {key: [] for key in R}
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        sc = scores(w)
        for var in wins:
            a = {f"{key}, {kind}": aicc(float(tab.min()), n, k)
                 for (key, kind, v), (tab, k) in sc.items() if v == var}
            best = min(a, key=a.get)
            wins[var][best] = wins[var].get(best, 0) + 1
        for key in R:
            tab = sc[(key, "memory", "shrunk")][0]
            lam[key].append(float(LS[np.unravel_index(np.argmin(tab), tab.shape)[3]]))
    for key in R:
        fits[key]["memory"]["shrunk"]["lam_ci"] = np.percentile(lam[key], [2.5, 97.5]).tolist()
    return dict(N=N, n=n, signals=CYTO[group], fits=fits, wins=wins, nboot=nboot)


if __name__ == "__main__":
    NB = int(os.environ.get("NBOOT", "1000"))
    print("=" * 96)
    print("SYMPTOMS DRIVEN BY A MEASURED SIGNAL")
    print("=" * 96)
    out = {"power": {}, "signals": {},
           "grid": dict(q=QS.tolist(), gamma=GS.tolist(), r=RS.tolist(), lam=LS.tolist())}

    print("\nPart A: dS/dt = a_i X - gamma S, X from V^q (r * limit^q when the sample is below the limit)")
    for gi, g in enumerate(ALL_GROUPS):
        r = part_a(g, NB, SEED + 300 + gi)
        out["power"][g] = r
        m, ci, s = r["memory"], r["ci"], r["shrunk"]
        print(f"  {g:16s} N = {r['N']:3d}, n = {r['n']:3d}   q = {m['q']:.3f} ({ci['q'][0]:.3f} - "
              f"{ci['q'][1]:.3f}), gamma = {m['gamma']:.3g} ({ci['gamma'][0]:.3g} - {ci['gamma'][1]:.3g}) "
              f"/day, r = {m['r']:.2f} ({ci['r'][0]:.2f} - {ci['r'][1]:.2f})")
        print(f"  {'':16s} AICc minus the model w/ memory: no memory {r['daicc']:.1f}, r = 0 "
              f"{r['daicc_r0']:.1f}, group-mean input {r['mean_drive']['aicc'] - m['aicc']:.1f}, shrunken "
              f"input {s['aicc'] - m['aicc']:.1f} (lam = {s['lam']:.2f}, {ci['lam'][0]:.2f} - "
              f"{ci['lam'][1]:.2f}; q = {s['q']:.3f}, gamma = {s['gamma']:.3g})")

    print("\n  gamma compared between groups, 1e5 random pairs of bootstrap replicates")
    cmp = {}
    for g1, g2 in combinations(ALL_GROUPS, 2):
        dd = diff_distribution(np.array(out["power"][g1]["draws"])[:, 1],
                               np.array(out["power"][g2]["draws"])[:, 1])
        cmp[f"{g1} | {g2}"] = dd
        print(f"    {g2} / {g1}: ratio {dd['ratio']['median']:.2f} ({dd['ratio']['ci'][0]:.2f} - "
              f"{dd['ratio']['ci'][1]:.2f}), p {'<' if dd['p_bounded'] else '='} {dd['p']:.3g}")
    out["gamma_comparisons"] = cmp

    print("\nPart B: virus and cytokines as the input")
    for gi, g in enumerate(CYTO):
        r = part_b(g, NB, SEED + 400 + gi)
        out["signals"][g] = r
        F = r["fits"]
        best = min(F[k][kind][v]["aicc"] for k in F for kind in F[k] for v in F[k][kind])
        print(f"  --- {g}: {r['N']} people, {r['n']} points; AICc minus the best model")
        for key in sorted(F, key=lambda k: F[k]["memory"]["shrunk"]["aicc"]):
            f = F[key]
            print(f"      {key:14s} no memory {f['static']['own']['aicc'] - best:7.1f}   memory "
                  f"{f['memory']['own']['aicc'] - best:7.1f}   memory, shrunken input "
                  f"{f['memory']['shrunk']['aicc'] - best:7.1f} (lam = {f['memory']['shrunk']['lam']:.2f})")
        print(f"      best model in {r['nboot']} bootstrap samples: {r['wins']}")
    save(out, "fit_drive.json")
