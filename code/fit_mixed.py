# check w/ random effects: a_i log-normal across people, Gaussian or negative binomial scores,
# likelihood integrated over a_i by Gauss-Hermite quadrature
import os, sys, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2
import fit_drive as FD
from fit_drive import load, curves, template, QC, GC, LS
from common import ALL_GROUPS, polish, J, save
warnings.filterwarnings("ignore")

NODES = 21
FLOOR = 1e-3
KINDS = ("gaussian", "negative binomial")
ETA = np.linspace(-6.0, 6.0, 41)


def nodes(k):
    x, w = np.polynomial.hermite.hermgauss(k)
    return x, np.log(w) + x * x


X, LW = nodes(NODES)


# log-likelihood of each person's scores given the scale a (N x k). disp is sigma or the nb size
def given_a(R, S, W, a, disp, kind):
    if kind == "gaussian":
        n, rr, rs, ss = W.sum(1), np.sum(R * R, 1), np.sum(R * S, 1), np.sum(S * S, 1)
        Q = ss[:, None] - 2.0 * a * rs[:, None] + a * a * rr[:, None]
        return -0.5 * n[:, None] * np.log(2.0 * np.pi * disp ** 2) - Q / (2.0 * disp ** 2)
    m = R[:, :, None] * a[:, None, :] + FLOOR
    lp = (gammaln(S[:, :, None] + disp) - gammaln(disp) - gammaln(S + 1.0)[:, :, None]
          + disp * np.log(disp / (disp + m)) + S[:, :, None] * np.log(m / (disp + m)))
    return (lp * W[:, :, None]).sum(1)


# marginal log-likelihood w/ mean a_i R_ij, log a_i = mu + om * eta, eta ~ N(0, 1). the quadrature is
# centred and scaled on each person's own integrand
def loglik(R, S, W, mu, om, disp, kind, quad=None, passes=2, person=False):
    x, lw = (X, LW) if quad is None else quad
    f = lambda eta: given_a(R, S, W, np.exp(mu + om * eta), disp, kind) - 0.5 * eta * eta
    h = f(np.broadcast_to(ETA, (len(S), len(ETA))))
    p = np.exp(h - h.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    c = p @ ETA
    s = np.sqrt(np.maximum(p @ (ETA * ETA) - c * c, (0.4 * (ETA[1] - ETA[0])) ** 2))
    for k in range(passes):
        eta = c[:, None] + np.sqrt(2.0) * s[:, None] * x[None]
        v = f(eta) + lw[None]
        tot = logsumexp(v, axis=1)
        if k < passes - 1:
            p = np.exp(v - tot[:, None])
            c = np.sum(p * eta, 1)
            s = np.sqrt(np.maximum(np.sum(p * eta * eta, 1) - c * c, 1e-6))
    ll = tot + np.log(s) - 0.5 * np.log(np.pi)
    return ll if person else float(np.sum(ll))


XG, LWG = np.polynomial.hermite.hermgauss(15)
LWG = np.log(LWG) - 0.5 * np.log(np.pi)


# gamma also differs between people, log gamma_i ~ N(log gamma, omg^2), own viral load as the input
def loglik_gamma(b, z, omg, kind):
    ll = [loglik(curves(b, 10.0 ** z[0], 10.0 ** z[1] * np.exp(np.sqrt(2.0) * omg * x), z[2]), b["S"], b["W"],
                 z[4], np.exp(z[5]), np.exp(z[6]), kind, person=True) + lw for x, lw in zip(XG, LWG)]
    return float(np.sum(logsumexp(np.array(ll), axis=0)))


def fit_gamma(b, kind, zm, lm):
    free = [0, 1, 2, 4, 5, 6]

    def nll(x):
        z = unpack(zm, free, x[:-1])
        z[1] = np.clip(z[1], -1.5, 1.5)
        return -loglik_gamma(b, z, float(np.clip(np.exp(x[-1]), 1e-3, 2.0)), kind)

    best = (np.inf, None)
    for om0 in (0.1, 0.5, 1.0):
        x, f = polish(nll, np.r_[np.array(zm)[free], np.log(om0)], rounds=3, maxiter=2500, fatol=1e-8, xatol=1e-6)
        best = min(best, (f, tuple(x)), key=lambda v: v[0])
    x = np.array(best[1])
    z = unpack(zm, free, x[:-1])
    omg = float(np.clip(np.exp(x[-1]), 1e-3, 2.0))
    ll = max(-best[0], lm)
    out = entry(z, ll, 7)
    out.update(omega_gamma=omg if -best[0] > lm else 0.0, lr=2.0 * (ll - lm),
               p=float(0.5 * chi2.sf(max(2.0 * (ll - lm), 0.0), 1)),
               delay_quartiles=(1.0 / (10.0 ** z[1] * np.exp(0.6745 * omg * np.array([1.0, 0.0, -1.0])))).tolist())
    return out


# the same integral by brute force, as a check
def loglik_check(R, S, W, mu, om, disp, kind, k=6001):
    eta = np.linspace(-9.0, 9.0, k)
    out = 0.0
    for i in range(0, len(S), 16):
        h = given_a(R[i:i + 16], S[i:i + 16], W[i:i + 16], np.exp(mu + om * eta)[None].repeat(len(S[i:i + 16]), 0),
                    disp, kind) - 0.5 * eta * eta
        out += float(np.sum(logsumexp(h, axis=1) + np.log(eta[1] - eta[0]) - 0.5 * np.log(2.0 * np.pi)))
    return out


# z = (log10 q, log10 gamma, r, lam, mu, log om, log disp), free = indices that are searched
def unpack(z0, free, x):
    z = np.array(z0, float)
    z[free] = x
    z[:4] = np.clip(z[:4], FD.LO, FD.HI)
    z[5:] = np.clip(z[5:], -7.0, 7.0)
    return z


def mean_curves(b, z, memory):
    return curves(b, 10.0 ** z[0], 10.0 ** z[1] if memory else None, z[2], z[3])


def fit(b, kind, z0, free, memory=True, rounds=4, maxiter=3000):
    free = list(free)

    def nll(x):
        z = unpack(z0, free, x)
        return -loglik(mean_curves(b, z, memory), b["S"], b["W"], z[4], np.exp(z[5]), np.exp(z[6]), kind)

    x, f = polish(nll, np.array(z0, float)[free], rounds=rounds, maxiter=maxiter, fatol=1e-9, xatol=1e-7)
    return unpack(z0, free, x), -f


# profile of one parameter, sweeping out from the best fit until the log-likelihood has dropped by `drop`
def profile(b, kind, zhat, ll_max, free, j, grid, memory=True, drop=3.5):
    rest = [k for k in free if k != j]
    i0 = int(np.argmin(np.abs(grid - zhat[j])))
    got, best = {}, (ll_max, zhat)
    for step in (1, -1):
        z, i = zhat.copy(), (i0 if step == 1 else i0 - 1)
        while 0 <= i < len(grid):
            z[j] = grid[i]
            z, ll = fit(b, kind, z, rest, memory, rounds=2, maxiter=800)
            got[i] = ll
            if ll > best[0]:
                best = (ll, z.copy())
            if ll_max - ll > drop:
                break
            i += step
    idx = sorted(got)
    return grid[idx], np.array([got[i] for i in idx]), best


# where the profile crosses the 95% level, None if it does not inside the grid
def interval(x, ll, ll_max, level=0.95):
    cut = ll_max - 0.5 * chi2.ppf(level, 1)
    ok = np.where(ll >= cut)[0]
    out = []
    for i, j in ((ok[0], ok[0] - 1), (ok[-1], ok[-1] + 1)):
        if j < 0 or j >= len(x):
            out.append(None)
        else:
            out.append(float(x[i] + (x[j] - x[i]) * (ll[i] - cut) / (ll[i] - ll[j])))
    return out


def fit_template(b, kind, om0, disp0):
    S, W = b["S"], b["W"]
    T = S.shape[1]
    _, a, m = template(S, W)
    m = np.maximum(m * np.median(a[a > 0]), 1e-2)
    th0 = np.r_[np.log(m), np.log(om0), np.log(disp0)]

    def nll(th):
        th = np.clip(th, -12.0, 12.0)
        return -loglik(np.exp(th[:T])[None, :] * W, S, W, 0.0, np.exp(th[T]), np.exp(th[T + 1]), kind)

    r = minimize(nll, th0, method="L-BFGS-B")
    x, f = polish(nll, r.x, r.fun, rounds=3, maxiter=6000, fatol=1e-9, xatol=1e-7)
    return -f, T + 2


def entry(z, ll, K, memory=True, lam=False):
    out = dict(logl=ll, K=K, aic=2.0 * K - 2.0 * ll, q=float(10.0 ** z[0]), r=float(z[2]), mu=float(z[4]),
               omega=float(np.exp(z[5])), dispersion=float(np.exp(z[6])))
    if memory:
        out["gamma"] = float(10.0 ** z[1])
    if lam:
        out["lam"] = float(z[3])
    return out


def run(group, kind, ls):
    b = load(group)
    S, W = b["S"], b["W"]
    a = np.array(ls["memory"]["a"])
    ap = a[a > 0]
    mu0, om0 = float(np.log(np.median(ap))), float(np.clip(np.std(np.log(ap)), 0.3, 2.0))
    d0 = np.sqrt(ls["memory"]["ssr"] / (b["n"] - b["N"])) if kind == "gaussian" else 2.0
    tail = [mu0, np.log(om0), np.log(d0)]
    lq = lambda k: np.log10(ls[k]["q"])
    lg = lambda k: np.log10(ls[k]["gamma"])
    out = dict(N=b["N"], n=b["n"])

    zm, lm = fit(b, kind, [lq("memory"), lg("memory"), ls["memory"]["r"], 1.0] + tail, [0, 1, 2, 4, 5, 6])
    zh, lh = fit(b, kind, [lq("shrunk"), lg("shrunk"), ls["shrunk"]["r"], ls["shrunk"]["lam"]] + tail,
                 [0, 1, 2, 3, 4, 5, 6])
    z2, l2 = fit(b, kind, np.r_[zm[:3], 0.9, zm[4:]], [0, 1, 2, 3, 4, 5, 6])
    if l2 > lh:
        zh, lh = z2, l2
    prof = {}
    for _ in range(3):
        again = False
        for name, z, ll, free, j, grid in (("q", zm, lm, [0, 1, 2, 4, 5, 6], 0, np.log10(QC)),
                                           ("gamma", zm, lm, [0, 1, 2, 4, 5, 6], 1, np.log10(GC)),
                                           ("lam", zh, lh, [0, 1, 2, 3, 4, 5, 6], 3, LS)):
            x, p, (lb, zb) = profile(b, kind, z, ll, free, j, grid)
            if lb > ll + 1e-3:
                again = True
                zb, lb = fit(b, kind, zb, free)
                if name == "lam":
                    zh, lh = zb, lb
                else:
                    zm, lm = zb, lb
                break
            prof[name] = (x, p)
        if not again:
            break
    out["memory"] = entry(zm, lm, 6)
    out["shrunk"] = entry(zh, lh, 7, lam=True)
    for name, ll in (("q", lm), ("gamma", lm), ("lam", lh)):
        x, p = prof[name]
        lo, hi = interval(x, p, ll)
        f = (lambda v: None if v is None else float(v)) if name == "lam" else \
            (lambda v: None if v is None else float(10.0 ** v))
        key = "shrunk" if name == "lam" else "memory"
        out[key][f"{name}_ci"] = [f(lo), f(hi)]
        out[key][f"{name}_profile"] = dict(x=(x if name == "lam" else 10.0 ** x).tolist(), logl=p.tolist())

    zs, lstat = fit(b, kind, [lq("static"), 0.0, ls["static"]["r"], 1.0] + tail, [0, 2, 4, 5, 6], memory=False)
    out["static"] = entry(zs, lstat, 5, memory=False)
    zg, lmean = fit(b, kind, [lq("mean_drive"), lg("mean_drive"), ls["mean_drive"]["r"], 0.0] + tail,
                    [0, 1, 2, 4, 5, 6])
    out["mean_drive"] = entry(zg, lmean, 6)
    z0, l0 = fit(b, kind, np.r_[zm[:2], 0.0, zm[3:]], [0, 1, 4, 5, 6])
    out["memory_r0"] = entry(z0, l0, 5)
    lt, Kt = fit_template(b, kind, np.exp(zm[5]), np.exp(zm[6]))
    out["template"] = dict(logl=lt, K=Kt, aic=2.0 * Kt - 2.0 * lt)
    out["lr_memory"] = 2.0 * (lm - lstat)
    out["lr_below"] = 2.0 * (lm - l0)
    out["lr_own"] = 2.0 * (lh - lmean)
    out["lr_shrink"] = 2.0 * (lh - lm)
    out["gamma_varies"] = fit_gamma(b, kind, zm, lm)
    R = mean_curves(b, zm, True)
    out["logl_check"] = loglik_check(R, S, W, zm[4], np.exp(zm[5]), np.exp(zm[6]), kind)
    return out


if __name__ == "__main__":
    LSF = J("fit_drive.json")["power"]
    groups = [g for g in ALL_GROUPS if not sys.argv[1:] or g in sys.argv[1:]]
    out = J("fit_mixed.json") or {}
    print("RANDOM-EFFECTS CHECK OF THE MODEL WITH MEMORY (person scale log-normal, marginal likelihood)")
    for g in groups:
        out[g] = {}
        for kind in KINDS:
            r = run(g, kind, LSF[g])
            out[g][kind] = r
            m, s = r["memory"], r["shrunk"]
            ci = lambda c: "(" + " - ".join("open" if v is None else f"{v:.3g}" for v in c) + ")"
            print(f"  {g:16s} {kind:17s} q = {m['q']:.3f} {ci(m['q_ci'])}, gamma = {m['gamma']:.3g} "
                  f"{ci(m['gamma_ci'])} /day, r = {m['r']:.2f}; 2 dlogL: memory {r['lr_memory']:.1f}, "
                  f"below-limit level {r['lr_below']:.1f}, own vs mean input {r['lr_own']:.1f}, "
                  f"shrinking {r['lr_shrink']:.1f}; lam = {s['lam']:.2f} {ci(s['lam_ci'])}")
            print(f"  {'':16s} {'':17s} AIC minus memory: no memory {r['static']['aic'] - m['aic']:+.1f}, "
                  f"mean input {r['mean_drive']['aic'] - m['aic']:+.1f}, shrunken {s['aic'] - m['aic']:+.1f}, "
                  f"time course {r['template']['aic'] - m['aic']:+.1f}; brute-force "
                  f"integral {r['logl_check'] - m['logl']:+.4f}", flush=True)
            v = r["gamma_varies"]
            print(f"  {'':16s} {'':17s} gamma different between people: sd of ln gamma = {v['omega_gamma']:.2f}, "
                  f"2 dlogL = {v['lr']:.1f} (p = {v['p']:.3g}), median gamma = {v['gamma']:.3g} /day, "
                  f"q = {v['q']:.3f}", flush=True)
    save(out, "fit_mixed.json")
