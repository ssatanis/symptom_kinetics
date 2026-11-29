"""
Core models and numerics. ALL TIMES ARE IN DAYS.

Empirical relation between viral load V and symptom score S:

    S = a V^q / (V^q + b^q)

Viral kinetics with a symptom compartment:

    dT/dt = -beta*T*V               T  uninfected target cells
    dE/dt = beta*T*V - k*E          E  eclipse (infected, not yet producing)
    dI/dt = k*E - delta*I           I  productively infected
    dV/dt = p*I - c*V               V  free virus
    dS/dt = a_E*E + a_I*I - gamma*S S  symptom score

T(0) = 1, so cells are fractions of the initial target pool, and V is in the
units of the assay. S does not feed back on the infection, so the first four
equations are integrated on their own and S follows from them as a linear
response.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import odeint
from scipy.signal import lfilter

__all__ = ["hill", "rhs", "simulate", "response", "r0", "tinf", "K_ECL", "C_VIR"]

K_ECL = 4.0     # eclipse exit rate, 1/day: a 6 h eclipse phase
C_VIR = 10.0    # viral clearance rate, 1/day
_RTOL, _ATOL = 1e-8, 1e-12


def hill(logv, a, logb, q):
    """Empirical relation on log10 viral load. Undetected virus (logv <= 0)
    gives no symptoms."""
    logv = np.asarray(logv, float)
    s = a / (1.0 + 10.0 ** np.clip(q * (logb - logv), -300, 300))
    return np.where(logv > 0, s, 0.0)


def rhs(t, y, beta, k, delta, p, c):
    T, E, I, V = y
    inf = beta * T * V
    return (-inf, inf - k * E, k * E - delta * I, p * I - c * V)


def _jac(t, y, beta, k, delta, p, c):
    T, E, I, V = y
    return np.array([[-beta * V, 0.0, 0.0, -beta * T],
                     [beta * V, -k, 0.0, beta * T],
                     [0.0, k, -delta, 0.0],
                     [0.0, 0.0, p, -c]])


def simulate(t_eval, beta, delta, p, V0, k=K_ECL, c=C_VIR, T0=1.0):
    """Integrate from T(0)=T0, E=I=0, V(0)=V0. t_eval must be increasing and
    non-negative. Returns array (len(t_eval), 4) or None on failure."""
    t_eval = np.atleast_1d(np.asarray(t_eval, float))
    tt = t_eval if t_eval[0] == 0.0 else np.concatenate([[0.0], t_eval])
    out, info = odeint(rhs, [T0, 0.0, 0.0, V0], tt, args=(beta, k, delta, p, c),
                       Dfun=_jac, tfirst=True, rtol=_RTOL, atol=_ATOL,
                       full_output=True, mxstep=20000)
    if info["message"] != "Integration successful.":
        return None
    res = out if len(tt) == len(t_eval) else out[1:]
    return np.maximum(res, 0.0) if np.all(np.isfinite(res)) else None


def response(t, D, gamma):
    """S(t) for dS/dt = D(t) - gamma*S, S(t[0]) = 0, with D linear between the
    points of t. Exact for such a drive. D may be (len(t),) or (m, len(t))."""
    t = np.asarray(t, float)
    D = np.asarray(D, float)
    one = D.ndim == 1
    D = np.atleast_2d(D)
    h = np.diff(t)
    e = np.exp(-gamma * h)
    gh = gamma * h
    # over one step, int_0^h D(s) exp(-gamma (h - s)) ds = w0 D_start + w1 D_end
    w1 = np.where(gh > 1e-6, 1.0 / gamma - (1.0 - e) / (gamma * np.where(gh > 0, gh, 1.0)), 0.5 * h)
    w0 = np.where(gh > 1e-6, (1.0 - e) / gamma - w1, 0.5 * h)
    if np.allclose(h, h[0]):
        y = lfilter([w1[0], w0[0]], [1.0, -e[0]], D, axis=1)
        S = y - w1[0] * D[:, :1] * e[0] ** np.arange(len(t))
    else:
        S = np.zeros_like(D)
        for i in range(1, len(t)):
            S[:, i] = S[:, i - 1] * e[i - 1] + w0[i - 1] * D[:, i - 1] + w1[i - 1] * D[:, i]
    return S[0] if one else S


def r0(beta, delta, p, c=C_VIR, T0=1.0):
    """Basic reproductive number: cells infected by one infected cell."""
    return beta * T0 * p / (c * delta)


def tinf(beta, p, T0=1.0):
    """Infecting time (days): mean time between the release of a virion and
    the infection of the next cell."""
    return np.sqrt(2.0 / (p * beta * T0))
