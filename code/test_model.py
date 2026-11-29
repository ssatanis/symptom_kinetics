"""Correctness tests for model.py and common.py. Every check has a closed-form
or independently computed answer."""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from model import hill, rhs, simulate, response, r0, tinf
from common import aicc, censored_residuals, latin_hypercube

fails = []
def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok: fails.append(name)

print("1. free-virus decay  (beta=0)  V(t)=V0*exp(-c t)")
t = np.linspace(0, 3, 13)
s = simulate(t, 0.0, 1.0, 0.0, 1e4, c=2.5)
exact = 1e4 * np.exp(-2.5 * t)
check("V matches closed form", np.allclose(s[:, 3], exact, rtol=1e-6),
      f"max rel err {np.max(np.abs(s[:,3]-exact)/exact):.2e}")

print("2. cell balance  d(T+E+I)/dt = -delta*I")
tt = np.linspace(0, 12, 2401)
par = dict(beta=3e-8, delta=1.5, p=2e9, V0=1e-2)
s = simulate(tt, **par)
N = s[:, 0] + s[:, 1] + s[:, 2]
dead = par["delta"] * np.concatenate([[0], np.cumsum(0.5 * (s[1:, 2] + s[:-1, 2]) * np.diff(tt))])
check("T+E+I+dead = 1", np.allclose(N + dead, 1.0, atol=2e-5),
      f"max dev {np.max(np.abs(N + dead - 1)):.2e}")

print("3. early growth rate is the dominant root of the linearised system")
b, d, p, k, c = 3e-8, 1.5, 2e9, 4.0, 10.0
M = np.array([[-k, 0, b], [k, -d, 0], [0, p, -c]])
lam = np.max(np.linalg.eigvals(M).real)
s = simulate(np.array([1.0, 2.0]), b, d, p, 1e-8)
got = np.log(s[1, 3] / s[0, 3])
check("growth rate", abs(got - lam) / lam < 2e-3, f"{got:.4f} vs {lam:.4f}")

print("4. R0 threshold: no growth when R0 < 1")
b_sub = 0.5 * c * d / p
s = simulate(np.linspace(0, 10, 11), b_sub, d, p, 1e3)
check("R0 = 0.5 gives monotone decay of V", np.all(np.diff(s[:, 3]) < 0),
      f"R0 = {r0(b_sub, d, p):.2f}")
check("R0 and tinf formulas", np.isclose(r0(b, d, p), b * p / (c * d)) and
      np.isclose(tinf(b, p), np.sqrt(2 / (p * b))))

print("5. symptom response against direct integration of the full system")
tg = np.round(np.arange(0, 12.0001, 0.05), 4)
s = simulate(tg, **par)
aE, aI, g = 30.0, 12.0, 0.6
S_lin = aE * response(tg, s[:, 1], g) + aI * response(tg, s[:, 2], g)
def full(t_, y):
    dy = rhs(t_, y[:4], par["beta"], 4.0, par["delta"], par["p"], 10.0)
    return [*dy, aE * y[1] + aI * y[2] - g * y[4]]
ref = solve_ivp(full, (0, 12), [1, 0, 0, par["V0"], 0], t_eval=tg, method="LSODA",
                rtol=1e-10, atol=1e-13)
err = np.max(np.abs(S_lin - ref.y[4])) / np.max(ref.y[4])
check("linear response equals the ODE solution", err < 2e-3, f"max rel err {err:.2e}")

print("6. response is exact for a piecewise-linear drive, uniform and uneven grids")
for name, tk in (("uniform", np.arange(0, 6.0)), ("uneven", np.array([0, 1, 2.5, 3, 5, 6.0]))):
    D = np.array([0, 1, 3, 2, 0.5, 0.0])
    ref = solve_ivp(lambda t_, y: [np.interp(t_, tk, D) - 0.7 * y[0]], (0, 6), [0],
                    t_eval=tk, rtol=1e-11, atol=1e-13, max_step=0.002)
    check(f"{name} grid", np.allclose(response(tk, D, 0.7), ref.y[0], atol=1e-7))
check("several drives at once", np.allclose(response(tk, np.vstack([D, 2 * D]), 0.7)[1],
                                            2 * response(tk, D, 0.7)))
check("small gamma limit is the trapezoid integral",
      np.allclose(response(tk, D, 1e-9)[-1], np.trapezoid(D, tk), rtol=1e-6))

print("7. empirical relation")
check("half maximum at V = b", np.isclose(hill(3.0, 8.0, 3.0, 2.0), 4.0))
check("no symptoms without detectable virus", hill(0.0, 8.0, 3.0, 2.0) == 0.0)
check("saturates at a", np.isclose(hill(30.0, 8.0, 3.0, 2.0), 8.0))

print("8. censored residuals")
obs = np.array([0.0, 1.5, 2.5, 0.0])
r = censored_residuals(np.array([1.0, 2.0, 3.0, 0.2]), obs, obs <= 1.5, 1.5)
check("below the limit costs nothing, above it costs the excess",
      np.allclose(r, [0.0, 0.5, 0.5, 0.0]))

print("9. AICc and Latin hypercube")
n, K, ssr = 20, 3, 5.0
k_ = K + 1
std = n * np.log(ssr / n) + 2 * k_ + 2 * k_ * (k_ + 1) / (n - k_ - 1)
check("AICc equals the Burnham-Anderson form", np.isclose(aicc(ssr, n, K), std))
check("AICc undefined when n-K-2 <= 0", np.isnan(aicc(1.0, 5, 3)))
L = latin_hypercube([0, 0], [1, 1], 10, np.random.default_rng(0))
check("one sample per stratum in each dimension",
      all(sorted(np.floor(L[:, j] * 10).astype(int)) == list(range(10)) for j in range(2)))

print(f"\n{'ALL TESTS PASSED' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
