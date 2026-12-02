"""Numerical checks for the rocket staging IA (Sections 5-7)."""
import numpy as np
from scipy.optimize import brentq, minimize
M0, MP = 500.0, 10.0             # liftoff and payload mass (t)
L = np.log(MP / M0)              # ln(pi), pi = 0.02
C, EPS = 2942.0, 0.10            # exhaust speed (m/s), structural coefficient
# ---- Section 5: identical stages -------------------------------------------
def dv_ideal(N):
    return -N * C * np.log(EPS + (1 - EPS) * np.exp(L / N))
print("Section 5: dv(N) =", [round(dv_ideal(N)) for N in (1, 2, 3, 4, 5, 6, 10)])
print("limit dv_inf =", round(C * (1 - EPS) * -L, 1))
# ---- Section 6: different engines (Brent) -----------------------------------
c = np.array([2500.0, 4400.0]); e = np.array([0.12, 0.15])
def pi_of_mu(mu):
    return mu * e / ((1 - e) * (c - mu))
mu = brentq(lambda m: np.log(pi_of_mu(m)).sum() - L, 1e-6, c.min() - 1e-6)
pi = pi_of_mu(mu)
dv = lambda p: float(sum(-ci * np.log(ei + (1 - ei) * pi_) for ci, ei, pi_ in zip(c, e, p)))
print("Section 6: mu = %.2f, pi = %s, dv = %.2f" % (mu, np.round(pi, 4), dv(pi)))
p1 = np.linspace(0.0201, 0.99, 400_000)
grid = np.array([dv((a, np.exp(L) / a)) for a in p1])
print("brute force over 400 000 values: max dv = %.2f at pi1 = %.4f" % (grid.max(), p1[grid.argmax()]))
eq = np.sqrt(np.exp(L))
print("equal ratios: dv = %.2f, gain of optimum = %.1f" % (dv((eq, eq)), dv(pi) - dv((eq, eq))))
# ---- Section 7: fixed hardware mass d per stage ------------------------------
def dv_overhead(z, N, d):
    """z: N-1 free numbers; log mass ratios u_i are a softmax split of L."""
    w = np.exp(np.append(z, 0.0)); u = L * w / w.sum()
    m, total = M0, 0.0
    for ui in u:
        nxt = m * np.exp(ui); M = m - nxt; burnout = nxt + EPS * M + d
        if EPS * M + d >= M:             # structure heavier than the stage
            return -1e6
        total += C * np.log(m / burnout); m = nxt
    return total
def best_dv(N, d, starts=6):
    if N == 1:
        return dv_overhead(np.zeros(0), 1, d)
    top = -1e9
    for s in range(starts):
        z = np.random.default_rng(s).normal(0, 0.3, N - 1)
        for _ in range(5):               # first run + four restarts from its own output
            r = minimize(lambda x: -dv_overhead(x, N, d), z, method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000})
            z = r.x
        top = max(top, -r.fun)
    return top
for d in (2, 5, 10):
    v = [best_dv(N, d) for N in range(1, 11)]
    v = [x if x > 0 else float("nan") for x in v]
    k = int(np.nanargmax(v))
    print("d = %2d t: best N = %d, dv = %.0f" % (d, k + 1, v[k]))
# Table 6
for frac in (0.001, 0.002, 0.004, 0.006, 0.01, 0.015, 0.02):
    v = [best_dv(N, frac * M0) for N in range(1, 11)]
    v = [x if x > 0 else float("nan") for x in v]
    k = int(np.nanargmax(v)); print("d/m0 = %.1f%%: best N = %d, dv = %.0f" % (frac * 100, k + 1, v[k]))
# N = 2: Nelder-Mead against a brute-force grid (d = 5 t)
grid2 = max(dv_overhead(np.array([z]), 2, 5.0) for z in np.linspace(-6, 6, 400_001))
print("N = 2: grid %.6f, Nelder-Mead %.6f" % (grid2, best_dv(2, 5.0)))
# random-start check for N = 3, 4 (d = 5 t)
for N in (3, 4):
    vals = []
    for s in range(50):
        z = np.random.default_rng(1000 + s).normal(0, 1.0, N - 1)
        if dv_overhead(z, N, 5.0) < 0:
            continue                      # not a physically possible start
        r = minimize(lambda x: -dv_overhead(x, N, 5.0), z, method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000})
        vals.append(-r.fun)
    print("N = %d: %d of 50 random starts feasible, spread of maxima = %.4f m/s"
          % (N, len(vals), max(vals) - min(vals)))