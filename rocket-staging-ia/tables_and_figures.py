"""Appendix B: Tables 2, 4, 5, the Section 8 check and Figures 1-3."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize

M0, MP, G0 = 500.0, 10.0, 9.80665
L = np.log(MP / M0)
C, EPS = 2942.0, 0.10

def f(u, e):                                   # f(u) = -ln(e + (1-e) exp(u))
    return -np.log(e + (1 - e) * np.exp(u))
def dv_ideal(N, e=EPS):                        # equation (5.1)
    return N * C * f(L / N, e)
def dv_inf(e=EPS):                             # equation (5.2)
    return C * (1 - e) * -L

# ---- Table 2: two identical stages, different splits ----------------------------
for p1, p2 in [(0.05, 0.40), (0.10, 0.20), (0.02 ** 0.5,) * 2, (0.20, 0.10), (0.51, 10 / 255)]:
    print("Table 2: pi1 = %.4f, pi2 = %.4f, dv = %.0f" % (p1, p2, C * (f(np.log(p1), EPS) + f(np.log(p2), EPS))))

# ---- Table 4: asymptotic approximation (5.3) ---------------------------------------
B = C * EPS * (1 - EPS) * L ** 2 / 2
D = C * EPS * (1 - EPS) * (1 - 2 * EPS) * abs(L) ** 3 / 6
print("B = %.0f, D = %.0f, radius = %.2f" % (B, D, np.hypot(np.log(EPS / (1 - EPS)), np.pi)))
for N in (2, 3, 4, 6, 10):
    one = dv_inf() - B / N; two = one - D / N ** 2
    print("Table 4: N = %d, exact %.0f, 1-term %.0f, 2-term %.0f, error %.2f%%"
          % (N, dv_ideal(N), one, two, 100 * abs(two - dv_ideal(N)) / dv_ideal(N)))

# ---- Overhead model (7.1) with variable e, as in Appendix A ------------------------
def dv_overhead(z, N, d, e):
    w = np.exp(np.append(z, 0.0)); u = L * w / w.sum()
    m, total = M0, 0.0
    for ui in u:
        nxt = m * np.exp(ui); M = m - nxt
        if e * M + d >= M:
            return -1e6
        total += C * np.log(m / (nxt + e * M + d)); m = nxt
    return total

def best_dv(N, d, e, starts=6):
    if N == 1:
        return dv_overhead(np.zeros(0), 1, d, e)
    top, tried, seed = -1e9, 0, 0
    while tried < starts and seed < 20000:     # start only from feasible designs
        z = np.random.default_rng(seed).normal(0, [0.5, 1, 2, 3, 4][seed % 5], N - 1); seed += 1
        if dv_overhead(z, N, d, e) < 0:
            continue
        tried += 1
        for _ in range(5):
            r = minimize(lambda x: -dv_overhead(x, N, d, e), z, method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000}); z = r.x
        top = max(top, -r.fun)
    return top if top > -1e8 else np.nan

# ---- Table 5 and the Section 7 statements (d = 5 t) --------------------------------
for e in (0.06, 0.10, 0.15):
    v = [best_dv(N, 5.0, e) for N in range(1, 11)]
    print("Table 5: eps = %.2f, dv_inf = %.0f, N=1..3 = %s %%, best N = %d" % (
        e, dv_inf(e), [round(float(100 * dv_ideal(N, e) / dv_inf(e)), 1) for N in (1, 2, 3)], np.nanargmax(v) + 1))
    if e == 0.10:
        print("N = 3..6 within %.1f m/s of the best" % (np.nanmax(v) - np.nanmin(v[2:6])))
print("N = 10, 11, 12 at d = 0.5 t:", [round(best_dv(N, 0.5, EPS)) for N in (10, 11, 12)])

# ---- Section 6: differences quoted in the text -------------------------------------
c = np.array([2500.0, 4400.0]); e2 = np.array([0.12, 0.15])
pi_of = lambda mu: mu * e2 / ((1 - e2) * (c - mu))
mu = brentq(lambda m: np.log(pi_of(m)).sum() - L, 1e-6, c.min() - 1e-6)
dv6 = lambda p: sum(-ci * np.log(ei + (1 - ei) * x) for ci, ei, x in zip(c, e2, p))
p1 = np.linspace(0.0201, 0.99, 400_000)
grid = np.array([dv6((a, np.exp(L) / a)) for a in p1])
print("Section 6: optimum - grid maximum = %.1e m/s" % (dv6(pi_of(mu)) - grid.max()))

# ---- Section 8: Saturn V (gross mass, dry mass, Isp per stage) --------------------
def saturn(isp=(263, 421, 421), dry3=15.2, dry2=43.0):
    m, tot = 2848.0, 0.0
    for M, s, i in [(2214.0, 137.0, isp[0]), (470.0, dry2, isp[1]), (120.5, dry3, isp[2])]:
        tot += i * G0 * np.log(m / (m - M + s)); m -= M
    return tot
base = saturn()
print("Saturn V: %.0f; F-1 304.1 s: %.0f; S-IVB 424 s: %+.0f; S-IVB dry 11.3 t: %+.0f"
      % (base, saturn((304.1, 421, 421)), saturn((263, 421, 424)) - base, saturn(dry3=11.3) - base))
print("F-1 265.4 s: %+.0f" % (saturn((265.4, 421, 421)) - base))
print("S-II dry 36.2 t: %+.0f; upper stages 424 s: %+.0f" % (saturn(dry2=36.2) - base, saturn((263, 424, 424)) - base))
print("orbital speed at 200 km: %.0f m/s" % np.sqrt(3.986e14 / 6.571e6))

# ---- Section 6: one difference at a time (c only, then eps only) -------------------
def solve6(cc, ee):
    cc, ee = np.array(cc, float), np.array(ee, float)
    p_of = lambda m: m * ee / ((1 - ee) * (cc - m))
    m = brentq(lambda m: np.log(p_of(m)).sum() - L, 1e-6, cc.min() - 1e-6)
    p = p_of(m); dv_opt = -(cc * np.log(ee + (1 - ee) * p)).sum()
    dv_eq = -(cc * np.log(ee + (1 - ee) * 0.02 ** 0.5)).sum()
    return p, dv_opt, dv_eq
for name, cc, ee in [("c only  ", (2500, 4400), (0.12, 0.12)), ("eps only", (2500, 2500), (0.12, 0.15))]:
    p, a, b = solve6(cc, ee)
    print("Section 6, %s: rho = %.3f, %.3f; split worth %.0f m/s" % (name, p[0], p[1], a - b))

# ---- Section 7: calibrating d on the Saturn V (structure s = eps * M + d) ----------
def fit_d(M, s):
    M, s = np.array(M), np.array(s); A = np.vstack([M, np.ones(3)]).T
    (eps_fit, d_fit), *_ = np.linalg.lstsq(A, s, rcond=None)
    print("  fit: eps = %.3f, d = %.1f t; error of stages 1-3 = %s %%" % (
        eps_fit, d_fit, np.round(100 * (A @ [eps_fit, d_fit] - s) / s, 0)))
    e23 = (s[1] - s[2]) / (M[1] - M[2]); d23 = s[1] - e23 * M[1]
    print("  stages 2-3 only: d = %.1f t; stage 1 predicted %.0f t, actual %.0f t" % (d23, e23 * M[0] + d23, s[0]))
print("Saturn V, Wikipedia masses:"); fit_d([2214, 470, 120.5], [137, 43, 15.2])
print("Saturn V, NASA table:"); fit_d([2279, 480, 119.1], [130, 36.2, 11.3])
for e in (0.10, 0.057):
    for d in (0.5, 1.0, 2.0):          # 0.1%, 0.2% and 0.4% of 500 t
        v = [best_dv(N, d, e) for N in range(1, 13)]
        print("eps = %.3f, d = %.1f t: best N = %d, dv = %.0f" % (e, d, np.nanargmax(v) + 1, np.nanmax(v)))

# ---- Section 7: first-order check at the d = 5 t, N = 4 optimum -------------------
def dv_u(u, d, e):                              # (7.1) as a function of the u_i = ln(rho_i)
    m, total = M0, 0.0
    for ui in u:
        nxt = m * np.exp(ui); M = m - nxt
        total += C * np.log(m / (nxt + e * M + d)); m = nxt
    return total
def opt_u(N, d, e):
    best = None
    for seed in range(40):
        z = np.random.default_rng(seed).normal(0, 1, N - 1)
        if dv_overhead(z, N, d, e) < 0:
            continue
        for _ in range(6):
            r = minimize(lambda x: -dv_overhead(x, N, d, e), z, method="Nelder-Mead",
                         options={"xatol": 1e-12, "fatol": 1e-12, "maxiter": 40000}); z = r.x
        if best is None or -r.fun > best[0]:
            best = (-r.fun, z)
    w = np.exp(np.append(best[1], 0.0)); return best[0], L * w / w.sum()
N4 = 4; v4, u4 = opt_u(N4, 5.0, EPS); I = np.eye(N4)
grad = np.array([(dv_u(u4 + 1e-5 * I[i], 5.0, EPS) - dv_u(u4 - 1e-5 * I[i], 5.0, EPS)) / 2e-5 for i in range(N4)])
h = 1e-3
H = np.array([[(dv_u(u4 + h * (I[i] + I[j]), 5.0, EPS) - dv_u(u4 + h * (I[i] - I[j]), 5.0, EPS)
                - dv_u(u4 - h * (I[i] - I[j]), 5.0, EPS) + dv_u(u4 - h * (I[i] + I[j]), 5.0, EPS)) / (4 * h * h)
               for j in range(N4)] for i in range(N4)])
T = np.linalg.svd(np.ones((1, N4)))[2][1:].T       # basis of the space sum(u_i) = 0
print("N = 4, d = 5 t: dv = %.1f, gradient = %s, spread = %.1e" % (v4, np.round(grad, 3), np.ptp(grad)))
print("Hessian eigenvalues on sum(u_i) = 0:", np.round(np.linalg.eigvalsh(T.T @ H @ T), 0))
print("d = 0.5 t, N = 10..15 (eps = 0.10):", [round(float(best_dv(N, 0.5, 0.10))) for N in range(10, 16)])
print("d = 0.5 t, N = 10..15 (eps = 0.057):", [round(float(best_dv(N, 0.5, 0.057))) for N in range(10, 16)])

# ---- Section 7: brute-force grid for N = 2, 3, 4 at d = 5 t (no optimiser involved) ------
def dv_grid(U, d, e):                          # (7.1) for rows of log payload ratios u_i
    m = np.full(U.shape[0], M0); tot = np.zeros(U.shape[0])
    for i in range(U.shape[1]):
        nxt = m * np.exp(U[:, i]); M = m - nxt
        tot += C * np.log(m / (nxt + e * M + d)) ; m = nxt
    return tot
def grid_max(N, d, e, n):
    ax = np.linspace(L, 0, n)
    free = np.meshgrid(*([ax] * (N - 1)), indexing="ij")
    U = np.stack([g.ravel() for g in free], axis=1)
    U = np.column_stack([U, L - U.sum(axis=1)])
    ok = (U[:, -1] <= 0) & (U[:, -1] >= L)
    return dv_grid(U[ok], d, e).max()
for N, n in ((2, 400001), (3, 3001), (4, 301)):
    print("N = %d, d = 5 t: grid maximum = %.1f, optimiser = %.1f" % (N, grid_max(N, 5.0, EPS, n), best_dv(N, 5.0, EPS)))
for N, n, d in ((3, 3001, 0.5), (3, 3001, 2.0), (3, 3001, 10.0), (4, 301, 10.0)):
    print("N = %d, d = %.1f t: grid maximum = %.1f, optimiser = %.1f" % (N, d, grid_max(N, d, EPS, n), best_dv(N, d, EPS)))

# ---- Table 6 with the search extended to N = 16 ------------------------------------
for frac in (0.001, 0.002, 0.004, 0.006, 0.01, 0.015, 0.02):
    v = [best_dv(N, frac * M0, EPS) for N in range(1, 17)]
    print("d/m0 = %.1f %%: best N = %d, dv = %.0f" % (100 * frac, np.nanargmax(v) + 1, np.nanmax(v)))

# ---- Section 8: Saturn V first stage between sea-level and vacuum Isp --------------
for isp1 in (263, 283.5, 304):
    print("Saturn V, S-IC Isp = %.1f s: %.0f m/s" % (isp1, saturn((isp1, 421, 421))))

# ---- Figures 1-3 -------------------------------------------------------------------
col = ["#1f4e79", "#c0504d", "#4f7f3f"]
u = np.linspace(-4, 0, 400); fig, ax = plt.subplots(figsize=(6.2, 4))
for e, k in zip((0.05, 0.10, 0.20), col):
    ax.plot(u, f(u, e), color=k, lw=2, label="eps = %.2f" % e)
ax.set_xlabel(r"$u=\ln\rho_i$"); ax.set_ylabel("f(u)"); ax.legend(frameon=False)
fig.savefig("figure1.png", dpi=200, bbox_inches="tight"); plt.close(fig)

a = np.linspace(0.021, 0.95, 3000); fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(a, C * (f(np.log(a), EPS) + f(np.log(0.02 / a), EPS)), color=col[0], label="identical stages")
ax.plot(a, [dv6((x, 0.02 / x)) for x in a], color=col[1], label="different engines")
ax.axvline(0.02 ** 0.5, color="grey", ls=":"); ax.set_xlim(0, 0.8); ax.set_ylim(4500, 10000)
ax.set_xlabel(r"$\rho_1$  ($\rho_2=0.02/\rho_1$)"); ax.set_ylabel(r"$\Delta v$ (m/s)"); ax.legend(frameon=False)
fig.savefig("figure2.png", dpi=200, bbox_inches="tight"); plt.close(fig)

Ns = np.arange(1, 11); fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(Ns, [dv_ideal(N) for N in Ns], "-o", color="black", label="ideal")
ax.axhline(dv_inf(), color="black", ls="--")
for d, k in zip((2, 5, 10), col):
    v = np.array([best_dv(N, d, EPS) for N in Ns])
    ax.plot(Ns, v, "-o", color=k, label="d = %d t" % d); ax.plot(Ns[np.nanargmax(v)], np.nanmax(v), "s", color=k, mfc="none", ms=9)
ax.set_xlabel("number of stages N"); ax.set_ylabel(r"maximum $\Delta v$ (m/s)"); ax.set_ylim(4700, 10800); ax.legend(frameon=False, loc="lower right", ncol=2)
fig.savefig("figure3.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---- Section 7 check: differential evolution for N = 5..8 at d = 5 t ---------------
from scipy.optimize import differential_evolution
for N in (5, 6, 7, 8):
    r = differential_evolution(lambda x: -dv_overhead(x, N, 5.0, EPS), [(-6, 6)] * (N - 1),
                               seed=1, tol=1e-12, maxiter=3000, popsize=40)
    print("differential evolution, N = %d: %.2f (Nelder-Mead %.2f)" % (N, -r.fun, opt_u(N, 5.0, EPS)[0]))
