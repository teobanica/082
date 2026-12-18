"""Independent checks for the report on "Affine homogeneous spaces: analytic aspects".

Run with Python 3.10+, NumPy and SciPy:   python3 aspects_checks.py
Fixed random seeds, no downloads, no input files.  Runs in about 3 minutes on 2 cores.

Part A  Section 3: tensor spaces H_n of O_N^+, the projection recursion of Lemma 3.3,
        the overlap norms of Lemma 3.4 (more pairs (N,n) than in the authors' file),
        and the loss bound of Lemma 3.3 minimized over all Hermitian D (not only
        diagonal ones).  The spaces H_n are built by a nullspace recursion, independently
        of the authors' stacked-cap construction.
Part B  Sections 3 and 4: the numerical constants, in exact rational arithmetic
        where possible.
Part C  Section 10: Monte Carlo for Lemma 10.1 (free Haar unitaries from 2 free
        Poisson variables) and Proposition 10.2 (two-sided normalization of GUE rows).
Part D  Section 12: Monte Carlo for Propositions 12.4 and 12.5 (Gaussian average and
        Dirichlet law) on Haar random frames.
"""
from fractions import Fraction as Fr
from math import sqrt, asin, pi, log
import itertools
import numpy as np
import scipy.linalg as sl
from scipy.optimize import minimize

OK = []


def check(cond, msg):
    assert cond, msg
    OK.append(msg)


def qval(N):
    return (N - sqrt(N * N - 4)) / 2


def dims(N, m):
    d = [1, N]
    while len(d) <= m:
        d.append(N * d[-1] - d[-2])
    return d


# ---------------------------------------------------------------- Part A
_CACHE = {}


def bases(N, mmax):
    """Real orthonormal bases V[m] of H_m inside (C^N)^{(x)m}, by H_m = ker C_1 on H (x) H_{m-1}."""
    if N in _CACHE and len(_CACHE[N]) > mmax:
        return _CACHE[N][:mmax + 1]
    V = [np.ones((1, 1)), np.eye(N)]
    for k in range(2, mmax + 1):
        W = np.kron(np.eye(N), V[k - 1])
        C1W = np.einsum('aajc->jc', W.reshape(N, N, N ** (k - 2), -1))
        V.append(W @ sl.null_space(C1W))
    _CACHE[N] = V
    return V


def all_contractions_vanish(N, Vm, m):
    X = Vm.reshape((N,) * m + (-1,))
    worst = 0.0
    for i in range(m - 1):
        Y = np.trace(X, axis1=i, axis2=i + 1)
        worst = max(worst, np.abs(Y).max())
    return worst


def partA_spaces():
    print("Part A: tensor spaces of O_N^+")
    for N, mmax in [(3, 8), (4, 6), (5, 5), (6, 4), (8, 4)]:
        V = bases(N, mmax)
        d = dims(N, mmax)
        q = qval(N)
        for m in range(mmax + 1):
            check(V[m].shape[1] == d[m], f"dim H_{m}=d_{m} for N={N}")
            check(np.allclose(V[m].T @ V[m], np.eye(d[m])), f"orthonormal basis of H_{m}, N={N}")
            if m >= 2:
                check(all_contractions_vanish(N, V[m], m) < 1e-10, f"all neighbor contractions vanish on H_{m}, N={N}")
            if m >= 1:
                check(d[m - 1] / d[m] < q, f"d_(m-1)/d_m < q for m={m}, N={N}")
        # projection recursion of Lemma 3.3: F_m = P - (d_{m-2}/d_{m-1}) P C1* C1 P, P = 1 (x) F_{m-1}
        for m in range(2, min(mmax, 6) + 1):
            if N ** m > 1300:
                break
            F = [v @ v.T for v in V]
            P = np.kron(np.eye(N), F[m - 1])
            cup = np.eye(N).reshape(-1, 1)
            C1s = np.kron(cup, np.eye(N ** (m - 2)))          # C_1^* : H^{m-2} -> H^m
            Fm = P - (d[m - 2] / d[m - 1]) * P @ C1s @ C1s.T @ P
            check(np.allclose(Fm, F[m], atol=1e-10), f"Wenzl-type recursion of Lemma 3.3 gives F_{m}, N={N}")
    print("  dimensions, bases, contractions, q-bounds and the projection recursion: OK")


def overlap_data(N, n, V):
    """Return s, Lm, Rm with Lm[i] = V_{n+2}^T (e_i (x) V_n), Rm[i] = V_{n+2}^T (V_n (x) e_i)."""
    t = V[n + 2].shape[1]
    X = V[n + 2].reshape(N * N, N ** n, t)
    Y = np.einsum('pjt,jc->ptc', X, V[n])
    Xr = V[n + 2].reshape(N ** n, N * N, t)
    Z = np.einsum('jpt,jc->ptc', Xr, V[n])
    return V[n].shape[1] / t, Y, Z


def partA_overlap():
    print("Part A: overlap norms of Lemma 3.4 (true value vs the bound beta_n)")
    rows = []
    for N, nmax in [(3, 6), (4, 4), (5, 3), (6, 2), (8, 2)]:
        V = bases(N, nmax + 2)
        E2 = V[2]
        for n in range(1, nmax + 1):
            s, Y, Z = overlap_data(N, n, V)
            Lm = np.einsum('pi,ptc->itc', E2, Y)
            Rm = np.einsum('pi,ptc->itc', E2, Z)
            dn = V[n].shape[1]
            for M in (Lm, Rm):
                iso = s * np.einsum('itc,itd->cd', M, M)
                check(np.allclose(iso, np.eye(dn), atol=1e-9), f"row map is an isometry, N={N}, n={n}")
            T = np.einsum('itc,itd->cd', Lm, Rm)
            ov = s * np.linalg.norm(T, 2)
            beta = 0.15 if N >= 4 else (0.32 if n == 2 else 0.24)
            check(ov < beta, f"overlap < beta_n, N={N}, n={n}")
            # the 2 Cauchy-Schwarz bounds written in the proof
            d = dims(N, n + 2)
            sx = d[n] / d[n + 2]
            lam = d[2] - 1 / sx
            cs1 = N * N * sx - 1
            cs2 = sx * (1 + sqrt(lam * (lam - 1 + 1 / N ** 2))) if n >= 3 else None
            rows.append((N, n, ov, beta, cs1, cs2))
    for N, n, ov, beta, cs1, cs2 in rows:
        extra = "" if cs2 is None else f"  saved CS bound={cs2:.4f}"
        print(f"  N={N} n={n}: overlap={ov:.6f}  beta={beta:.2f}  first CS bound={cs1:.4f}{extra}")
    # the first CS bound N^2 s - 1 is below 3/20 for N>=4 and 8/25 for N=3; the saved one below 6/25
    for N, n, ov, beta, cs1, cs2 in rows:
        if N >= 4:
            check(cs1 < 0.15, f"N^2 s - 1 < 3/20, N={N}, n={n}")
        elif n == 1:
            d = dims(3, 3)
            check((1 - 1 / 3 + 1) * d[1] / d[3] < 0.24, "n=1 bound (2/3+1)/7 < 6/25")
        elif n == 2:
            check(cs1 < 0.32, "N=3, n=2: N^2 s - 1 < 8/25")
        else:
            check(cs2 < 0.24, f"N=3, n={n}: saved CS bound < 6/25")


def herm_basis(N):
    B = []
    for i in range(N):
        for j in range(i + 1, N):
            E = np.zeros((N, N), complex); E[i, j] = E[j, i] = 1 / sqrt(2); B.append(E)
            E = np.zeros((N, N), complex); E[i, j] = -1j / sqrt(2); E[j, i] = 1j / sqrt(2); B.append(E)
    for k in range(1, N):
        E = np.zeros((N, N), complex)
        for i in range(k):
            E[i, i] = 1
        E[k, k] = -k
        B.append(E / np.linalg.norm(E))
    return B


def partA_loss():
    print("Part A: loss bound of Lemma 3.3, minimized over Hermitian traceless D, Tr(D^2)=1")
    rng = np.random.default_rng(1)
    for N, nmax in [(3, 4), (4, 3), (5, 2)]:
        V = bases(N, nmax + 2)
        q = qval(N)
        HB = herm_basis(N)
        for n in range(1, nmax + 1):
            s, Y, Z = overlap_data(N, n, V)

            t, dn = Y.shape[1], Y.shape[2]
            Yr, Zr = Y.reshape(N * N, -1), Z.reshape(N * N, -1)
            HBv = np.array([Bi.reshape(-1) for Bi in HB])

            def alpha(c):
                D = c @ HBv
                D = D / np.linalg.norm(D)
                A = (D @ Yr).reshape(t, dn)
                B = (D @ Zr).reshape(t, dn)
                a = np.linalg.eigvalsh((A.conj().T @ A + B.conj().T @ B) / 2)[0]
                bound = 1 - q * (1 + q * q) * np.linalg.norm(D.reshape(N, N), 2) ** 2
                return a, bound

            best_a, best_gap = 2.0, 2.0
            for start in range(5):
                c0 = rng.standard_normal(len(HB))
                for which in (0, 1):
                    fun = (lambda c: alpha(c)[0]) if which == 0 else (lambda c: np.subtract(*alpha(c)))
                    r = minimize(fun, c0, method='Nelder-Mead',
                                 options={'maxiter': 700, 'xatol': 1e-6, 'fatol': 1e-9})
                    a, b = alpha(r.x)
                    best_a = min(best_a, a)
                    best_gap = min(best_gap, a - b)
            target = 0.78 if (N, n) == (3, 2) else 0.707
            check(best_gap >= -1e-9, f"alpha_n >= 1-q(1+q^2)||D||^2 at the numerical minimum, N={N}, n={n}")
            check(best_a >= target, f"min over D of alpha_n >= {target}, N={N}, n={n}")
            print(f"  N={N} n={n}: min_D alpha_n = {best_a:.5f} (needed {target}),"
                  f" min_D [alpha_n - bound] = {best_gap:.5f}")


# ---------------------------------------------------------------- Part B
def partB_constants():
    print("Part B: constants of Section 3")
    # q bounds: q < a iff N a > 1 + a^2 (0<a<1), as in the paper
    for N, a in [(3, Fr(382, 1000)), (4, Fr(268, 1000))]:
        check(N * a > 1 + a * a, f"q < {a} at N={N}")
    q3, q4 = qval(3), qval(4)
    # Theorem 3.5, linear bound after the tangent estimate sqrt(t) <= 7/10 + 5t/14
    check(all(sqrt(t) <= 0.7 + 5 * t / 14 + 1e-15 for t in np.linspace(0, 4, 40001)), "tangent bound on [0,4]")
    check(abs(0.7 + 5 * 1.96 / 14 - 1.4) < 1e-12, "tangent point t=1.96")
    lin = lambda al, be: Fr(9, 7) * al - Fr(5, 7) * be - Fr(7, 10)
    cases = {"N>=4": (Fr(707, 1000), Fr(3, 20)), "N=3, n!=2": (Fr(707, 1000), Fr(6, 25)),
             "N=3, n=2": (Fr(78, 100), Fr(8, 25))}
    for k, (al, be) in cases.items():
        check(lin(al, be) > Fr(1, 30), f"Theorem 3.5 constant > 1/30 ({k})")
        print(f"  Theorem 3.5, {k}: coefficient = {float(lin(al, be)):.5f} > 1/30")
    check(1 - q4 * (1 + q4 ** 2) > 0.707, "alpha >= 0.707 for N>=4")
    check(1 - q3 * (1 + q3 ** 2) * 2 / 3 > 0.707, "alpha >= 0.707 for N=3 (||D||^2 <= 2/3)")
    check(1 - q3 * (1 + q3 ** 2) / 2 > 0.78, "alpha_2 >= 0.78 for N=3")
    # ||D||^2 <= 2/3 for traceless Hermitian 3x3 with Tr D^2 = 1 (max at diag(2,-1,-1)/sqrt 6)
    rng = np.random.default_rng(2)
    worst = 0
    for _ in range(20000):
        x = rng.standard_normal(2); t = np.array([x[0], x[1], -x[0] - x[1]]); t /= np.linalg.norm(t)
        worst = max(worst, np.abs(t).max() ** 2)
    check(worst <= 2 / 3 + 1e-12, "||D||^2 <= 2/3 at N=3")
    # Theorem 3.7: alpha > 0.850 for all N >= 3, overlap < 0.553, final constant > 1/50
    for N in range(3, 200):
        q = qval(N)
        check(1 - q / (N * (1 - q * q)) > 0.850, f"Theorem 3.7 loss bound, N={N}")
        check(q + q * q / (1 - q * q) < 0.553, f"Theorem 3.7 overlap bound, N={N}")
    f = lambda al: 2 * al - sqrt(2 * al + 2 * 0.553)
    check(all(f(x) <= f(y) for x, y in zip(np.linspace(0.85, 1, 200), np.linspace(0.85, 1, 200)[1:])),
          "2a - sqrt(2a+1.106) increasing on [0.85,1]")
    check(f(0.85) > 1 / 50, "Theorem 3.7 constant > 1/50")
    print(f"  Theorem 3.7: 1-q/(N(1-q^2)) at N=3 = {1 - q3 / (3 * (1 - q3 ** 2)):.5f},"
          f" q+q^2/(1-q^2) at N=3 = {q3 + q3 ** 2 / (1 - q3 ** 2):.5f}, constant = {f(0.85):.5f}")
    # dimension inequality d_{l+m} = d_l d_m - d_{l-1} d_{m-1} >= (1-q^2) d_l d_m
    for N in range(3, 12):
        d = dims(N, 45); q = qval(N)
        for l in range(1, 22):
            for m in range(1, 22):
                check(d[l + m] == d[l] * d[m] - d[l - 1] * d[m - 1], f"run merging identity N={N}")
                check(d[l + m] >= (1 - q * q) * d[l] * d[m] * (1 - 1e-12), f"d_vw >= (1-q^2) d_v d_w, N={N}")
    # Corollary 3.8: rate 1 - (1/4)(1/50)^2 = 1 - 10^-4 exactly
    check(Fr(1, 4) * Fr(1, 50) ** 2 == Fr(1, 10 ** 4), "Corollary 3.8 rate 1-10^-4")
    print("  dimension inequalities, Corollary 3.8 rate: OK")


# ---------------------------------------------------------------- Part C
def mp_cdf(x):
    x = np.clip(x, 0, 4)
    return (4 * np.arcsin(np.sqrt(x) / 2) + np.sqrt(x * (4 - x))) / (2 * pi)


def partC_catpair():
    print("Part C: Lemma 10.1 (Monte Carlo, n=1500)")
    rng = np.random.default_rng(3)
    n = 1500
    def ginibre(r, c):
        return (rng.standard_normal((r, c)) + 1j * rng.standard_normal((r, c))) / sqrt(2 * r)
    X1, X2 = ginibre(n, n // 2), ginibre(n, n // 2)
    a, b = X1 @ X1.conj().T, X2 @ X2.conj().T
    p = a + b
    w, U = np.linalg.eigh(p)
    wi = np.where(w > 1e-12, w ** -0.5, 0)
    pm = (U * wi) @ U.conj().T
    q = pm @ a @ pm
    q = (q + q.conj().T) / 2
    u = (U * np.exp(2j * pi * mp_cdf(w))) @ U.conj().T
    wq, Uq = np.linalg.eigh(q)
    v = (Uq * np.exp(1j * pi * wq)) @ Uq.conj().T
    y = v @ u @ v.conj().T
    tr = lambda A: np.trace(A) / n
    inv = lambda A: A.conj().T
    vals = {
        "tr q": tr(q), "tr q^2 - tr q": tr(q @ q) - tr(q),
        "tr u": tr(u), "tr u^2": tr(u @ u), "tr v": tr(v),
        "tr y": tr(y), "tr u y": tr(u @ y), "tr u y* ": tr(u @ inv(y)),
        "tr u y u* y*": tr(u @ y @ inv(u) @ inv(y)),
        "tr u^2 y u y*": tr(u @ u @ y @ u @ inv(y)),
    }
    y1 = u @ y @ inv(u)
    vals["tr y y1 y* y1*"] = tr(y @ y1 @ inv(y) @ inv(y1))
    vals["tr y y1"] = tr(y @ y1)
    for k, z in vals.items():
        target = 0.5 if k == "tr q" else 0
        print(f"  {k:18s} = {z.real:+.4f}{z.imag:+.4f}i   (limit {target})")
        check(abs(z - target) < 0.03, f"Lemma 10.1 moment {k}")


def on_plus_row_moment(N, idx):
    """h(x_{i1}...x_{ik}) for the invariant row of the free real sphere, by the O_N^+ Weingarten formula."""
    k = len(idx)
    if k % 2:
        return 0.0
    def ncpairs(s):
        if not s:
            yield []
            return
        a = s[0]
        for j in range(1, len(s), 2):
            for L in ncpairs(s[1:j]):
                for R in ncpairs(s[j + 1:]):
                    yield [(a, s[j])] + L + R
    P = list(ncpairs(list(range(k))))
    def blocks_join(p1, p2):
        parent = list(range(k))
        def f(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for a, b in p1 + p2:
            parent[f(a)] = f(b)
        return len({f(x) for x in range(k)})
    G = np.array([[N ** (blocks_join(p1, p2) // 1) for p2 in P] for p1 in P], float)
    # Gram matrix entries are N^{|p1 v p2|}
    W = np.linalg.inv(G)
    delta = np.array([all(idx[a] == idx[b] for a, b in p) for p in P], float)
    return float(delta @ W @ np.ones(len(P)))


def partC_normal():
    print("Part C: Proposition 10.2 (GUE rows, n=300, N=3)")
    N, n = 3, 300
    rng = np.random.default_rng(4)
    S = []
    for _ in range(N):
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        S.append((A + A.conj().T) / (2 * sqrt(n)))
    targets = {"x1^2": on_plus_row_moment(N, (0, 0)), "x1^4": on_plus_row_moment(N, (0, 0, 0, 0)),
               "x1^2 x2^2": on_plus_row_moment(N, (0, 0, 1, 1)), "x1 x2 x1 x2": on_plus_row_moment(N, (0, 1, 0, 1))}
    check(abs(targets["x1^4"] - 2 / (N * (N + 1))) < 1e-12, "O_N^+ row moment h(x1^4) = 2/(N(N+1))")
    check(abs(targets["x1^2 x2^2"] - 1 / (N * (N + 1))) < 1e-12, "O_N^+ row moment h(x1^2 x2^2) = 1/(N(N+1))")
    print("  limits: " + ", ".join(f"{k}={v:.5f}" for k, v in targets.items()))
    tr = lambda A: np.trace(A).real / n
    D = np.eye(n)
    errs = []
    for lam in (0.2, 0.05, 0.0125, 0.003):
        for it in range(6000):
            Dn = np.linalg.inv(lam * np.eye(n) + sum(s @ D @ s for s in S))
            Dn = (Dn + Dn.conj().T) / 2
            delta = np.abs(Dn - D).max()
            D = 0.5 * D + 0.5 * Dn          # damped fixed point iteration
            if delta < 1e-10:
                break
        w, U = np.linalg.eigh(D)
        Dh = (U * np.sqrt(w)) @ U.conj().T
        X = [Dh @ s @ Dh for s in S]
        check(np.abs(sum(x @ x for x in X) - (np.eye(n) - lam * D)).max() < 1e-7, f"sum x_i^2 = 1 - lambda D at lambda={lam}")
        got = {"x1^2": tr(X[0] @ X[0]), "x1^4": tr(np.linalg.matrix_power(X[0], 4)),
               "x1^2 x2^2": tr(X[0] @ X[0] @ X[1] @ X[1]), "x1 x2 x1 x2": tr(X[0] @ X[1] @ X[0] @ X[1])}
        err = max(abs(got[k] - targets[k]) for k in got)
        errs.append(err)
        print(f"  lambda={lam:<7} iterations={it + 1:4d}  " +
              ", ".join(f"{k}={v:.5f}" for k, v in got.items()) + f"   max error={err:.4f}")
    check(errs[-1] < errs[0] and errs[-1] < 0.03, "Proposition 10.2: moments approach the invariant row as lambda decreases")


# ---------------------------------------------------------------- Part D
def haar_frames(rng, M, r, field, size):
    if field == 'R':
        G = rng.standard_normal((size, M, r))
    else:
        G = rng.standard_normal((size, M, r)) + 1j * rng.standard_normal((size, M, r))
    Q, R = np.linalg.qr(G)
    ph = np.diagonal(R, axis1=1, axis2=2)
    return Q * (ph / np.abs(ph))[:, None, :]


def partD():
    print("Part D: Propositions 12.4 and 12.5 (Monte Carlo on Haar frames)")
    rng = np.random.default_rng(5)
    M, r, size = 5, 2, 200000
    for field, delta in (('R', 1), ('C', 0)):
        # fixed projection p of rank r, random Haar orthonormal basis z_s of its range
        T = haar_frames(rng, M, r, field, 1)[0]
        p = T @ T.conj().T
        Wr = haar_frames(rng, r, r, field, size)            # Haar unitary/orthogonal in the range
        Z = np.einsum('ij,njs->nis', T, Wr)                  # columns z_s
        worst = 0
        for (i, k, l, m) in [(0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 1, 0), (0, 0, 1, 1), (0, 1, 2, 3), (2, 1, 3, 4)]:
            R_ = np.einsum('ns,ns,ns,ns->n', Z[:, i, :], Z[:, k, :].conj(), Z[:, l, :], Z[:, m, :].conj()).mean()
            formula = (p[i, k] * p[l, m] + p[i, m] * p[l, k] + delta * p[i, l] * p[k, m]) / (r + 1 + delta)
            worst = max(worst, abs(R_ - formula))
        print(f"  Prop 12.4 over {field}: max |Monte Carlo - formula| = {worst:.5f}")
        check(worst < 0.005, f"Proposition 12.4 over {field}")
    for r in (2, 3, 4):
        for field, beta in (('R', 0.5), ('C', 1.0)):
            Q = haar_frames(rng, 7, r, field, 100000)        # orthonormal r-frame in K^7, lines p_s
            w = np.abs(Q[:, 0, :]) ** 2                       # (p_s)_{11}
            F = (w ** 2).sum(1) / w.sum(1) ** 2
            mean = (beta + 1) / (r * beta + 1)
            print(f"  Prop 12.5 r={r} over {field}: mean F = {F.mean():.4f} (formula {mean:.4f}),"
                  f" range [{F.min():.4f}, {F.max():.4f}] in [1/r,1]")
            check(abs(F.mean() - mean) < 0.004, f"Proposition 12.5 mean, r={r}, {field}")
            check(F.min() >= 1 / r - 1e-12 and F.max() <= 1 + 1e-12, f"Proposition 12.5 support, r={r}, {field}")
    check(Fr(3, 2) / 2 == Fr(3, 4) and Fr(2, 1) / 3 == Fr(2, 3), "means 3/4 and 2/3 at r=2")


if __name__ == "__main__":
    np.set_printoptions(precision=5)
    partA_spaces()
    partA_overlap()
    partA_loss()
    partB_constants()
    partC_catpair()
    partC_normal()
    partD()
    print(f"All {len(OK)} checks passed.")
