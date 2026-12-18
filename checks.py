"""Finite checks for Affine homogeneous spaces: analytic aspects.
Run with Python 3.10+ and NumPy, without -O. Fixed seeds, no downloads or input files.
The finite tests supplement the proofs, which do not rely on this file.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import numpy as np


def gap_constants():
    # Section 3 and the two-factor estimate used in Theorem 4.1.
    # q decreases with N. q < a follows from N*a > 1+a^2, 0<a<1.
    for n, a in [(3, F(382, 1000)), (4, F(268, 1000))]:
        assert 0 < a < 1 and n*a > 1+a*a
        norm_squared = F(2, 3) if n == 3 else 1
        assert 1 - a*(1+a*a)*norm_squared > F(707, 1000)
        if n == 4:
            assert (1+a*a)**2-1 < F(3, 20)
        if n == 3:
            assert 1 - a*(1+a*a)/2 > F(78, 100)
            assert a*a < F(146, 1000) and 8 - 1/(a*a) < F(1151, 1000)
            b = F(1151, 1000)
            assert b*(b-F(8, 9)) < (F(240, 146)-1)**2
            assert 9*a*a-1 < F(8, 25)
            assert a+a*a/(1-a*a) < F(553, 1000)
            assert a/(3*(1-a*a)) < F(1491, 10000)
            assert a+a*a < F(528, 1000)
    def tangent(x, y):
        return (9*x-5*y)/7-F(7, 10)
    configurations = [(F(707, 1000), F(6, 25)), (F(78, 100), F(8, 25)),
                      (F(707, 1000), F(3, 20))]
    assert min(tangent(x, y) for x, y in configurations) > F(1, 30)
    assert (2*F(85, 100)-F(1, 50))**2 > 2*(F(85, 100)+F(553, 1000))
    for r in (1, 2):
        assert tangent(1-r*F(1491, 10000), F(528, 1000)**r) > F(1, 400)
    print("Gap bounds 1/30, 1/50, 1/400 verified by rational arithmetic")


@lru_cache(None)
def kernel(n, length):
    # Direct nullspace of the stacked neighboring caps, not the recursion.
    if length <= 1:
        return np.eye(n**length)
    cap = np.eye(n).reshape(1, -1)
    stack = np.vstack([np.kron(np.eye(n**i), np.kron(cap, np.eye(n**(length-2-i))))
                       for i in range(length-1)])
    _, s, vh = np.linalg.svd(stack, full_matrices=True)
    basis = vh[(s > 1e-8).sum():].T
    assert np.linalg.norm(stack @ basis) < 1e-9
    return basis


def overlap(n, m):
    # n is the matrix size, m the length of the input word.
    h, k, v = kernel(n, 2), kernel(n, m), kernel(n, m+2)
    d, t = k.shape[1], v.shape[1]
    assert t == n*kernel(n, m+1).shape[1]-d
    l = np.stack([v.T @ np.kron(e[:, None], k) for e in h.T])
    r = np.stack([v.T @ np.kron(k, e[:, None]) for e in h.T])
    mixed = lambda p, q: (d/t)*np.einsum("ijt,iju->tu", p, q)
    for maps in (l, r):
        assert np.linalg.norm(mixed(maps, maps)-np.eye(d)) < 1e-9
    true_overlap = np.linalg.norm(mixed(l, r), 2)
    bound = (0.32 if m == 2 else 0.24) if n == 3 else 0.15
    assert true_overlap < bound
    # Check every proper rank, using the least eigenvalue of the average.
    for rank in range(1, n):
        D = np.diag([1.0]*rank+[0.0]*(n-rank))-(rank/n)*np.eye(n)
        coeff = h.T @ D.ravel()/np.linalg.norm(D)
        left, right = (np.einsum("i,ijk->jk", coeff, T) for T in (l, r))
        alpha = np.linalg.eigvalsh((left.T @ left+right.T @ right)/2)[0]
        assert alpha >= (0.78 if (n, m) == (3, 2) else 0.707)
    print("N=%d length=%d  dimensions=%d,%d  overlap=%.8f  bound=%.2f" %
          (n, m, d, t, true_overlap, bound))


def scaling(limit):
    # Lemmas 9.1 and 9.2. All exponents below are multiplied by k^2.
    for k in range(1, limit+1):
        m, l0 = (k+1)//2, (10*k+20)//21
        j = lambda l: min(11*l//10, k-l)
        assert j(m) == k-m and j(l0) == k-l0
        assert 42*(k+1-l0-(m-1)) >= k
        for l in range(1, m+1):
            v = j(l)
            assert v >= l-1 and (l > k//2 or v >= l)
            if l < l0:
                r = v + 1
                s = 20*r//21
                assert s < r <= k and 21*(r-s) >= r and 21*(s+1) > 22*l
            g = k-l-v
            assert g >= 0
            # Tuple of complex small-ball exponent, complex chart
            # dimension, actual real noise dimension, quadratic term.
            for a,b,d,c in [(6*l*(k-v), 2*(l*(k-l)+v*(k-v)), 3*l*(k-v), 218),
                            (3*l*(l+2*g), 2*(l*(k-l)+v*g), 3*(l*(l+1)//2+l*g), 298)]:
                assert 4*(a-b) >= k*l and k*l <= a <= 7*k*l and b <= 7*k*l
                if 2*l <= k:
                    assert 100*(a-b) >= 180*k*l-c*l*l
                else:
                    assert v == k-l
                # Over R we halve both exponents. A symmetric l-block
                # contributes l(l+1)/2 parameters, at least l^2/2.
                assert 2*d >= a and b % 2 == 0
                assert 8*(d-b//2) >= k*l
    print("Real and complex corner exponents and median ranks checked through k =", limit)


def charts():
    # Lemma 9.1. Test independent and nested graphs, including empty
    # blocks. Dyadic entries let us take exact finite differences on
    # the small integer grids below, even for complex coordinates.
    rng = np.random.default_rng(20261218)
    count = 0
    for real,nested in product((False,True), repeat=2):
        def entries(h,w):
            x = rng.integers(-2,3,(h,w)).astype(float)
            if not real:
                x = x + 1j*rng.integers(-2,3,(h,w))
            return x
        star = lambda x: x.conj().T
        attained = 0
        for k in [1,2,3,4,5,8,11,20,21,24]:
            for l in range(1,(k+1)//2+1):
                j = min(11*l//10, k-l)
                g = k-l-j
                shapes = [(j,l),(g,l),(g,j)] if nested else [(k-l,l),(j,k-j)]
                params = [(entries(*shape),entries(*shape)) for shape in shapes]
                assert sum(x.size for x,_ in params) == l*(k-l)+j*(g if nested else k-j)
                a = entries(k,k)
                if nested:
                    a = a+star(a)
                values = []
                for t in range(5):
                    w = [(x+t*y)/128 for x,y in params]
                    if nested:
                        A,B,T = w
                        U = np.vstack((np.eye(l),A,B))
                        V = np.block([[np.eye(l), np.zeros((l,g))],
                                      [A+star(T)@B, -star(T)],
                                      [np.zeros((g,l)), np.eye(g)]])
                        W = np.vstack((-star(A)-star(B)@T,np.eye(j),T))
                        assert np.array_equal(V @ np.vstack((np.eye(l),B)), U)
                    else:
                        A,B = w
                        U = np.vstack((np.eye(l),A))
                        V = np.vstack((np.eye(k-j),B))
                        W = np.vstack((-star(B),np.eye(j)))
                    assert np.count_nonzero(star(V) @ W) == 0
                    assert V.shape == (k,k-j) and W.shape == (k,j)
                    P,Q = (X @ np.linalg.solve(star(X)@X,star(X)) for X in (U,V))
                    if nested:
                        assert np.linalg.norm(Q@P-P) < 1e-11
                    for X in (U,V):
                        assert np.linalg.svd(X,compute_uv=False)[-1] >= 1-1e-12
                    F = star(V)@a@U
                    f,g0 = np.linalg.norm(F), np.linalg.norm(Q@a@P)
                    assert g0 <= f+1e-10
                    assert f <= np.linalg.norm(U,2)*np.linalg.norm(V,2)*g0+1e-10
                    values.append(F)
                    count += 1
                # Along a real affine line the degree is at most 2
                # for independent graphs and at most 3 for flags.
                deg = 3 if nested else 2
                assert not np.any(np.diff(values,n=deg+1,axis=0))
                attained += bool(np.any(np.diff(values,n=deg,axis=0)))
        assert attained
    print("Graph, corner norm and degree tests passed on", count, "real or complex chart samples")


def convexity():
    # Lemma 9.2. Start with balanced b and specify diagonal scaling
    # exponents. This gives test instances with a known minimizer.
    rng = np.random.default_rng(1293)
    count = 0
    for k,real,symmetric in product((1,2,5,9), (True,False), (True,False)):
        I = np.eye(k)
        star = lambda x: x.conj().T
        b = []
        for i in range(3):
            u = I[rng.permutation(k)]
            if not real:
                u = u * np.exp(1j*rng.uniform(-1,1,k))
            if symmetric:
                u = u @ I[::-1] @ star(u)
            b.append(u/np.sqrt(3))
        b = np.stack(b)
        for span in (0.25,2.0,6.0):
            h = rng.uniform(-span,span,k)
            j = h if symmetric else rng.uniform(-span,span,k)
            sigma = h[:,None]+j[None,:]
            z = b*np.exp(-sigma/2)
            wt = abs(z)**2/k
            f = lambda t: np.sum(wt*np.exp(t*sigma))-t*np.mean(h+j)
            df = lambda t: np.sum(wt*sigma*np.exp(t*sigma))-np.mean(h+j)
            assert abs(df(1)) < 1e-10
            E = f(1)-f(0)-df(0)
            E0 = np.sum(wt*(np.expm1(sigma)-sigma))
            assert np.isclose(E,E0,rtol=1e-11,atol=1e-11)
            cost = np.sum(abs(b-z)**2)/k
            assert np.isclose(cost,f(0)+f(1)-2*f(0.5),rtol=1e-11,atol=1e-11)
            assert min(cost,E) >= -1e-10 and max(cost,E) <= -df(0)+1e-10
            count += 1
    print("Scaling derivative and distance identities checked on", count, "balanced examples")


def sharp_example():
    # Proposition 9.4. Remove all radicals for an exact rational test.
    # The physical entries are sqrt(w_i) A_i and sqrt(w_i) C_i / s
    # with s^2=1-e/2. Further entries, if any, are zero.
    count = 0
    for k in (2,4,6,10,16):
        I = np.eye(k,dtype=object)
        P = I.copy()
        P[k//2:,:] = 0
        Q = I-P
        flip = np.roll(I,k//2,axis=0)
        A,C = (flip,2*P), (flip,I)
        for e in [F(1,2),F(1,3),F(5,19),F(1,16),F(1,10000)]:
            weights = (1-e,e/2)
            s2 = 1-e/2
            def products(U,V):
                return sum(w*(u.T@v) for w,u,v in zip(weights,U,V))
            L = products(A,A)
            assert np.array_equal(L,I+e*(P-Q))
            assert np.array_equal((L-I)@(L-I),e**2*I)
            assert np.trace(L) == k
            assert np.array_equal(products(C,C),s2*I)
            assert np.trace(products(A,C)) == k*s2
            # All matrices are symmetric. Thus both marginals of b
            # equal I and the normalized inner product with a equals s.
            # An independent optimality certificate is a_i=s(P b_i+b_i P).
            # For balanced y the distance squared minus (2-2s) equals
            # s times the sum of ||P(y_i-b_i)||_2^2 + ||(y_i-b_i)P||_2^2.
            for u,v in zip(A,C):
                assert np.array_equal(u,u.T) and np.array_equal(v,v.T)
                assert np.array_equal(u,P@v+v@P)
            assert (1-e/4)**2 >= s2  # 2-2s >= e/2
            count += 1
    print("Sharp example and optimality certificate checked exactly on", count, "rational cases")


def clifford(m,n):
    # The commutator of two ordered words has the sign given by the
    # number of unequal pairs within each leg. Test against generators.
    size = 1 << (m+n)
    split = (1 << m)-1
    def parity(x):
        return x.bit_count() & 1
    def signs(x, y):
        return parity(x & y) ^ (parity(x & split)*parity(y & split)) ^ (parity(x >> m)*parity(y >> m))
    C = [x for x in range(size) if not parity(x)]
    E = [x for x in C if not parity(x & split)]
    gens_E = [1 | (1 << j) for j in range(1,m)] + [(1 << m) | (1 << j) for j in range(m+1,m+n)]
    gens_C = gens_E + [1 | (1 << m)]
    def commuting(E1,gens):
        return {x for x in E1 if not any(signs(x,y) for y in gens)}
    zc,ze = commuting(C,gens_C),commuting(E,gens_E)
    assert commuting(C,gens_E) == (zc if m%2 and n%2 else ze)
    b = 2**((m-1)//2+(n-1)//2)
    assert len(ze) == 2**((1-m%2)+(1-n%2)) and len(E) == len(ze)*b*b
    assert len(zc) == 1 + (m%2 == n%2)
    assert len(C) == len(zc)*(b if m%2 and n%2 else 2*b)**2


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    gap_constants()
    for n,m in [(3,1), (3,2), (3,3), (4,1), (4,2), (5,1)]:
        overlap(n,m)
    scaling(1000)
    charts()
    convexity()
    sharp_example()
    for m,n in product(range(2,8), repeat=2):
        clifford(m,n)
    print("Clifford centers and commutants verified for all 2 <= M,N <= 7")
    print("All checks passed.")
