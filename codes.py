"""beyond bb_code.py: generic CSS codes and quasi-cyclic lifted-product (LP) codes.

    get_any_code("bb72")      -> bb_code.get_code
    get_any_code("lp208")     -> the Stage 5 lifted-product code (see LP_CODES)

A CSSCode exposes the same attributes circuit.py / circuit_loss.py use (n, hx, hz, lx, lz, z_layers, x_layers), so the same syndrome-extraction circuit and noise model apply.

Lifted product (Panteleev & Kalachev 2021, arXiv:2012.04068): over R = F2[x]/(x^L - 1),
for a base matrix A (m x n) of monomials x^a and B = A* (conjugate transpose, x^a -> x^-a),
    HX = [ A (x) I_{mB} , I_{mA} (x) B ]       
    for 3x4: (copy A 4 times)    (copy B 3 times)

    HZ = [ I_{nA} (x) B* , A* (x) I_{nB} ]

data qbits = number of columns

with each ring element expanded to an L x L circulant. HX HZ^T = AB + AB = 0 (R is commutative like before).
For A with all-monomial entries, every check has weight m + n and every qubit degree <= max(m, n).
"""
from dataclasses import dataclass, field

import numpy as np

from bb_code import get_code as get_bb_code
from bb_code import gf2_rank, logical_operators, gf2_nullspace

# Stage 5 code(s): exponent matrices found by search_lp() below (k and distance checked there).
LP_CODES = {
    # name: (L, exponent matrix of A, m x n).  [[200, 20, <=10]]: 3x4 base, lift 8, weight-7 checks;
    # distance bound from 5000 randomised-search iterations for both X and Z logicals.

    """
    A = [ x⁰  x⁰  x⁰  x⁰ ]
        [ x⁰  x⁶  x⁵  x⁵ ]
        [ x⁰  x⁷  x⁷  x² ] 3 rows x4 shifts

    replacing each entry with its 8x8 shift matrix "lifts" A into 24x32 binary matrix.
    12 numbers describe the whole code.

    the resulting numbers from A being 3x4 and L=8:
        - data qbits (4.4+3.3)x8=200
        - x checks: 3.4.8 = 96, z checks: 4.3.8 = 96, so 192 checks
        - every check touches 3+4=7 qbits (in bb72 it touched 6 cnots)
        - logical qbits k=20
    """
    "lp200": (8, [[0, 0, 0, 0], [0, 6, 5, 5], [0, 7, 7, 2]]), # base matrix
}


def circulant(L, a):
    """L x L matrix of the monomial x^a (cyclic shift by a).
    
    eg: with L=4 and a = 1
    x¹ =    0 1 0 0
            0 0 1 0
            0 0 0 1
            1 0 0 0      ← each row has one 1, shifted one place
    """
    return np.roll(np.eye(L, dtype=np.uint8), a % L, axis=1)


def ring_kron(E, k_left, k_right, L, conj=False, transpose=False):
    """Expand (I_{k_left} (x) M (x) I_{k_right}) where M has monomial exponents E (-1 = zero)."""
    E = np.asarray(E)
    if transpose:
        E = E.T # start by swapping rows and colmn
    r, c = E.shape
    
    out = np.zeros((k_left * r * k_right * L, k_left * c * k_right * L), dtype=np.uint8) # the empty block

    for b in range(k_left): # each left copy
        for i in range(r):
            for j in range(c):
                if E[i, j] < 0:
                    continue
                a = (-E[i, j]) if conj else E[i, j]
                blk = circulant(L, a) # 8x8 shift matrix x^a
                for s in range(k_right): # each right copy
                    ri = ((b * r + i) * k_right + s) * L # where this 8x8 tile goes (row)
                    cj = ((b * c + j) * k_right + s) * L # colmn
                    out[ri:ri + L, cj:cj + L] = blk
    return out


def lifted_product(E, L):
    """LP(A, A*) parity checks for exponent matrix E of A (m x n)."""
    E = np.asarray(E) # base matrix of shift amnts which is A
    m, n = E.shape # for A: m = 3, n=4
    
    # A (x) I_{mB}, mB = n  |  I_{mA} (x) B, B = A* (n x m)

    hx = np.hstack([kron_right(E, n, L) # left block : A (x) I_4 
    , kron_left(E, m, L, conj=True, transpose=True)]) # right block: I_3 (x) B
    

    # I_{nA} (x) B*, B* = A (m x n)   |  A* (x) I_{nB}, nB = m

    hz = np.hstack([kron_left(E, n, L), # left block: I_4 (x) B* (since B*=A)
     kron_right(E, m, L, conj=True, transpose=True)]) # right block: A* (x) I_3

    # now A-> B=A*
    return hx % 2, hz % 2


def kron_right(E, k, L, conj=False, transpose=False):      # M (x) I_k
    return ring_kron(E, 1, k, L, conj, transpose)


def kron_left(E, k, L, conj=False, transpose=False):       # I_k (x) M
    return ring_kron(E, k, 1, L, conj, transpose)


def edge_color_layers(H):
    """
    in bb72 each shift term gave a ready-made perfect matching (every check paired with a different qbit), so 6 terms meant 6 cnot layers for free.
    for a general code, thats not automatic.
    requirement is the same: wihtin one layer, each qbit can be in at most one CNOT.
    so we use a graph: checks on one side, qbits on the other, an edge for each 'check uses qbit'. each layer must be a set of edges where no two share an end. choosing layers is therefore colouring the edges so that no two edges of the same colours meet. therefore konig's theorem : 2 sided bipartite graph with delta = 7

    Split the Tanner graph of H into CNOT layers: layer[i] = qubit coupled to check i.

    Bipartite edge colouring with Delta colours (Konig) via alternating-path recolouring.
    Requires every check to have the same weight w >= max qubit degree, so each colour class
    touches every check exactly once (a full layer, as circuit.py expects).
    """
    H = np.asarray(H) % 2
    mchk, nq = H.shape
    w = int(H.sum(1).max())
    assert (H.sum(1) == w).all(), "checks must have equal weight"
    assert H.sum(0).max() <= w, "a qubit has degree > check weight"
    col_c = [dict() for _ in range(mchk)]          # check -> {colour: qubit}
    col_q = [dict() for _ in range(nq)]            # qubit -> {colour: check}
    for i, j in zip(*np.nonzero(H)):
        a = next(c for c in range(w) if c not in col_c[i])      # free at check i
        b = next(c for c in range(w) if c not in col_q[j])      # free at qubit j
        if a != b and a in col_q[j]:
            # flip the a/b alternating path starting at qubit j
            path, node, side, cur = [], j, "q", a
            while True:
                nxt = (col_q[node] if side == "q" else col_c[node]).get(cur)
                if nxt is None:
                    break
                path.append((node, nxt, side, cur) if side == "q" else (nxt, node, "q", cur))
                node, side = nxt, ("c" if side == "q" else "q")
                cur = b if cur == a else a
            for q_, c_, _, colr in path:                # remove, then re-add swapped
                del col_q[q_][colr], col_c[c_][colr]
            for q_, c_, _, colr in path:
                new = b if colr == a else a
                col_q[q_][new], col_c[c_][new] = c_, q_
        col_c[i][a], col_q[j][a] = j, i
    layers = [np.array([col_c[i][c] for i in range(mchk)]) for c in range(w)]
    for lay in layers:
        assert len(set(lay.tolist())) == mchk, "a qubit is used twice in one layer"
    return layers


@dataclass
class CSSCode:
    name: str
    hx: np.ndarray # in our case, A has 3 rows x 4 copies = 12 x 8 = 96 X-checks
    hz: np.ndarray # B has 4 rows x 3 copies = 12 x 8 = 96 Z-checks
    # so total 192 checks
    lx: np.ndarray = field(init=False)
    lz: np.ndarray = field(init=False)
    z_layers: list = field(init=False)
    x_layers: list = field(init=False)

    def __post_init__(self):
        self.hx, self.hz = self.hx.astype(np.uint8) % 2, self.hz.astype(np.uint8) % 2
        assert not ((self.hx.astype(int) @ self.hz.T.astype(int)) % 2).any(), "not CSS"
        self.lz = logical_operators(self.hz, self.hx)
        self.lx = logical_operators(self.hx, self.hz)
        self.z_layers = edge_color_layers(self.hz)
        self.x_layers = edge_color_layers(self.hx)

    @property
    def n(self):
        return self.hx.shape[1]

    @property
    def k(self):
        return self.n - gf2_rank(self.hx) - gf2_rank(self.hz)


def distance_upper_bound(H_same, L_other, iters=2000, seed=0):
    """
    note: in bb72, distance (6) is exactly known. for a 200 qbit code, finding the smallest logical operator is a very hard search.

    randomised search for low-weight logicals: vectors in ker(H_same) that anticommute with some logical in L_other. 
    Returns the minimum weight found (an upper bound on d).
    
    Each iteration: random column permutation, row-reduce a kernel basis to systematic form, try every row and every pair of rows.
    """
    rng = np.random.default_rng(seed)
    K = gf2_nullspace(H_same).astype(np.uint8)
    n = K.shape[1]
    best, best_vec = n, None
    Lo = L_other.astype(np.uint8)
    for _ in range(iters):
        perm = rng.permutation(n)
        M = K[:, perm].copy()
        r = 0
        for col in range(n):
            piv = np.nonzero(M[r:, col])[0]
            if len(piv) == 0:
                continue
            p = r + piv[0]
            M[[r, p]] = M[[p, r]]
            rows = np.nonzero(M[:, col])[0]
            rows = rows[rows != r]
            M[rows] ^= M[r]
            r += 1
            if r == M.shape[0]:
                break
        cand = [M[i] for i in range(r)]
        cand += [M[i] ^ M[j] for i in range(min(r, 40)) for j in range(i + 1, min(r, 40))]
        for v in cand:
            w = int(v.sum())
            if 0 < w < best:
                vv = np.empty(n, np.uint8)
                vv[perm] = v
                if ((Lo.astype(int) @ vv) % 2).any():
                    best, best_vec = w, vv
    return best, best_vec


def get_any_code(name):
    if name in LP_CODES:
        L, E = LP_CODES[name]
        hx, hz = lifted_product(E, L)
        return CSSCode(name, hx, hz)
    return get_bb_code(name)


def search_lp(m, n, L, tries=200, iters=300, seed=0):
    """Random exponent matrices (first row/column fixed to 0, a common normalisation);
    keep the best (k, distance bound). Prints candidates as it goes."""
    rng = np.random.default_rng(seed)
    best = None
    for t in range(tries):
        E = rng.integers(0, L, size=(m, n))
        E[0, :] = 0
        E[:, 0] = 0
        hx, hz = lifted_product(E, L)
        if ((hx.astype(int) @ hz.T.astype(int)) % 2).any():
            continue
        k = hx.shape[1] - gf2_rank(hx) - gf2_rank(hz)
        if k == 0:
            continue
        lz = logical_operators(hz, hx)
        d, _ = distance_upper_bound(hz, lz, iters=iters, seed=t)
        key = (d, k)
        if best is None or key > best[0]:
            best = (key, E.copy())
            print(f"try {t}: [[{hx.shape[1]},{k},<={d}]]  E={E.tolist()}", flush=True)
    return best
