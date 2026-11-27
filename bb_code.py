"""
Bivariate bicycle (BB) codes, e.g. IBM's [[144,12,12]] "gross" code.

    x = S_l (x) I_m,   y = I_l (x) S_m      (S_k = k x k cyclic shift)
    A = sum of 3 monomials, B = sum of 3 monomials
    H_X = [A | B],   H_Z = [B^T | A^T]

Every monomial is a permutation matrix, so each of the 6 terms of a check
matrix is a perfect matching between checks and one block of data qubits.
We use that fact to schedule syndrome extraction: one CNOT layer per term.


        bit1 bit2 bit3
H =   [  1    1    0  ]   ← check A touches bits 1,2
      [  0    1    1  ]   ← check B touches bits 2,3

If an error flips bit 2, the error vector is e = [0,1,0]. Then

    H · e = [1·0 + 1·1 + 0·0,  0·0 + 1·1 + 1·0] = [1, 1]   → both checks fire


pauli commute shortcut: even number of operations commute, odd dont. 

"""
from dataclasses import dataclass, field
import numpy as np


# Galois Field (2) helpers [where addition is XOR]
def gf2_rank(M: np.ndarray) -> int:
    M = (M.copy() % 2).astype(np.uint8)
    rows, cols = M.shape
    r = 0
    for c in range(cols):
        piv = np.nonzero(M[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        nz = nz[nz != r]
        M[nz] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """finds Basis (as rows - row echelon form RREF) of {v : M v = 0 mod 2}. 
    
    gives every pattern that doesnt trigger an alarm (checks represented by M).


    keeps only those that add something beyond the checks themselves (the rank increases)
    as candidates might just be existing stabilizer checks
    
    """
    M = (M.copy() % 2).astype(np.uint8)
    rows, cols = M.shape
    pivots, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        piv = np.nonzero(M[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        nz = nz[nz != r]
        M[nz] ^= M[r]
        pivots.append(c)
        r += 1
    free = [c for c in range(cols) if c not in set(pivots)]
    basis = np.zeros((len(free), cols), dtype=np.uint8)
    for i, f in enumerate(free):
        # we choose one free variable to be 1 at a time, while setting the other free variables to zero
        basis[i, f] = 1
        for row, pc in enumerate(pivots):
            if M[row, f]:
                # calculate what the pivot variables must be to satisfy:
                basis[i, pc] = 1
    return basis


def logical_operators(H_same: np.ndarray, H_other: np.ndarray) -> np.ndarray:
    """

    Logicals that commute with H_other and are not in rowspace(H_same).
    For logical Z: H_same = H_Z, H_other = H_X. (as we want z patterns so they must commute with x checks and not be simply the products of z checks).

    basically finds every pattern that passes the opposite-type checks, then remove the patterns that are already explained by our own stabilizer checks.


    """
    ker = gf2_nullspace(H_other) # get basis vectors (all patterns that pass the opposite checks); for logical Z this will be gf2_nullspace(H_X) and will give every possible z pattern that commutes with the X checks (but some of these maybe existing stabilisers)

    base_rank = gf2_rank(H_same) # get rank to see how many independent checks we already have
    chosen = []
    current = H_same.copy()
    for v in ker:
        trial = np.vstack([current, v])
        if gf2_rank(trial) > base_rank + len(chosen):
            chosen.append(v)
            current = trial
    return np.array(chosen, dtype=np.uint8)


# ---------------------------------------------------------------- BB code
def _shift(k: int, s: int) -> np.ndarray:
    return np.roll(np.eye(k, dtype=np.uint8), s, axis=1)


def _monomial(l: int, m: int, a: int, b: int) -> np.ndarray:
    # _mononomial builds x^a y^b
    
    # grid is lxm (12x6 for gross code)
    # x is shift in l direction, y is shift along the m direction
    # Kronecker product to combine the 2 1-D shifts to 1 2-D\ shift. Result is still a permutation now of size 72x72 (12x6)
    
    # adding the three shifts together. For the gross code:
    # A = x³ + y + y²        (A_terms = [(3,0), (0,1), (0,2)]) ; found by IBM to be the best check functions
    # B = y³ + x + x²        (B_terms = [(0,3), (1,0), (2,0)])
    # each row of A has 3 1s meanign 3 qbits, same for B.
    # x cube means shift all 3 qbits in horizontal direction
    # y square means shift 2 positions vertically

    return np.kron(_shift(l, a), _shift(m, b)).astype(np.uint8)


@dataclass
class BBCode:
    l: int
    m: int
    A_terms: list  # list of (a, b) meaning x^a y^b
    B_terms: list
    name: str = "bb"
    hx: np.ndarray = field(init=False)
    hz: np.ndarray = field(init=False)
    lx: np.ndarray = field(init=False)
    lz: np.ndarray = field(init=False)
    x_layers: list = field(init=False)  # list of 6 arrays: data index per X check
    z_layers: list = field(init=False)  # list of 6 arrays: data index per Z check

    def __post_init__(self):
        l, m = self.l, self.m
        lm = l * m
        A_mats = [_monomial(l, m, a, b) for a, b in self.A_terms]
        B_mats = [_monomial(l, m, a, b) for a, b in self.B_terms]
        A = sum(A_mats) % 2
        B = sum(B_mats) % 2
        self.hx = np.hstack([A, B]).astype(np.uint8)
        self.hz = np.hstack([B.T, A.T]).astype(np.uint8)
        assert not ((self.hx @ self.hz.T) % 2).any(), "checks do not commute"

        # CNOT layers. X check i touches data j in layer t.

        # H_X = [A | B]: A terms act on left block, B terms on right block.
        # parity check matrices (tables describing which qbits belong participate in which checks)

        # data qbits come from left and right direction, in 2 blocks of 72 = 144
        # each X-check: 3 qubits on the left + 3 on the right = weight 6
        self.x_layers = [P.argmax(axis=1) for P in A_mats] + \
                        [P.argmax(axis=1) + lm for P in B_mats]
        # H_Z = [B^T | A^T]
        self.z_layers = [P.T.argmax(axis=1) for P in B_mats] + \
                        [P.T.argmax(axis=1) + lm for P in A_mats]
        self._check_layers()

        # H_X · H_Zᵀ = A·B + B·A. Shifts on a torus commute (moving right then up is the same as moving up then right), so A·B = B·A, and anything plus itself is 0 mod 2. (beauty of the math)



        # mathematically, logical operators are a pattern of flips that : 
        #       1. commute with all the checks (so it triggers no alarms like the stablisers Z_1 Z_2 and X_1 X_2)
        #       2. is not just a product of the checks (so it actually changes the stored data)
        # they find "fooled decoders"
        self.lz = logical_operators(self.hz, self.hx)
        self.lx = logical_operators(self.hx, self.hz)

    def _check_layers(self):
        for H, layers in ((self.hx, self.x_layers), (self.hz, self.z_layers)):
            rebuilt = np.zeros_like(H)
            for lay in layers:
                assert len(set(lay.tolist())) == len(lay), "layer is not a matching"
                rebuilt[np.arange(H.shape[0]), lay] ^= 1
            assert (rebuilt == H).all(), "layers do not reproduce H"

    @property
    def n(self) -> int:
        return self.hx.shape[1]

    @property
    def k(self) -> int:
        # number of qbits.

        # rank checks how many qbits are independent as some checks are combination of others.
        # for the gross code, 72 X-checks have rank 66, because 6 are redundant.

        # each independent check uses up one qbit worth of freedom
        # whats left over is encoded information 144 -66 - 66 = 12 logical qbits.

        # gf2 rank is gaussian elimination (row reduction with xor instead of subtraction)
        return self.n - gf2_rank(self.hx) - gf2_rank(self.hz)

    def summary(self) -> str:
        return (f"{self.name}: n={self.n}, k={self.k}, "
                f"#X checks={self.hx.shape[0]}, #Z checks={self.hz.shape[0]}, "
                f"check weight={int(self.hx.sum(1).max())}")


# Codes from Bravyi et al., Nature 627, 778 (2024), Table 3.
CODES = {
    # [[72,12,6]]
    "bb72": dict(l=6, m=6, A_terms=[(3, 0), (0, 1), (0, 2)],
                 B_terms=[(0, 3), (1, 0), (2, 0)]),
    # [[90,8,10]]
    "bb90": dict(l=15, m=3, A_terms=[(9, 0), (0, 1), (0, 2)],
                 B_terms=[(0, 0), (2, 0), (7, 0)]),
    # [[144,12,12]]  "gross code"
    # The code distance (12 for the gross code) is the smallest number of qubit flips that forms a logical operator.
    "gross": dict(l=12, m=6, A_terms=[(3, 0), (0, 1), (0, 2)],
                  B_terms=[(0, 3), (1, 0), (2, 0)]),
}


def get_code(name: str) -> BBCode:
    return BBCode(name=name, **CODES[name])


if __name__ == "__main__":
    for name in CODES:
        c = get_code(name)
        print(c.summary(), "| #logical Z:", len(c.lz), "| #logical X:", len(c.lx))
