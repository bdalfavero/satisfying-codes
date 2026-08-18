"""Exact distance of a stabilizer code.

discover_code proves a code has distance at least d (every error of weight below
d anticommutes with some stabilizer). It does not report the true distance: the
minimum weight of a nontrivial logical operator, that is, a Pauli that commutes
with every stabilizer but is not itself in the stabilizer group.

This certifies the exact distance. A Pauli P (in symplectic form) is a logical
operator iff it lies in the normalizer N(S) but not in the stabilizer group S.
In the symplectic picture:

  - P in N(S): P commutes with every generator (symplectic product 0).
  - P not in S, i.e. nontrivial in N(S)/S: P anticommutes with at least one of a
    basis of logical operators (the symplectic form on N(S)/S is nondegenerate,
    so a class is nonzero iff it pairs nontrivially with some basis element).

We compute a logical-operator basis by GF(2) linear algebra on the stabilizer
check matrix, then minimize the weight of P over those two constraints with the
same RC2 MaxSAT encoding used elsewhere (2n symplectic variables, parities by
Tseitin XOR). The result is the code's exact distance and a minimum-weight
logical witness.
"""

import numpy as np
import stim
from pysat.examples.rc2 import RC2
from pysat.formula import IDPool, WCNF


def _to_symplectic(stab: stim.PauliString) -> np.ndarray:
    """Pauli -> length-2n vector [x | z] over GF(2)."""
    sx, sz = stab.to_numpy()
    return np.concatenate([sx.astype(np.uint8), sz.astype(np.uint8)])


def _rref_gf2(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2); returns (R, pivot columns)."""
    R = (M.copy() % 2).astype(np.uint8)
    rows, cols = R.shape
    pivots = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if R[i, c]), None)
        if piv is None:
            continue
        R[[r, piv]] = R[[piv, r]]
        for i in range(rows):
            if i != r and R[i, c]:
                R[i] ^= R[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return R, pivots


def _rank_gf2(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    return len(_rref_gf2(M)[1])


def _null_space_gf2(M: np.ndarray) -> list[np.ndarray]:
    """Basis of {v : M v = 0} over GF(2)."""
    rows, cols = M.shape
    R, pivots = _rref_gf2(M)
    pivot_set = set(pivots)
    free = [c for c in range(cols) if c not in pivot_set]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.uint8)
        v[f] = 1
        for ri, pc in enumerate(pivots):
            v[pc] = R[ri, free].dot(v[free]) % 2
        basis.append(v)
    return basis


def _in_span_gf2(rows: list[np.ndarray], v: np.ndarray) -> bool:
    base = np.array(rows, dtype=np.uint8) if rows else np.zeros((0, v.size), np.uint8)
    return _rank_gf2(np.vstack([base, v])) == _rank_gf2(base)


def logical_operators(stabilizers: list[stim.PauliString]) -> list[stim.PauliString]:
    """A basis of logical operators (representatives of N(S)/S).

    Returns 2k Paulis, where k = n - rank(stabilizers). Each commutes with every
    stabilizer and is independent of the stabilizer group; together they pair
    nondegenerately under the symplectic form, so a Pauli in N(S) is a stabilizer
    iff it commutes with all of them."""
    n = len(stabilizers[0])
    G = np.array([_to_symplectic(s) for s in stabilizers], dtype=np.uint8)
    # symplectic-product constraint matrix: row i is generator i with x/z halves
    # swapped, so (M v)_i = symplectic_product(v, g_i).
    M = np.concatenate([G[:, n:], G[:, :n]], axis=1)
    null_basis = _null_space_gf2(M)                      # spans N(S), dim n + k
    independent = [g for g in G]                         # stabilizer rows
    logicals = []
    for b in null_basis:
        if not _in_span_gf2(independent, b):
            independent.append(b)
            logicals.append(b)
    out = []
    for v in logicals:
        xs, zs = v[:n], v[n:]
        codes = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
        out.append(stim.PauliString([codes[(int(xs[i]), int(zs[i]))] for i in range(n)]))
    return out


def code_distance(stabilizers: list[stim.PauliString]) -> tuple[int, stim.PauliString]:
    """Exact distance: minimum weight of a nontrivial logical operator.

    Returns (distance, witness). The witness is a minimum-weight Pauli that
    commutes with every stabilizer but is not in the stabilizer group."""
    n = len(stabilizers[0])
    logicals = logical_operators(stabilizers)
    if not logicals:
        raise ValueError("code has no logical qubits (k = 0); distance undefined")

    pool = IDPool()
    xs = [pool.id() for _ in range(n)]
    zs = [pool.id() for _ in range(n)]
    wcnf = WCNF()

    def reify_parity(literals: list[int]) -> int | None:
        """Fresh variable equal to XOR(literals); None if there are none."""
        if not literals:
            return None
        acc = literals[0]
        for lit in literals[1:]:
            out = pool.id()
            wcnf.append([-out, -acc, -lit])
            wcnf.append([-out, acc, lit])
            wcnf.append([out, -acc, lit])
            wcnf.append([out, acc, -lit])
            acc = out
        return acc

    # commute with every stabilizer: symplectic product is even (parity 0).
    for stab in stabilizers:
        sx, sz = stab.to_numpy()
        lits = [xs[i] for i in range(n) if sz[i]] + [zs[i] for i in range(n) if sx[i]]
        p = reify_parity(lits)
        if p is not None:
            wcnf.append([-p])

    # nontrivial: anticommute with at least one logical (some parity is odd).
    anti = []
    for lg in logicals:
        lx, lz = lg.to_numpy()
        lits = [xs[i] for i in range(n) if lz[i]] + [zs[i] for i in range(n) if lx[i]]
        p = reify_parity(lits)
        if p is not None:
            anti.append(p)
    wcnf.append(anti)  # OR: at least one anticommutes

    # weight = number of qubits with a nonidentity Pauli; minimize it.
    active = [pool.id() for _ in range(n)]
    for i in range(n):
        wcnf.append([-xs[i], active[i]])
        wcnf.append([-zs[i], active[i]])
        wcnf.append([xs[i], zs[i], -active[i]])
        wcnf.append([-active[i]], weight=1)

    with RC2(wcnf) as rc2:
        model = rc2.compute()
    positives = set(lit for lit in model if lit > 0)
    weight = sum(1 for i in range(n) if active[i] in positives)
    codes = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
    mask = [codes[(1 if xs[i] in positives else 0, 1 if zs[i] in positives else 0)]
            for i in range(n)]
    return weight, stim.PauliString(mask)
