"""Structural characterization of discovered stabilizer codes.

Given a list of stabilizer generators (stim.PauliString, all of length n),
compute verifiable properties of the code they define: whether the code is
CSS, the weight distribution of the full stabilizer group, and a compact
fingerprint bundling these together.

Everything works on the symplectic check matrix [X | Z] over GF(2). The
generators are not assumed to be independent or in any canonical form; the
group is whatever the generators span.
"""

import numpy as np
import stim


def _check_matrix(stabilizers: list[stim.PauliString]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, Z), the X and Z halves of the symplectic check matrix as
    GF(2) (0/1) integer arrays of shape (len(stabilizers), n)."""

    if len(stabilizers) == 0:
        raise ValueError("Need at least one stabilizer generator.")
    n = len(stabilizers[0])
    xs_rows = []
    zs_rows = []
    for p in stabilizers:
        if len(p) != n:
            raise ValueError("All stabilizers must have the same length.")
        xs, zs = p.to_numpy()
        xs_rows.append(xs.astype(np.uint8))
        zs_rows.append(zs.astype(np.uint8))
    return np.array(xs_rows, dtype=np.uint8), np.array(zs_rows, dtype=np.uint8)


def _rref(matrix: np.ndarray) -> np.ndarray:
    """Reduced row echelon form of a GF(2) matrix. Returns a copy whose
    nonzero rows are the reduced basis of the row space (zero rows dropped)."""

    a = (matrix.copy() % 2).astype(np.uint8)
    rows, cols = a.shape
    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break
        # Find a row at or below pivot_row with a 1 in this column.
        sel = None
        for r in range(pivot_row, rows):
            if a[r, col]:
                sel = r
                break
        if sel is None:
            continue
        a[[pivot_row, sel]] = a[[sel, pivot_row]]
        # Eliminate this column from every other row.
        for r in range(rows):
            if r != pivot_row and a[r, col]:
                a[r, :] ^= a[pivot_row, :]
        pivot_row += 1
    # Drop all-zero rows.
    nonzero = a[np.any(a, axis=1)]
    return nonzero


def _gf2_rank(matrix: np.ndarray) -> int:
    """GF(2) rank of a matrix."""

    if matrix.size == 0:
        return 0
    return _rref(matrix).shape[0]


def _eliminate(matrix: np.ndarray) -> np.ndarray:
    """Forward+full GF(2) elimination keeping all rows (including the rows that
    become zero in the leading block), so the recorded combinations in a
    trailing identity block are preserved. Unlike _rref, zero-in-block rows are
    not dropped."""

    a = (matrix.copy() % 2).astype(np.uint8)
    rows, cols = a.shape
    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break
        sel = None
        for r in range(pivot_row, rows):
            if a[r, col]:
                sel = r
                break
        if sel is None:
            continue
        a[[pivot_row, sel]] = a[[sel, pivot_row]]
        for r in range(rows):
            if r != pivot_row and a[r, col]:
                a[r, :] ^= a[pivot_row, :]
        pivot_row += 1
    return a


def _left_null_space(matrix: np.ndarray) -> np.ndarray:
    """Basis (as rows) of the left null space over GF(2): all vectors a with
    a @ matrix == 0. Computed by row-reducing [matrix | I] and reading off the
    combinations a recorded in the I block whose matrix part became zero."""

    m, n = matrix.shape
    aug = np.hstack([(matrix % 2).astype(np.uint8), np.eye(m, dtype=np.uint8)])
    reduced = _eliminate(aug)
    null_rows = []
    for row in reduced:
        if not np.any(row[:n]):  # matrix part is zero -> this combination kills it
            combo = row[n:]
            if np.any(combo):
                null_rows.append(combo)
    if not null_rows:
        return np.zeros((0, m), dtype=np.uint8)
    return np.array(null_rows, dtype=np.uint8)


def _null_combination_support(kill_mat: np.ndarray, keep_mat: np.ndarray) -> np.ndarray:
    """For row-combinations a of the generators with a @ kill_mat == 0 over
    GF(2), return the matrix of corresponding a @ keep_mat rows.

    Used by is_css: kill_mat = Z gives the combinations whose Z part vanishes
    (pure-X group elements), and keep_mat = X gives their X-supports."""

    null_basis = _left_null_space(kill_mat)  # rows a with a @ kill_mat == 0
    if null_basis.shape[0] == 0:
        return np.zeros((0, keep_mat.shape[1]), dtype=np.uint8)
    support = (null_basis @ keep_mat) % 2
    return support.astype(np.uint8)


def is_css(stabilizers: list[stim.PauliString]) -> bool:
    """Whether the stabilizer group admits a generating set of purely X-type
    (zs all zero) or purely Z-type (xs all zero) generators.

    This is a property of the group, not of the supplied generators (which may
    be mixed even for a CSS code). The group with symplectic check matrix
    [X | Z] is CSS iff it has a basis that splits into pure-X rows [Xp | 0] and
    pure-Z rows [0 | Zp].

    Test: the pure-X group elements are the generator combinations whose Z part
    vanishes, and the pure-Z elements are those whose X part vanishes. Let r_x
    and r_z be the GF(2) ranks of their X- and Z-supports. The code is CSS iff
    r_x + r_z equals the rank of the whole group, i.e. the pure-X and pure-Z
    elements already generate everything.

    The pure-X subgroup is computed directly rather than by enumerating the
    group: a combination sum_i a_i g_i is pure-X iff its Z part sum_i a_i Z_i is
    zero, i.e. a is in the left null space of Z. The X-supports of a basis of
    that null space span the X part of the pure-X subgroup (symmetrically for
    pure-Z via the null space of X)."""

    x_mat, z_mat = _check_matrix(stabilizers)
    total_rank = _gf2_rank(np.hstack([x_mat, z_mat]))

    pure_x_support = _null_combination_support(z_mat, x_mat)
    pure_z_support = _null_combination_support(x_mat, z_mat)

    r_x = _gf2_rank(pure_x_support) if pure_x_support.size else 0
    r_z = _gf2_rank(pure_z_support) if pure_z_support.size else 0
    return r_x + r_z == total_rank


def weight_enumerator(stabilizers: list[stim.PauliString]) -> dict[int, int]:
    """Weight distribution {weight: count} over all 2^(n-k) elements of the
    stabilizer group, where the group is the GF(2) span of the generators.

    Only feasible for small n - k since the group is enumerated explicitly.
    The Pauli weight of an element is the number of qubits on which it acts
    nontrivially, i.e. positions where its X or Z part is set."""

    x_mat, z_mat = _check_matrix(stabilizers)
    # Reduce to an independent basis so the span is enumerated without
    # duplicate elements.
    sym = np.hstack([x_mat, z_mat])
    basis = _rref(sym)
    rank = basis.shape[0]
    n = x_mat.shape[1]

    dist: dict[int, int] = {}
    # Enumerate the 2^rank GF(2) combinations of the basis rows.
    for bits in range(1 << rank):
        acc = np.zeros(2 * n, dtype=np.uint8)
        b = bits
        idx = 0
        while b:
            if b & 1:
                acc ^= basis[idx]
            b >>= 1
            idx += 1
        xs = acc[:n]
        zs = acc[n:]
        weight = int(np.count_nonzero(xs | zs))
        dist[weight] = dist.get(weight, 0) + 1
    return dist


def fingerprint(stabilizers: list[stim.PauliString]) -> dict:
    """Compact structural fingerprint of the code defined by the generators:
    n, k (= n - GF(2) rank of the generators), whether it is CSS, and the
    weight enumerator of the stabilizer group."""

    x_mat, z_mat = _check_matrix(stabilizers)
    n = x_mat.shape[1]
    rank = _gf2_rank(np.hstack([x_mat, z_mat]))
    k = n - rank
    return {
        "n": n,
        "k": k,
        "is_css": is_css(stabilizers),
        "weight_enumerator": weight_enumerator(stabilizers),
    }
