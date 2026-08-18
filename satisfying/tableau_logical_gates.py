"""Logical-gate synthesis by tableau algebra, the optimization-free alternative.

To compile a logical Clifford for a stabilizer code you do not need an optimizer
unless you want a minimal or hardware-local circuit. Finding any working circuit
is pure Clifford synthesis: you know how the gate must conjugate the logical
operators (and that it must fix the stabilizers), which pins a symplectic map on
the normalizer; the leftover destabilizer directions are free, and any valid
completion gives a Clifford. Build the tableau that does this and read off a
circuit by Gaussian elimination.

Concretely, build a tableau B sending the standard frame to the code frame
(stabilizers, destabilizers, logicals), then U = B . L . B^dagger where L is the
target acting on the logical-qubit block. U conjugates the logicals correctly and
fixes the stabilizers by construction. This is polynomial, license-free, and has
no exponential blowup, unlike the ILP/MaxSAT path, which is only needed for
optimized or connectivity-constrained gates.
"""

import numpy as np
import stim


def _symvec(p: stim.PauliString) -> np.ndarray:
    x, z = p.to_numpy()
    return np.concatenate([x.astype(np.uint8), z.astype(np.uint8)])


def _swap(v: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([v[n:], v[:n]])


def _sp(a: np.ndarray, b: np.ndarray, n: int) -> int:
    return int(_swap(a, n) @ b % 2)


def _to_ps(v: np.ndarray, n: int) -> stim.PauliString:
    return stim.PauliString.from_numpy(xs=v[:n].astype(bool), zs=v[n:].astype(bool))


def _solve_gf2(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows, cols = M.shape
    A = np.concatenate([M % 2, (b % 2).reshape(-1, 1)], axis=1).astype(np.uint8)
    piv = {}
    r = 0
    for c in range(cols):
        p = [i for i in range(r, rows) if A[i, c]]
        if not p:
            continue
        A[[r, p[0]]] = A[[p[0], r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        piv[c] = r
        r += 1
    x = np.zeros(cols, dtype=np.uint8)
    for c, row in piv.items():
        x[c] = A[row, cols]
    return x


def _destabilizers(stabsym: list[np.ndarray], normalizer: list[np.ndarray], n: int, r: int) -> list[np.ndarray]:
    """Destabilizers D_i: D_i anticommutes S_i, commutes the rest, mutually commute."""
    M = np.array([_swap(g, n) for g in normalizer], dtype=np.uint8)
    dests = []
    for i in range(r):
        b = np.zeros(len(normalizer), dtype=np.uint8)
        b[i] = 1
        d = _solve_gf2(M, b)
        for j in range(i):  # make it commute with earlier destabilizers
            if _sp(d, dests[j], n):
                d = (d + stabsym[j]) % 2
        dests.append(d)
    return dests


def synthesize_logical_gate(
    stabilizers: list[stim.PauliString],
    logical_xs: list[stim.PauliString],
    logical_zs: list[stim.PauliString],
    target: stim.Tableau,
) -> stim.Circuit:
    """Circuit implementing `target` (a k-qubit Clifford on the logical qubits) for the code, by tableau algebra.

    stabilizers must be independent.
    """
    max_n = max([len(s) for s in stabilizers])
    for stabilizer in stabilizers:
        assert len(stabilizer) == max_n, f"Stabilizer {stabilizer} has length {len(stabilizer)} < maximum {max_n}."

    n = len(stabilizers[0])
    r = len(stabilizers)
    stabsym = [_symvec(s) for s in stabilizers]
    normalizer = stabsym + [_symvec(p) for p in logical_xs] + [_symvec(p) for p in logical_zs]
    dests = _destabilizers(stabsym, normalizer, n, r)

    xs_out = [_to_ps(dests[i], n) for i in range(r)] + list(logical_xs)
    zs_out = list(stabilizers) + list(logical_zs)
    frame = stim.Tableau.from_conjugated_generators(xs=xs_out, zs=zs_out)

    embedded = stim.Tableau(n)  # target on the logical-qubit block r..n-1
    embedded.append(target, list(range(r, n)))
    u = frame * embedded * frame.inverse()
    return u.to_circuit("elimination")


def logical_h(k: int, qubit: int) -> stim.Tableau:
    t = stim.Tableau(k)
    t.append(stim.Tableau.from_named_gate("H"), [qubit])
    return t


def logical_cx(k: int, control: int, target: int) -> stim.Tableau:
    t = stim.Tableau(k)
    t.append(stim.Tableau.from_named_gate("CX"), [control, target])
    return t
