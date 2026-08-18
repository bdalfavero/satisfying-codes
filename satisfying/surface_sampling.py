from itertools import product

import stim

from satisfying.sat import _CnfBuilder, _CnfVarString, _detect_or_trivial_clause, _symplectic_terms
from satisfying.utils import get_observables

N = 9
FOOTPRINTS = [
    {0, 1, 3, 4},
    {4, 5, 7, 8},
    {2, 5},
    {3, 6},
    {1, 2, 4, 5},
    {3, 4, 6, 7},
    {0, 1},
    {7, 8},
]


def grid(q: int) -> tuple[int, int]:
    return divmod(q, 3)


def far(i: int, j: int) -> bool:
    (ri, ci), (rj, cj) = grid(i), grid(j)
    return abs(ri - rj) > 1 or abs(ci - cj) > 1


def build(mode: str, builder: _CnfBuilder) -> list[_CnfVarString]:
    strings = [_CnfVarString.fresh(N, builder) for _ in range(len(FOOTPRINTS))]
    if mode == "surface":
        for cvs, fp in zip(strings, FOOTPRINTS):
            for q in range(N):
                if q not in fp:
                    for lit in (cvs.xs[q], cvs.zs[q]):
                        if not isinstance(lit, bool):
                            builder.add([-lit])
    elif mode == "window":
        # each check's support must fit in a 2x2 grid box: no two active qubits
        # more than one row/col apart.
        for cvs in strings:
            act = {}
            for q in range(N):
                comps = [c for c in (cvs.xs[q], cvs.zs[q]) if isinstance(c, int) and not isinstance(c, bool)]
                a = builder.new_var()
                builder.add([-a, *comps])
                for c in comps:
                    builder.add([a, -c])
                act[q] = a
            for i in range(N):
                for j in range(i):
                    if far(i, j):
                        builder.add([-act[i], -act[j]])
    return strings


def get_surface_clauses(errors: list[stim.PauliString]) -> tuple[list[list[int]], list[_CnfVarString]]:
    """Get clauses for discovering a surface-like code that detects the chosen errors."""
    builder = _CnfBuilder()
    strings = build("surface", builder)
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for err in errors:
        # _add_anticommute_clause(builder, strings, err)
        oc = _detect_or_trivial_clause(builder, strings, [], err, N)
        builder.add(oc)
    return builder.clauses, strings


def sol_to_model(sol: list[None | bool]) -> list[int]:
    """Convert a list of booleans into a list of integers."""
    sol_ints = []
    for i, solution_bit in enumerate(sol):
        if solution_bit is not None:
            if solution_bit:
                sol_ints.append(i)
            else:
                sol_ints.append(-i)
    return sol_ints


def exact_ler_xyz(stabs: list[stim.PauliString], p_x: float, p_y: float, p_z: float, basis: str) -> float:
    """Compute the exact MLD logical error rate for the [[9,1]] code.

    Protects the basis logical (Z_L for Z-basis memory, X_L for X-basis).
    """
    logicals = get_observables(stabs)
    xL, zL = logicals[0]
    obs = zL if basis == "Z" else xL  # the measured logical
    # syndrome of a Pauli = anticommutation pattern with the 8 stabilizers;
    # logical flip iff it anticommutes with... the OBSERVED logical flips when
    # the error anticommutes with obs.
    # Enumerate ALL 4^9 Paulis? 262144 = 4^9 = 262k, fine. Bucket by
    # (syndrome, flips_obs) and accumulate probability. MLD per syndrome picks
    # flip=0/1 with larger mass; LER = total mass of the losing halves.
    n = N

    # Represent each Pauli by (x_int, z_int) for fast symplectic products.
    def to_int(a: tuple) -> tuple[int, int]:
        xs, zs = a
        return (int(sum(1 << i for i in range(n) if xs[i])), int(sum(1 << i for i in range(n) if zs[i])))

    stab_i = [to_int(s.to_numpy()) for s in stabs]
    obs_i = to_int(obs.to_numpy())

    def popcount(v: int) -> int:
        return bin(v).count("1")

    def anti(p: tuple[int, int], q: tuple[int, int]) -> int:
        return (popcount(p[0] & q[1]) ^ popcount(p[1] & q[0])) & 1

    masses = {}
    p_id = 1.0 - (p_x + p_y + p_z)
    probs = (p_id, p_x, p_y, p_z)  # I, X, Y, Z per qubit
    # iterate over all 4^9 paulis via digits
    for digits in product(range(4), repeat=n):
        x = z = 0
        pr = 1.0
        for i, dg in enumerate(digits):
            pr *= probs[dg]
            if dg == 1:
                x |= 1 << i
            elif dg == 2:
                x |= 1 << i
                z |= 1 << i
            elif dg == 3:
                z |= 1 << i
        p = (x, z)
        syn = 0
        for b, s in enumerate(stab_i):
            syn |= anti(p, s) << b
        flip = anti(p, obs_i)
        key = (syn, flip)
        masses[key] = masses.get(key, 0.0) + pr
    ler = 0.0
    for syn in {k[0] for k in masses}:
        m0 = masses.get((syn, 0), 0.0)
        m1 = masses.get((syn, 1), 0.0)
        ler += min(m0, m1)
    return ler


def rotated_surface(d: int) -> list[stim.PauliString]:
    """Rotated distance-d surface code stabilizers on a d x d data grid.

    Bulk face (i,j) covers (i,j),(i,j+1),(i+1,j),(i+1,j+1); Z if (i+j) even else
    X. Weight-2 boundary: Z on right/left edges, X on top/bottom edges.
    """

    def idx(r: int, c: int) -> int:
        return r * d + c

    def z(qs: list[int]) -> stim.PauliString:
        m = [0] * (d * d)
        for q in qs:
            m[q] = 3
        return stim.PauliString(m)

    def x(qs: list[int]) -> stim.PauliString:
        m = [0] * (d * d)
        for q in qs:
            m[q] = 1
        return stim.PauliString(m)

    stabs = []
    for i in range(d - 1):
        for j in range(d - 1):
            qs = [idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)]
            stabs.append(z(qs) if (i + j) % 2 == 0 else x(qs))
    for i in range(d - 1):
        if i % 2 == 0:  # right edge, Z
            stabs.append(z([idx(i, d - 1), idx(i + 1, d - 1)]))
        else:  # left edge, Z
            stabs.append(z([idx(i, 0), idx(i + 1, 0)]))
    for j in range(d - 1):
        if j % 2 == 0:  # top edge, X
            stabs.append(x([idx(0, j), idx(0, j + 1)]))
        else:  # bottom edge, X
            stabs.append(x([idx(d - 1, j), idx(d - 1, j + 1)]))
    return stabs


def checkerboard(d: int) -> list[bool]:
    mask = []
    for i in range(d * d):
        r, c = divmod(i, d)
        mask.append((r + c) % 2 == 1)
    return mask


def hadamard(pauli: stim.PauliString, mask: list[bool]) -> stim.PauliString:
    m = []
    for i in range(len(pauli)):
        p = pauli[i]
        if mask[i] and p == 1:
            m.append(3)
        elif mask[i] and p == 3:
            m.append(1)
        else:
            m.append(p)
    return stim.PauliString(m)
