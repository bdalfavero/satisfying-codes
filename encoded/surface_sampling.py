from itertools import product
import stim
from encoded.utils import get_observables
from encoded.sat import (
    _CnfVarString, _CnfBuilder, _symplectic_terms,
    _detect_or_trivial_clause
)

N = 9
FOOTPRINTS = [
    {0, 1, 3, 4}, {4, 5, 7, 8}, {2, 5}, {3, 6},
    {1, 2, 4, 5}, {3, 4, 6, 7}, {0, 1}, {7, 8},
]


def grid(q):
    return divmod(q, 3)


def far(i, j):
    (ri, ci), (rj, cj) = grid(i), grid(j)
    return abs(ri - rj) > 1 or abs(ci - cj) > 1


def build(mode, builder):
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
                comps = [c for c in (cvs.xs[q], cvs.zs[q])
                         if isinstance(c, int) and not isinstance(c, bool)]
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


def exact_ler_xyz(stabs, p_x, p_y, p_z, basis):
    """Exact MLD logical error rate for the [[9,1]] code, protecting the
    basis logical (Z_L for Z-basis memory, X_L for X-basis)."""
    logicals = get_observables(stabs)
    xL, zL = logicals[0]
    obs = zL if basis == "Z" else xL           # the measured logical
    # syndrome of a Pauli = anticommutation pattern with the 8 stabilizers;
    # logical flip iff it anticommutes with... the OBSERVED logical flips when
    # the error anticommutes with obs.
    # Enumerate ALL 4^9 Paulis? 262144 = 4^9 = 262k, fine. Bucket by
    # (syndrome, flips_obs) and accumulate probability. MLD per syndrome picks
    # flip=0/1 with larger mass; LER = total mass of the losing halves.
    n = N
    # Represent each Pauli by (x_int, z_int) for fast symplectic products.
    def to_int(a):
        xs, zs = a
        return (int(sum(1 << i for i in range(n) if xs[i])),
                int(sum(1 << i for i in range(n) if zs[i])))
    stab_i = [to_int(s.to_numpy()) for s in stabs]
    obs_i = to_int(obs.to_numpy())

    def popcount(v):
        return bin(v).count("1")

    def anti(p, q):
        return (popcount(p[0] & q[1]) ^ popcount(p[1] & q[0])) & 1

    masses = {}
    p_id = 1.0 - (p_x + p_y + p_z)
    probs = (p_id, p_x, p_y, p_z)            # I, X, Y, Z per qubit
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
