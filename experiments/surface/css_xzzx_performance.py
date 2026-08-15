import sys
import pickle
import numpy as np
import pandas as pd
import stim
# from pycmsgen import Solver
from encoded.sat import (
    enumerate_errors, assign_strings_from_model,
    _CnfBuilder, _CnfVarString, _symplectic_terms,
    _detect_or_trivial_clause
)

# sys.path.insert(0, "experiments/sat")
# from bias_surface_ler import exact_ler_xyz
# from surface_scaling import checkerboard, hadamard, rotated_surface

from encoded.surface_sampling import (
    checkerboard, hadamard, rotated_surface,
    exact_ler_xyz
)

P_YZ = 1e-2
NUM_SHOTS = 10_000
N = 9
K = 1
D = 3
NUM_SAMPLES = 10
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


if __name__ == "__main__":
    stabs = rotated_surface(D)
    mask = checkerboard(D)
    xzzx = [hadamard(s, mask) for s in stabs]

    # # Discover some number of codes.
    # errors = sum([enumerate_errors(N, w) for w in range(1, D)], start=[])
    # clauses, strings = get_surface_clauses(errors)
    # solver = Solver(seed=15)
    # for clause in clauses:
    #     solver.add_clause(clause)

    # codes = []
    # for i in range(NUM_SAMPLES):
    #     print(f"On sample {i}")
    #     sat, sol = solver.solve()
    #     assert sat
    #     model = sol_to_model(sol)
    #     code = assign_strings_from_model(model, strings)
    #     codes.append(code)

    # with open("surface_codes.pkl", "wb") as f:
    #     pickle.dump(codes, f)

    # Get LER for all codes all codes (discovered, CSS, XZZX).
    records = [] # Dataframe with columns (code, eta, LER)
    for eta in np.linspace(1., 10., num=10):
        print(f"eta = {eta:4.5e}")
        p_x = eta * P_YZ
        p_yz = P_YZ
        css_mld = exact_ler_xyz(stabs, p_x, p_yz, p_yz, "Z")
        xzzx_mld = exact_ler_xyz(xzzx, p_x, p_yz, p_yz, "Z")
        records.append(("CSS", eta, css_mld))
        records.append(("XZZX", eta, xzzx_mld))

    df = pd.DataFrame.from_records(records, columns=["code", "eta", "ler"])
    df.set_index(["code", "eta"], inplace=True)
    df.to_csv("bias_sampled_lers.csv")
