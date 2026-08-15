import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
import random
import time
import itertools

import stim
from encoded.sat import enumerate_errors, discover_code_from_errors
from functools import lru_cache

@lru_cache(None)
def all_weight_w_errors(n, w):
    """
    Returns all n-qubit Pauli strings of weight exactly w.
    """
    if w < 0 or w > n:
        return ()

    if n == 0:
        return (stim.PauliString(''.join('')),) if w == 0 else ()

    errors = []
    # print(errors)
    # Last qubit is I
    #if n > 1:
    for e in all_weight_w_errors(n - 1, w):
        errors.append(e + stim.PauliString(''.join('I')))

    # Last qubit is X, Y, or Z
    for e in all_weight_w_errors(n - 1, w - 1):
        errors.append(e + stim.PauliString(''.join('X')))
        errors.append(e + stim.PauliString(''.join('Y')))
        errors.append(e + stim.PauliString(''.join('Z')))
        
    return tuple(errors)

@lru_cache(None)
def all_weight_up_to_w_errors_except_I(n, w):
    """
    Returns all n-qubit Pauli strings of weight up to w.
    """
    weight_errors = {
        d: all_weight_w_errors(n, d)
        for d in range(w+1)
    }
    # print(weight_errors)
    errors = []
    for d in range(w+1):
        errors.extend(weight_errors[d])
            
    #print(f"Number of errors: {len(errors)}")
    # removes identity, which is always the first generated Pauli
    errors.pop(0)
    return errors
    # return tuple(errors)

def run_code_detection_experiment(
        n_values,
        k_values,
        d_values,
        solver_name="glucose3",
        df=None,
        ):

    results = []

    # Cache previous results
    known_sat = {}      # (k,d) -> smallest n with SAT
    known_unsat = set() # (n,k,d) known impossible

    if df is not None:
        for _, row in df.iterrows():

            n0 = int(row["n"])
            k0 = int(row["k"])
            d0 = int(row["d"])

            if int(row["sat"]) == 1:
                if (k0,d0) not in known_sat:
                    known_sat[(k0,d0)] = n0
                else:
                    known_sat[(k0,d0)] = min(
                        known_sat[(k0,d0)],
                        n0
                    )

            else:
                known_unsat.add((n0,k0,d0))


    for n in sorted(n_values):

        print(f'running n={n}...', flush=True)

        for d in d_values:

            if d > n:
                continue

            print(f'running n={n}, d={d}...', flush=True)

            for k in sorted(k_values):

                if k >= n:
                    continue

                print(
                    f'running n={n}, d={d}, k={k}...',
                    flush=True
                )


                # -----------------------------
                # Already computed
                # -----------------------------
                if (n,k,d) in known_unsat:
                    print(
                        f"Skipping [[{n},{k},{d}]] "
                        "(already UNSAT)",
                        flush=True
                    )
                    continue


                if (k,d) in known_sat:
                    if n >= known_sat[(k,d)]:
                        print(
                            f"Skipping [[{n},{k},{d}]] "
                            f"(follows from [[{known_sat[(k,d)]},{k},{d}]])",
                            flush=True
                        )
                        results.append({
                            "n": n,
                            "k": k,
                            "d": d,
                            "sat": 1,
                            "skipped": True,
                        })
                        continue


                # -----------------------------
                # Singleton bound
                # -----------------------------
                if n-k < 2*(d-1):

                    print(
                        f"Skipping [[{n},{k},{d}]] "
                        "(violates Singleton bound)",
                        flush=True
                    )

                    results.append({
                        "n": n,
                        "k": k,
                        "d": d,
                        "sat": 0,
                        "skipped": True,
                    })

                    # store UNSAT propagation
                    known_unsat.add((n,k,d))

                    continue


                # -----------------------------
                # UNSAT propagation in k
                # If (n,k-r,d) UNSAT then (n,k,d) UNSAT
                # -----------------------------
                impossible = False

                for k_prev in range(1,k):

                    if (n,k_prev,d) in known_unsat:
                        print(
                            f"Skipping [[{n},{k},{d}]] "
                            f"(follows from UNSAT [[{n},{k_prev},{d}]])",
                            flush=True
                        )

                        results.append({
                            "n": n,
                            "k": k,
                            "d": d,
                            "sat": 0,
                            "skipped": True,
                        })

                        known_unsat.add((n,k,d))
                        impossible = True
                        break

                if impossible:
                    continue


                # -----------------------------
                # Solve
                # -----------------------------
                errors = all_weight_up_to_w_errors_except_I(n,d-1)

                print(
                    "number of errors = ",
                    len(errors),
                    flush=True
                )

                if len(errors) == 0:
                    continue


                start = time.perf_counter_ns()

                (
                    sat,
                    _,
                    nvars,
                    nclauses,
                    solve_runtime,
                    stats
                ) = discover_code_from_errors(
                    n,
                    k,
                    errors,
                    lazy=False,
                    solver_name=solver_name
                )

                stop = time.perf_counter_ns()

                sat = bool(sat)


                # -----------------------------
                # Update caches
                # -----------------------------
                if sat:

                    if (k,d) not in known_sat:
                        known_sat[(k,d)] = n
                    else:
                        known_sat[(k,d)] = min(
                            known_sat[(k,d)],
                            n
                        )

                    print(
                        f"Found [[{n},{k},{d}]]",
                        flush=True
                    )

                else:
                    known_unsat.add((n,k,d))


                results.append({
                    "n": n,
                    "k": k,
                    "d": d,
                    "sat": int(sat),

                    "n_errors": len(errors),

                    "nvars": nvars,
                    "nclauses": nclauses,

                    "runtime_ms": solve_runtime/1e6,
                    "walltime_ms": (stop-start)/1e6,

                    "conflicts": stats["conflicts"],
                    "decisions": stats["decisions"],
                    "propagations": stats["propagations"],
                    "restarts": stats["restarts"],
                })


                print(
                    f"[[{n},{k},{d}]] "
                    f"sat={sat}, "
                    f"T={solve_runtime/1e6:.3f} ms",
                    flush=True
                )


    new_rows = pd.DataFrame(results)

    if df is None:
        return new_rows

    return pd.concat(
        [df,new_rows],
        ignore_index=True
    )

if __name__ == "__main__":
    nmax = 10
    # nmax = 1
    # nmax = 7
    # n_list = np.arange(1,nmax+1)
    # n_list = np.arange(6,nmax+1)
    n_list = np.arange(8,nmax+1)
    k_list = np.arange(1,nmax+1)
    d_list = [3]
    try:
        df_old = pd.read_csv("data/finding_codes_d_3_n_1_5.csv")
    except:
        df_old=None
    df = run_code_detection_experiment(n_list,k_list,d_list,solver_name='maple',df=df_old)
    # df.to_csv("finding_codes_d_3_n_1_5.csv",index=False)
    # df.to_csv("finding_codes_d_3_n_6_7.csv",index=False)
    df.to_csv("data/finding_codes_d_3_n_8_10.csv",index=False)