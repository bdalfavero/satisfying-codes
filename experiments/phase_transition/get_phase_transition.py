import numpy as np
import pandas as pd
import random
import time
import itertools
import multiprocessing as mp

import stim
from qodesign.sat import discover_code_from_errors

# ---------------------------------------------------------
# Generate all Pauli errors of exactly weight w
# ---------------------------------------------------------

def all_weight_w_errors(n, w):
    errors = []

    for support in itertools.combinations(range(n), w):
        for paulis in itertools.product(["X", "Y", "Z"], repeat=w):

            error = ["I"] * n

            for i, p in zip(support, paulis):
                error[i] = p

            errors.append(
                stim.PauliString("".join(error))
            )

    return errors


# ---------------------------------------------------------
# Worker: solves one (n,d) block
# ---------------------------------------------------------

def solve_nd_block(args):

    (
        n,
        d,
        k_values,
        samples_per_point,
        m_points,
        solver_name,
        MAX,
    ) = args


    print(
        f"Worker generating errors: n={n}, d={d}"
    )


    # Construct errors locally
    weight_errors = {
        w: all_weight_w_errors(n, w)
        for w in range(1, d+1)
    }


    all_errors = []

    for w in range(1, d+1):
        all_errors.extend(weight_errors[w])


    print(
        f"n={n}, d={d}: {len(all_errors)} errors generated"
    )


    if len(all_errors) == 0:
        return []


    if MAX == -1:
        endpoint = len(all_errors)
    else:
        endpoint = min(len(all_errors), MAX)


    m_values = np.unique(
        np.linspace(
            1,
            endpoint,
            m_points
        ).astype(int)
    )


    results = []


    # Random generator local to worker
    rng = random.Random()


    for m in m_values:

        for trial in range(samples_per_point):


            errors = rng.sample(
                all_errors,
                m
            )


            max_weight = d
            avg_weight = np.mean(
                [e.weight for e in errors]
            )


            for k in k_values:


                if k >= n:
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


                result = {

                    "n": n,
                    "k": k,
                    "k/n": k/n,
                    "d": d,

                    "m_errors": m,

                    "m/(n-k)": m/(n-k),

                    "max_weight": max_weight,
                    "avg_weight": avg_weight,

                    "nvars": nvars,
                    "nclauses": nclauses,

                    "alpha": nclauses/nvars,

                    "sat": int(sat),

                    "runtime_ms": solve_runtime/1e6,

                    "walltime_ms": (stop-start)/1e6,


                    "conflicts":
                        stats["conflicts"],

                    "decisions":
                        stats["decisions"],

                    "propagations":
                        stats["propagations"],

                    "restarts":
                        stats["restarts"],
                }


                results.append(result)


                print(
                    f"[worker n={n},d={d}] "
                    f"k={k}, m={m}, "
                    f"alpha={result['alpha']:.2f}, "
                    f"sat={sat}, "
                    f"T={result['runtime_ms']:.3f} ms"
                )


    return results



# ---------------------------------------------------------
# Main parallel driver
# ---------------------------------------------------------

def run_code_design_experiment(
        n_values,
        k_values,
        d_values,
        samples_per_point=20,
        m_points=15,
        solver_name="glucose3",
        MAX=100,
        df=None,
        processes=None,
):


    jobs = []


    for n in n_values:
        for d in d_values:
            jobs.append(
                (
                    n,
                    d,
                    list(k_values),
                    samples_per_point,
                    m_points,
                    solver_name,
                    MAX,
                )
            )

    print(
        f"Launching {len(jobs)} workers "
        f"with {processes or mp.cpu_count()} processes"
    )

    results = []

    with mp.Pool(
        processes=processes
    ) as pool:

        for block_results in pool.imap_unordered(
            solve_nd_block,
            jobs
        ):

            results.extend(block_results)


    new_rows = pd.DataFrame(results)


    if df is None:
        return new_rows

    return pd.concat(
        [
            df,
            new_rows
        ],
        ignore_index=True
    )

# ---------------------------------------------------------
# Run experiment
# ---------------------------------------------------------

if __name__ == "__main__":

    # number of qubits in code
    n = 4
    # read dataframe if csv already exists
    file = "data/random_code_design.csv"
    try:
        df = pd.read_csv(file)
    except (FileNotFoundError, OSError):
        df = None
    # run random code design experiments with given parameters
    df = run_code_design_experiment(
        n_values=[4],
        k_values = np.arange(1,n),
        d_values=np.arange(1,n+1),
        samples_per_point=100,
        m_points=100,
        solver_name="glucose3",
        MAX=-1,
        processes=mp.cpu_count(),
        df=df,
    )
    # save dataframe to csv
    df.to_csv(file,index=False)
    print(f"Saved dataframe as CSV at {file}")
    print(df)