"""Generate the Fermi-Hubbard code for various n, and time how long it takes the SAT
solver to increase the distance."""

import os
import argparse
import json
import time
from pathos.pools import ProcessPool as Pool
import pandas as pd
import stim
from encoded.sat import increase_code_distance

MAX_N = 100
MAX_M = 20
M_HIGH = 20


def proc_callback(n: int, m_high=M_HIGH):
    stabs = [stim.PauliString("IZ" * (n // 2)), stim.PauliString("ZI" * (n // 2))]
    sat, s2, _, _ = increase_code_distance(stabs, 1, 2)
    assert sat
    m_min = None
    for m in range(m_high, 0, -1):
        t0 = time.time()
        sat, _, num_vars, num_clauses = increase_code_distance(s2, 2, m)
        if not sat:                            # first UNSAT going down -> m_min = m+1
            m_min = m + 1
            break
        m_min = m                              # still SAT, keep decreasing
        dt = time.time() - t0
        print(f"m={m} dt={dt}")
    result = (n, sat, dt, m_min, num_vars, num_clauses)
    with open(f"fh_extension_n{n}.json", "w") as f:
        json.dump(result, f)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, help="Value of n to solve for.")
    parser.add_argument("m", type=int, help="Value of M.")
    parser.add_argument("--output-dir", type=str, default=".", help="Output directory.")
    args = parser.parse_args()
    n = args.n
    m = args.m

    stabs = [stim.PauliString("IZ" * (n // 2)), stim.PauliString("ZI" * (n // 2))]
    start_time = time.perf_counter_ns()
    sat, s2, num_vars, num_clauses = increase_code_distance(stabs, 1, 2)
    assert sat
    t0 = time.time()
    sat, _, num_vars, num_clauses = increase_code_distance(s2, 2, m)
    dt = time.time() - t0
    result = {
        "n": n, "m": m, "sat": sat, 
        "dt": dt, "num_vars": num_vars, "num_clauses": num_clauses
    }
    outname = f"fh_extension_n{n}_m{m}.json"
    with open(os.path.join(args.output_dir, outname), "w") as f:
        json.dump(result, f)
