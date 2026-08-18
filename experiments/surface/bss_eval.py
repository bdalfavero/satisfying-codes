import argparse
import pickle

import numpy as np
import pandas as pd

from satisfying.surface_sampling import exact_ler_xyz

P_YZ = 1e-2
NUM_SHOTS = 10_000
N = 9
K = 1
D = 3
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("codes_fname", type=str, help="Pickle file with codes.")
    parser.add_argument("output_fname", type=str, help="Output CSV filename.")
    parser.add_argument("--start", type=int, default=0, help="Starting index in the list of codes.")
    parser.add_argument(
        "--end",
        type=int,
        default=-1,
        help="Ending index in the list of codes. -1 or positive integer. Should suit python 0-based indexing.",
    )
    args = parser.parse_args()
    assert ".pkl" in args.codes_fname
    assert ".csv" in args.output_fname
    assert args.start >= 0

    with open(args.codes_fname, "rb") as f:
        codes = pickle.load(f)
    assert args.end == 0 or args.end < len(codes), (
        f"Passed invalid value {args.end} for code list of length {len(codes)}."
    )

    # Get the final index for the range.
    if args.end == -1:
        true_end = len(codes)
    else:
        true_end = args.end + 1

    # Get LER for all codes all codes (discovered, CSS, XZZX).
    records = []  # Dataframe with columns (code, eta, LER)
    for eta in np.linspace(1.0, 10.0, num=10):
        print(f"eta = {eta:4.5e}")
        p_x = eta * P_YZ
        p_yz = P_YZ
        for i in range(args.start, true_end):
            print(f"On code i={i}")
            code = codes[i]
            discovered_mld = exact_ler_xyz(code, p_x, p_yz, p_yz, "Z")
            records.append((f"D{i}", eta, discovered_mld))

    df = pd.DataFrame.from_records(records, columns=["code", "eta", "ler"])
    df.set_index(["code", "eta"], inplace=True)
    df.to_csv(args.output_fname)
