"""Figure for the biased-noise MAX-SAT demo (maxsat_tailoring_demo.py).

Sweeps the noise bias eta = P_Z / P_XY and, at each value, solves for the
bias-tailored FH extension (errors weighted by their rate under that model) and
compares its undetected error rate to an untailored code that maximizes the raw
number of detected errors (uniform weights, bias-independent). The tailored code
sits below at every bias and falls off faster, it gives up only the quadratically
rare weight-2 phase flips, so its undetected rate scales like p^2 where the
untailored code's scales like p^1.

    python maxsat_tailoring_plot.py
"""

import os
import pickle
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import stim

from satisfying.sat import enumerate_errors, register_tensor_product, solve_max_detection
from satisfying.stabilizer_code import StabilizerCode

N = 8
M = 2
P_XY = 1e-3
ETAS = [1, 2, 3, 5, 10, 20, 50, 100]
HERE = os.path.dirname(os.path.abspath(__file__))
PNG_PATH = os.path.join(HERE, "bias_tailoring.png")
PNG_PATH_NUM = os.path.join(HERE, "bias_tailoring_number.png")


def z_errors(n, w):
    errs = []
    for support in combinations(range(n), w):
        mask = [0] * n
        for index in support:
            mask[index] = 3
        errs.append(stim.PauliString(mask))
    return errs


def rates(errors, p_z, p_xy):
    out = []
    for err in errors:
        r = 1.0
        for pauli in err:
            if pauli == 3:
                r *= p_z
            elif pauli in (1, 2):
                r *= p_xy
        out.append(r)
    return out


def main():
    stabilizers = [stim.PauliString("ZI" * (N // 2)), stim.PauliString("IZ" * (N // 2))]
    code = StabilizerCode.from_stim(stabilizers)
    errors = register_tensor_product(z_errors(N, 2), enumerate_errors(M, 1))
    errors += enumerate_errors(N + M, 1)

    # The untailored code maximizes detected count and does not depend on the bias.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, detected_uniform = solve_max_detection(code, errors, M, weights=[1.0] * len(errors))

    undetected_tailored, undetected_uniform = [], []
    num_undetected_tailored, num_undetected_uniform = [], []
    for eta in ETAS:
        rate = rates(errors, eta * P_XY, P_XY)
        rmin = min(r for r in rate if r > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, detected = solve_max_detection(code, errors, M, weights=[r / rmin for r in rate])
        undetected_tailored.append(sum(r for r, d in zip(rate, detected) if not d))
        undetected_uniform.append(sum(r for r, d in zip(rate, detected_uniform) if not d))
        num_undetected_tailored.append(len([d for r, d in zip(rate, detected) if not d]) / len(errors))
        num_undetected_uniform.append(len([d for r, d in zip(rate, detected_uniform) if not d]) / len(errors))
        print(
            f"eta={eta}: tailored {undetected_tailored[-1]:.2e} / "
            f"untailored {undetected_uniform[-1]:.2e} "
            f"({undetected_uniform[-1] / undetected_tailored[-1]:.1f}x)",
            flush=True,
        )

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(ETAS, undetected_uniform, "s--", color="0.5", label="untailored (max detected count)")
    ax.plot(ETAS, undetected_tailored, "o-", color="C0", label="tailored to the bias")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"noise bias $\eta = P_Z / P_{XY}$")
    ax.set_ylabel("undetected error rate")
    ax.set_title("Tailoring the FH extension to biased noise (n=8, m=2 budget)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    # fig.savefig(PNG_PATH, dpi=130)
    # print(f"wrote {PNG_PATH}")

    fig2, ax2 = plt.subplots(figsize=(7, 4.6))
    ax2.plot(ETAS, num_undetected_uniform, "s--", color="0.5", label="untailored (max detected count)")
    ax2.plot(ETAS, num_undetected_tailored, "o-", color="C0", label="tailored to the bias")
    ax2.set_xscale("log")
    # ax2.set_yscale("log")
    ax2.set_xlabel(r"noise bias $\eta = P_Z / P_{XY}$")
    ax2.set_ylabel("Fraction of errors that are undetectable")
    ax2.set_title("Tailoring the FH extension to biased noise (n=8, m=2 budget)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    # fig2.savefig(PNG_PATH_NUM, dpi=130)
    # print(f"wrote {PNG_PATH_NUM}")

    output_dict = {
        "etas": ETAS,
        "undetected_uniform": undetected_uniform,
        "undetected_tailored": undetected_tailored,
        "num_undetected_uniform": num_undetected_uniform,
        "num_undetected_tailored": num_undetected_tailored,
    }
    with open("maxsat_tailoring_output.pkl", "wb") as f:
        pickle.dump(output_dict, f)


if __name__ == "__main__":
    main()
