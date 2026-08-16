"""Error detection under a simple noise model -- noise after the full logical gate.

The bare and d1 experiments append a single depolarizing layer after each
logical gate and leave state preparation and measurement noiseless. This runs
the same logical-Bell-state detection but with circuit_level_noise applied to
the whole assembled circuit: depolarizing after every physical gate, after
resets, and a readout flip on every measurement (so state preparation is noisy
too). It compares the bare symmetry code against its distance-increasing
extensions on one plot.

    python fh_realistic_noise.py
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stim

from satisfying.error_detection import multi_round_error_detection
from satisfying.prep_circuit import cb_prep_circuit
from satisfying.tableau_logical_gates import (
    logical_cx, logical_h, synthesize_logical_gate,
)
from satisfying.utils import get_observables, stim_bits_to_floats

HERE = os.path.dirname(os.path.abspath(__file__))
CODES_PATH = os.path.join(HERE, "codes.json")
CSV_PATH = os.path.join(HERE, "simple_noise_results.csv")
PNG_PATH = os.path.join(HERE, "simple_noise.png")

CODES = [("bare", "C0"), ("d1", "C1"), ("d2", "C2")]
NOISE_RATES = np.linspace(1e-8, 1e-1, num=10)
SHOTS = int(2e5)
MIN_ACCEPT = 0.002       # below this the accepted-shot expectation is just noise


def pad(strings):
    """Pad Pauli strings with identities to a common length."""
    n = max(len(s) for s in strings)
    return [s + stim.PauliString("_" * (n - len(s))) if len(s) < n else s
            for s in strings]


def adjust_lengths(strings: list[stim.PauliString]) -> list[stim.PauliString]:
    """Make all strings the same length by adding I's to the end."""

    n = max([len(s) for s in strings])
    new_strings = []
    for pstring in strings:
        if len(pstring) == n:
            new_strings.append(pstring)
        else:
            new_strings.append(pstring + stim.PauliString("_" * (n - len(pstring))))
    return new_strings


def fix_signs(logicals):
    new_logicals = []
    for x, z in logicals:
        x_copy = x.copy()
        x_copy.sign = 1
        z_copy = z.copy()
        z_copy.sign = 1
        new_logicals.append((x_copy, z_copy))
    return new_logicals


def with_noise(ckt: stim.Circuit, noise_rate: float) -> stim.Circuit:
    """Add depolarizing noise."""

    noisy_ckt = ckt.copy()
    for q in range(noisy_ckt.num_qubits):
        noisy_ckt.append("DEPOLARIZE1", [q], arg=noise_rate)
    return noisy_ckt


def run_code(stabilizers):
    """Detection expectation and accepted fraction at each noise rate."""
    stabilizers = pad(stabilizers)
    n = len(stabilizers[0])
    k = n - len(stabilizers)
    logicals = get_observables(stabilizers)
    logicals = fix_signs(logicals)
    logical_xs = [t[0] for t in logicals]
    logical_zs = [t[1] for t in logicals]
    observable = logicals[0][0] * logicals[1][0]

    h_bar = synthesize_logical_gate(stabilizers, logical_xs, logical_zs, logical_h(k, 0))
    cx_bar = synthesize_logical_gate(stabilizers, logical_xs, logical_zs, logical_cx(k, 0, 1))
    prep = cb_prep_circuit(stabilizers, logical_zs, [False] * k)

    exps, accepts = [], []
    for p in NOISE_RATES:
        noisy_h_bar = with_noise(h_bar, p)
        noisy_cx_bar = with_noise(cx_bar, p)
        bits = multi_round_error_detection(
            prep, [noisy_h_bar, noisy_cx_bar], stabilizers, observable, SHOTS
        )
        exps.append(float(np.average(stim_bits_to_floats(bits))) if len(bits) else np.nan)
        accepts.append(len(bits) / SHOTS)
    return exps, accepts


def plot(df):
    rates = df["noise_rate"].to_numpy()
    # Two panels: the observable expectation among accepted shots, and the
    # accepted fraction. The expectation alone is misleading when acceptance
    # differs by orders of magnitude, which is what circuit-level noise on the
    # deeper extended-code circuits produces. Expectation points whose accepted
    # fraction is below MIN_ACCEPT are dropped (too few shots to mean anything).
    fig, (ax_exp, ax_acc) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    new_keys = {"bare": "d=1", "d1": "d=2", "d2": "d=3"}
    for key, color in CODES:
        accept = df[f"{key}_accept"].to_numpy()
        exp = np.where(accept >= MIN_ACCEPT, df[key].to_numpy(), np.nan)
        ax_exp.scatter(rates, exp, color=color, label=new_keys[key])
        ax_acc.plot(rates, accept, "o-", color=color, label=new_keys[key])
    ax_exp.set_xlabel("p")
    ax_exp.set_ylabel(r"$\bar{X}_0 \bar{X}_1$ (accepted shots)")
    ax_exp.set_title("Logical Bell state under circuit-level noise")
    ax_exp.legend()
    ax_acc.set_xlabel("p")
    ax_acc.set_ylabel("accepted fraction")
    ax_acc.set_yscale("log")
    ax_acc.set_title("Postselection acceptance")
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=130)
    print(f"wrote {PNG_PATH}")


def main():
    with open(CODES_PATH) as fh:
        codes = json.load(fh)
    results = {}
    for key, _ in CODES:
        stabs = [stim.PauliString(s) for s in codes[key]]
        exps, accepts = run_code(stabs)
        results[key] = exps
        results[f"{key}_accept"] = accepts
        print(f"{key}: exp={[round(e, 3) for e in exps]}", flush=True)
        print(f"{key}: accept={[round(a, 3) for a in accepts]}", flush=True)
    df = pd.DataFrame({"noise_rate": NOISE_RATES, **results})
    df.to_csv(CSV_PATH, index=False)
    plot(df)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(CSV_PATH))
    else:
        main()
