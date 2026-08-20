from functools import reduce
from typing import Optional

import cirq
import numpy as np
import openfermion as of
import stim


def stim_pauli_string_to_cirq(stim_pauli: stim.PauliString) -> cirq.PauliString:
    """Convert a stim PauliString to a cirq PauliString."""
    qs = cirq.LineQubit.range(len(stim_pauli))
    cirq_ops = []
    for i, p in enumerate(stim_pauli):
        if p == 1:
            cirq_ops.append(cirq.X.on(qs[i]))
        elif p == 2:
            cirq_ops.append(cirq.Y.on(qs[i]))
        elif p == 3:
            cirq_ops.append(cirq.Z.on(qs[i]))
        else:
            pass
    return stim_pauli.sign * reduce(lambda a, b: a * b, cirq_ops, cirq.PauliString())


def cirq_pauli_string_to_stim(cirq_pauli: cirq.PauliString, qs: Optional[list[cirq.Qid]] = None) -> stim.PauliString:
    """Convert a cirq PauliString to stim.

    Note that the coefficient will be automatically converted to one of
    [1, -1, i, -i] based on whichever is closest.
    """
    if qs is None:
        qs = list(cirq_pauli.qubits)
    assert set(cirq_pauli.qubits).issubset(set(qs))

    dense_pstring = cirq_pauli.dense(qs)
    pauli_ints = list(dense_pstring.pauli_mask)
    coeff = dense_pstring.coefficient
    int_char_conversion = {0: "I", 1: "X", 2: "Y", 3: "Z"}
    pauli_chars = [int_char_conversion[p] for p in pauli_ints]
    if abs(coeff.real) >= abs(coeff.imag):
        if coeff.real >= 0:
            sign_str = ""
        else:
            sign_str = "-"
    elif coeff.imag >= 0:
        sign_str = "i"
    else:
        sign_str = "-i"
    return stim.PauliString(sign_str + "".join(pauli_chars))


def get_observables(
    stabilizers: list[stim.PauliString],
) -> list[tuple[stim.PauliString, stim.PauliString]]:
    """Find independent logical operators for a stabilizer code with stim.

    See https://quantumcomputing.stackexchange.com/q/37812.
    """
    completed_tableau = stim.Tableau.from_stabilizers(
        stabilizers,
        allow_redundant=True,
        allow_underconstrained=True,
    )

    observables = []
    for k in range(len(completed_tableau))[::-1]:
        z = completed_tableau.z_output(k)
        if z in stabilizers:
            break
        x = completed_tableau.x_output(k)
        observables.append((x, z))

    return observables


def to_groups_of(groups: list[list[cirq.PauliString]]) -> list[of.QubitOperator]:
    """Convert groups from List[List[cirq.PauliString]] to List[of.QubitOperator]."""
    maps = {cirq.X: "X", cirq.Y: "Y", cirq.Z: "Z"}

    groups_of: list[of.QubitOperator] = []
    for group in groups:
        group_of = of.QubitOperator()

        for p in group:
            group_of += of.QubitOperator(
                " ".join([f"{maps[v]}{k.x}" for k, v in p._qubit_pauli_map.items()]), coefficient=p.coefficient
            )
        groups_of.append(group_of)

    return groups_of


def cirq_pauli_sum_to_openfermion_qubop(psum: cirq.PauliSum) -> of.QubitOperator:
    groups = [[ps for ps in psum]]
    qubop_list = to_groups_of(groups)
    assert len(qubop_list) == 1
    return qubop_list[0]


def stim_pauli_string_to_circuit(pstring: stim.PauliString) -> stim.Circuit:
    circuit = stim.Circuit()
    for i, p in enumerate(pstring):
        if p == 1:
            circuit.append("X", [i])
        elif p == 2:
            circuit.append("Y", [i])
        elif p == 3:
            circuit.append("Z", [i])
    return circuit


def stim_bits_to_floats(stim_bits: np.ndarray) -> np.ndarray:
    floats = []
    for bit in stim_bits:
        if bit:
            floats.append(-1.0)
        else:
            floats.append(1.0)
    return np.array(floats)


def pad(strings: list[stim.PauliString]) -> list[stim.PauliString]:
    """Pad Pauli strings with identities to a common length."""
    n = max(len(s) for s in strings)
    return [s + stim.PauliString("_" * (n - len(s))) if len(s) < n else s for s in strings]


def fix_signs(
    logicals: list[tuple[stim.PauliString, stim.PauliString]],
) -> list[tuple[stim.PauliString, stim.PauliString]]:
    new_logicals = []
    for x, z in logicals:
        x_copy = x.copy()
        x_copy.sign = 1
        z_copy = z.copy()
        z_copy.sign = 1
        new_logicals.append((x_copy, z_copy))
    return new_logicals


def with_noise(ckt: cirq.Circuit, noise_rate: float) -> cirq.Circuit:
    """Add depolarizing noise."""
    noisy_ckt = ckt.copy()
    for q in ckt.all_qubits():
        noisy_ckt.append(cirq.DepolarizingChannel(p=noise_rate).on(q))
    return noisy_ckt


def logical_observable_to_physical(
    observable: cirq.PauliString, logical_xs: list[stim.PauliString], logical_zs: list[stim.PauliString]
) -> cirq.PauliString:
    ps = cirq.PauliString()
    for q, p in observable.items():
        if p == cirq.X:
            ps *= stim_pauli_string_to_cirq(logical_xs[q.x])
        elif p == cirq.Z:
            ps *= stim_pauli_string_to_cirq(logical_zs[q.x])
        else:
            ps *= 1j * stim_pauli_string_to_cirq(logical_xs[q.x]) * stim_pauli_string_to_cirq(logical_zs[q.x])
    return ps
