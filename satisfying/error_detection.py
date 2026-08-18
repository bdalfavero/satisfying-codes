from collections.abc import Callable
from copy import deepcopy

import cirq
import numpy as np
import stim
import stimcirq

from satisfying.tableau_logical_gates import (
    logical_cx,
    logical_h,
    synthesize_logical_gate,
)
from satisfying.utils import stim_pauli_string_to_cirq


def pauli_string_measure_circuit(pstring: stim.PauliString, ancilla: int) -> stim.Circuit:
    """Generate a circuit that measures a PauliString.

    Arguments:
    pstring - A Pauli string to be measured.
    ancilla - Index of the ancillary qubit. The index should be greater
    than the size of the string.

    Returns:
    The measurement circuit.

    """
    assert ancilla not in range(len(pstring)), f"Got ancilla {ancilla} for string of length {len(pstring)}."
    diag_ckt = stim.Circuit()
    for i, p in enumerate(pstring):
        if p == 1:
            diag_ckt.append("H", i)
        if p == 2:
            diag_ckt.append("S", i)
            diag_ckt.append("H", i)
    cnot_ckt = stim.Circuit()
    for i, p in enumerate(pstring):
        if p != 0:
            cnot_ckt.append("CNOT", [i, ancilla])
    total_ckt = diag_ckt + cnot_ckt + diag_ckt.inverse()
    total_ckt.append("M", ancilla)
    return total_ckt


def _filter_results(final_measurements: np.ndarray) -> np.ndarray:
    """Filter out measurements for which the syndrome is not all zero."""
    valid_measurements = []  # Bits from the observable for good shots.
    for row in final_measurements:
        stabilizer_bits = row[:-1]
        observable_bit = row[-1]
        if np.all(np.invert(stabilizer_bits)):
            valid_measurements.append(observable_bit)
    return np.array(valid_measurements)


def run_with_error_detection(
    circuit: stim.Circuit,
    stabilizers: list[stim.PauliString],
    observable: stim.PauliString,
    shots: int,
    noise_rate: float = 0.0,
) -> np.ndarray:
    """Measure the eigenvalues of a Pauli string after executing a circuit.

    Postselects on all stabilizers being measured as zero.
    """
    total_ckt = deepcopy(circuit)
    for stab in stabilizers:
        total_ckt.append("MPP", stab, arg=noise_rate)
    total_ckt.append("MPP", observable)
    sampler = total_ckt.compile_sampler()
    result = sampler.sample(shots)
    final_measurements = result[:, (result.shape[1] - len(stabilizers) - 1) :]
    assert final_measurements.shape[1] == len(stabilizers) + 1
    return _filter_results(final_measurements)


def multi_round_error_detection(
    prep_circuit: stim.Circuit,
    operations: list[stim.Circuit],
    stabilizers: list[stim.PauliString],
    observable: stim.PauliString,
    shots: int,
    use_measure_circuits: bool = False,
    noise_model: Callable[[stim.Circuit], stim.Circuit] | None = None,
    measure_noise_rate: float = 0.0,
) -> np.ndarray:
    """Perform multiple logical operations, interspersed with rounds of error detection.

    Start by performing transversal initialization with the stabilizers, then
    alternate performing a logical operation and measuring all of the stabilizers.

    Arguments:
    prep_circuit - Circuit that prepares the initial logical state.
    operations - Circuits representing the noisy logical operations.
    stabilizers - The stabilizers of the code.
    observable - A Pauli string to be measured at the end.
    shots - Number of shots to perform.
    use_measure_circuit - Whether to use real measurement circuits or the MPP instruction.
    noise_model - Optional callable applied to the whole assembled circuit before
        sampling (e.g. circuit_level_noise). Use this to add noise to state
        preparation and measurement, not just the operations; when given, pass
        the operations in noiseless.
    measure_noise_rate - Rate at which measured bit flip if using MPP.

    Returns:
    eigenvalues - The eigenvalues of the observable in binary form.

    """
    nq = max([prep_circuit.num_qubits] + [op.num_qubits for op in operations])

    measure_ckt = stim.Circuit()
    for i, stab in enumerate(stabilizers):
        if use_measure_circuits:
            measure_ckt += pauli_string_measure_circuit(stab, nq + i)
        else:
            measure_ckt.append("MPP", stab, arg=measure_noise_rate)

    total_ckt = stim.Circuit()
    total_ckt += prep_circuit
    total_ckt += measure_ckt
    for operation in operations:
        total_ckt += operation
        total_ckt += measure_ckt
    total_ckt.append("MPP", observable)
    if noise_model is not None:
        total_ckt = noise_model(total_ckt)
    sampler = total_ckt.compile_sampler()
    result = sampler.sample(shots)
    final_measurements = result[:, (result.shape[1] - (len(operations) + 1) * len(stabilizers) - 1) :]
    assert final_measurements.shape[1] == (len(operations) + 1) * len(stabilizers) + 1
    return _filter_results(final_measurements)


def pauli_string_to_gates_circuit(pauli_str: stim.PauliString) -> stim.Circuit:
    circuit = stim.Circuit()

    # Append X gates
    for qubit in pauli_str.pauli_indices("X"):
        circuit.append("X", qubit)

    # Append Y gates
    for qubit in pauli_str.pauli_indices("Y"):
        circuit.append("Y", qubit)

    # Append Z gates
    for qubit in pauli_str.pauli_indices("Z"):
        circuit.append("Z", qubit)

    return circuit


def cirq_z_pstring_rotation(ps: cirq.PauliString, rads: float) -> cirq.Circuit:
    """Generate a rotation under a Z-type Pauli string."""
    diag_ckt = _cirq_pstring_diag_circuit(ps)
    cnot_ckt = cirq.Circuit()
    for i, (q, p) in enumerate(ps.after(diag_ckt).items()):
        assert p == cirq.Z, f"Pauli string {ps} has non-Z pauli {p}."
        if i != 0:
            cnot_ckt.append(cirq.CNOT(q, ps.qubits[0]))
    ps_after = ps.after(diag_ckt + cnot_ckt)
    assert len(ps_after.qubits) == 1, f"Pauli string {ps}->{ps_after} should be weight one."
    total_ckt = diag_ckt.copy()
    total_ckt += cnot_ckt
    total_ckt.append(cirq.Rz(rads=rads).on(ps_after.qubits[0]))
    total_ckt += cirq.inverse(cnot_ckt)
    total_ckt += cirq.inverse(diag_ckt)
    return total_ckt


def _cirq_logical_circuit_to_physical_gates(
    logical_circuit: cirq.Circuit,
    stabilizers: list[stim.PauliString],
    logical_xs: stim.PauliString,
    logical_zs: stim.PauliString,
) -> list[cirq.Circuit]:
    """Convert a logical circuit to its physical equivalent."""
    assert len(logical_xs) == len(logical_zs)
    k = len(logical_xs)

    physical_gates = []
    for moment in logical_circuit:
        for op in moment:
            if op.gate == cirq.X:
                x = op.qubits[0].x
                stim_ckt = pauli_string_to_gates_circuit(logical_xs[x])
                physical_gates.append(stimcirq.stim_circuit_to_cirq_circuit(stim_ckt))
            elif op.gate == cirq.Z:
                x = op.qubits[0].x
                stim_ckt = pauli_string_to_gates_circuit(logical_zs[x])
                physical_gates.append(stimcirq.stim_circuit_to_cirq_circuit(stim_ckt))
            elif op.gate == cirq.H:
                x = op.qubits[0].x
                stim_ckt = synthesize_logical_gate(stabilizers, logical_xs, logical_zs, logical_h(k, x))
                physical_gates.append(stimcirq.stim_circuit_to_cirq_circuit(stim_ckt))
            elif op.gate == cirq.CNOT:
                x_ctrl = op.qubits[0].x
                x_target = op.qubits[1].x
                stim_ckt = synthesize_logical_gate(stabilizers, logical_xs, logical_zs, logical_cx(k, x_ctrl, x_target))
                physical_gates.append(stimcirq.stim_circuit_to_cirq_circuit(stim_ckt))
            elif op.gate == cirq.I:
                continue
            elif isinstance(op.gate, cirq.Rz):
                rads = op.gate._rads
                x = op.qubits[0].x
                cirq_zstring = stim_pauli_string_to_cirq(logical_zs[x])
                physical_gates.append(cirq_z_pstring_rotation(cirq_zstring, rads))
            else:
                raise ValueError(f"Gate {op.gate} is not recognized.")
    return physical_gates


def _cirq_syndrome_circuit(stabilizers: list[stim.PauliString], offset: int = 0) -> cirq.Circuit:
    ckt = stim.Circuit()
    for stab in stabilizers:
        ckt.append("MPP", stab)
    cirq_ckt = stimcirq.stim_circuit_to_cirq_circuit(ckt)
    new_cirq_ckt = cirq.Circuit()
    for moment in cirq_ckt.moments:
        for op in moment:
            observable = op.gate.observable().sparse(op.qubits)
            mkey_int = int(op.gate.mkey.name)
            new_key = f"{mkey_int + offset}"
            new_cirq_ckt.append(cirq.measure_single_paulistring(observable, key=new_key))
    return new_cirq_ckt


def assert_cirq_pstring_is_diagonal(pstring: cirq.PauliString) -> None:
    for q, p in pstring.items():
        assert p == cirq.Z, f"Pauli string {pstring} is not diagonal."


def _cirq_pstring_diag_circuit(pstring: cirq.PauliString) -> cirq.Circuit:
    diag_ckt = cirq.Circuit()
    for q, p in pstring.items():
        if p == cirq.X:
            diag_ckt.append(cirq.H(q))
        if p == cirq.Y:
            # diag_ckt.append(cirq.S(q))
            # diag_ckt.append(cirq.S(q))
            diag_ckt.append(cirq.inverse(cirq.S(q)))
            diag_ckt.append(cirq.H(q))
    return diag_ckt


def _cirq_pstring_measure_ckt(pstring: cirq.PauliString, ancilla: cirq.Qid, key: str) -> cirq.Circuit:
    """Construct a circuit to measure a Pauli string."""
    assert ancilla not in pstring.qubits, f"Got ancilla {ancilla} for string with qubits {pstring.qubits}."
    diag_ckt = cirq.Circuit()
    for q, p in pstring.items():
        if p == cirq.X:
            diag_ckt.append(cirq.H(q))
        if p == cirq.Y:
            # diag_ckt.append(cirq.S(q))
            # diag_ckt.append(cirq.S(q))
            diag_ckt.append(cirq.inverse(cirq.S(q)))
            diag_ckt.append(cirq.H(q))
    cnot_ckt = cirq.Circuit()
    assert_cirq_pstring_is_diagonal(pstring.after(diag_ckt))
    assert pstring.after(diag_ckt).coefficient.real > 0.0
    for q, p in pstring.items():
        if p != 0:
            # cnot_ckt.append("CNOT", [i, ancilla])
            cnot_ckt.append(cirq.CNOT(q, ancilla))
    total_ckt = diag_ckt + cnot_ckt + cirq.inverse(diag_ckt)
    # total_ckt.append("M", ancilla)
    total_ckt.append(cirq.M(ancilla, key=key))
    return total_ckt


def simulate_cirq_error_detection(
    prep_ckt: stim.Circuit,
    logical_ckt: cirq.Circuit,
    observable: cirq.PauliString,
    stabilizers: list[stim.PauliString],
    logical_xs: stim.PauliString,
    logical_zs: stim.PauliString,
    shots: int,
    noise_callback: Callable[[cirq.Circuit], cirq.Circuit],
    ancillae: list[cirq.Qid] | None = None,
    use_explicit: bool = True,
) -> float:
    """Simulate a logical circuit with error detection in cirq.

    Arguments:
    prep_ckt - stim Circuit used to prepare the logical |0> state.
    logical_ckt - Representation of the logical circuit.
    observable - Pauli string to measure at the end. Must be physical, not logical.
    stabilizers - Stabilizers of the code.
    logical_xs - Logical X operators in order.
    logical_zs - Logical Z operators in order.
    shots - Number of shots to simulate.
    noise_callback - Function that adds noise to a cirq Circuit. Only applied to the gates.
    ancillae - Ancillae used to measure the syndrome and observables.
    use_explicit - Whether to convert the measurement circuit from Stim (if True)
    or build it directly (if False).

    """
    if ancillae is None:
        nq = prep_ckt.num_qubits
        ancillae = cirq.LineQubit.range(nq, nq + len(stabilizers) + 1)
    assert len(set(ancillae).intersection(observable.qubits)) == 0

    def explicit_syndrome_circuit(offset: int) -> cirq.Circuit:
        meas_ckt = cirq.Circuit()
        for j, stab in enumerate(stabilizers):
            stab_cirq = stim_pauli_string_to_cirq(stab)
            meas_ckt += _cirq_pstring_measure_ckt(stab_cirq, ancillae[j], key=f"{offset * len(stabilizers) + j}")
        return meas_ckt

    physical_gates = _cirq_logical_circuit_to_physical_gates(logical_ckt, stabilizers, logical_xs, logical_zs)
    total_circuit = cirq.Circuit()
    total_circuit += stimcirq.stim_circuit_to_cirq_circuit(prep_ckt)
    for i, gate_ckt in enumerate(physical_gates):
        assert gate_ckt.all_qubits().issubset(total_circuit.all_qubits())
        total_circuit += noise_callback(gate_ckt)
        if not use_explicit:
            measure_ckt = _cirq_syndrome_circuit(stabilizers, offset=i * len(stabilizers))
            total_circuit += measure_ckt
        else:
            total_circuit += explicit_syndrome_circuit(i)
    assert set(observable.qubits).issubset(total_circuit.all_qubits()), (
        f"Got observable {observable} but circuit has qubits {total_circuit.all_qubits()}"
    )
    if not use_explicit:
        total_circuit.append(cirq.measure_single_paulistring(observable, key="X"))
    else:
        total_circuit.append(_cirq_pstring_measure_ckt(observable, ancillae[-1], key="X"))

    sim = cirq.Simulator()
    # sim = qsimcirq.QSimSimulator()
    results = sim.sample(total_circuit, repetitions=shots)
    results_filtered = _filter_results(results.to_numpy().astype(bool))
    rejection_rate = float(results_filtered.size) / results.shape[0]
    return results_filtered, rejection_rate


def cirq_error_detection_circuit(
    prep_ckt: stim.Circuit,
    logical_ckt: cirq.Circuit,
    observable: cirq.PauliString,
    stabilizers: list[stim.PauliString],
    logical_xs: stim.PauliString,
    logical_zs: stim.PauliString,
    shots: int,
    noise_callback: Callable[[cirq.Circuit], cirq.Circuit],
    ancillae: list[cirq.Qid] | None = None,
    use_explicit: bool = True,
    disable_measurements: bool = True,
) -> float:
    """Get the circuit for an error detection experiment, optionally turning off measurement gadgets.

    Arguments:
    prep_ckt - stim Circuit used to prepare the logical |0> state.
    logical_ckt - Representation of the logical circuit.
    observable - Pauli string to measure at the end. Must be physical, not logical.
    stabilizers - Stabilizers of the code.
    logical_xs - Logical X operators in order.
    logical_zs - Logical Z operators in order.
    shots - Number of shots to simulate.
    noise_callback - Function that adds noise to a cirq Circuit. Only applied to the gates.
    ancillae - Ancillae used to measure the syndrome and observables.
    use_explicit - Whether to convert the measurement circuit from Stim (if True)
    or build it directly (if False).

    """
    if ancillae is None:
        nq = prep_ckt.num_qubits
        ancillae = cirq.LineQubit.range(nq, nq + len(stabilizers) + 1)
    assert len(set(ancillae).intersection(observable.qubits)) == 0

    def explicit_syndrome_circuit(offset: int) -> cirq.Circuit:
        meas_ckt = cirq.Circuit()
        for j, stab in enumerate(stabilizers):
            stab_cirq = stim_pauli_string_to_cirq(stab)
            meas_ckt += _cirq_pstring_measure_ckt(stab_cirq, ancillae[j], key=f"{offset * len(stabilizers) + j}")
        return meas_ckt

    physical_gates = _cirq_logical_circuit_to_physical_gates(logical_ckt, stabilizers, logical_xs, logical_zs)
    total_circuit = cirq.Circuit()
    total_circuit += stimcirq.stim_circuit_to_cirq_circuit(prep_ckt)
    for i, gate_ckt in enumerate(physical_gates):
        assert gate_ckt.all_qubits().issubset(total_circuit.all_qubits())
        total_circuit += noise_callback(gate_ckt)
        if not disable_measurements:
            if not use_explicit:
                measure_ckt = _cirq_syndrome_circuit(stabilizers, offset=i * len(stabilizers))
                total_circuit += measure_ckt
            else:
                total_circuit += explicit_syndrome_circuit(i)
    assert set(observable.qubits).issubset(total_circuit.all_qubits()), (
        f"Got observable {observable} but circuit has qubits {total_circuit.all_qubits()}"
    )
    if not disable_measurements:
        if not use_explicit:
            total_circuit.append(cirq.measure_single_paulistring(observable, key="X"))
        else:
            total_circuit.append(_cirq_pstring_measure_ckt(observable, ancillae[-1], key="X"))
    return total_circuit
