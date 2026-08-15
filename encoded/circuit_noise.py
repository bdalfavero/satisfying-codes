"""Circuit-level depolarizing noise.

The bare detection experiment appends a single depolarizing layer after each
logical gate circuit and leaves state preparation and measurement noiseless.
This applies a circuit-level model instead: depolarizing noise after every
physical gate (one-qubit gates get DEPOLARIZE1, two-qubit gates DEPOLARIZE2),
depolarizing after resets, and a readout flip on measurements. Applied to the
whole assembled circuit, this also makes state preparation noisy, which the
single-layer model did not.
"""

import stim


def circuit_level_noise(circuit: stim.Circuit, p: float,
                        measure_p: float | None = None) -> stim.Circuit:
    """A copy of `circuit` with depolarizing noise after every gate and a
    readout flip on every measurement.

    Arguments:
    circuit - The noiseless circuit (gates, resets, measurements).
    p - Depolarizing rate after one- and two-qubit gates and after resets.
    measure_p - Readout flip probability on measurements; defaults to p.

    Returns:
    The noisy circuit. Noise instructions already present are passed through.
    """

    if measure_p is None:
        measure_p = p
    out = stim.Circuit()
    for inst in circuit.flattened():
        gate = stim.gate_data(inst.name)
        targets = inst.targets_copy()
        if gate.produces_measurements:
            # Readout flip: fold the flip probability into the measurement's
            # own argument (MPP/M accept a measurement-noise argument).
            out.append(inst.name, targets, measure_p)
            continue
        out.append(inst)
        if gate.is_unitary:
            qubits = [t.qubit_value for t in targets if t.is_qubit_target]
            if gate.is_two_qubit_gate:
                for i in range(0, len(qubits), 2):
                    out.append("DEPOLARIZE2", qubits[i:i + 2], p)
            else:
                out.append("DEPOLARIZE1", qubits, p)
        elif inst.name in ("R", "RX", "RY"):
            qubits = [t.qubit_value for t in targets if t.is_qubit_target]
            out.append("DEPOLARIZE1", qubits, p)
    return out
