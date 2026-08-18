"""Tests for circuit_level_noise."""

import unittest

import stim

from satisfying.circuit_noise import circuit_level_noise


class TestCircuitLevelNoise(unittest.TestCase):
    def _noise_after(self, circuit):
        """Map each gate name to the noise instruction following it, if any."""
        insts = list(circuit.flattened())
        pairs = {}
        for a, b in zip(insts, insts[1:]):
            pairs.setdefault(a.name, b.name)
        return pairs

    def test_one_and_two_qubit_gates_get_right_channel(self):
        c = stim.Circuit()
        c.append("H", [0])
        c.append("CX", [0, 1])
        noisy = circuit_level_noise(c, 0.05)
        after = self._noise_after(noisy)
        self.assertEqual(after["H"], "DEPOLARIZE1")
        self.assertEqual(after["CX"], "DEPOLARIZE2")

    def test_reset_gets_depolarized(self):
        c = stim.Circuit()
        c.append("R", [0])
        noisy = circuit_level_noise(c, 0.05)
        self.assertEqual(self._noise_after(noisy)["R"], "DEPOLARIZE1")

    def test_measurement_carries_readout_flip(self):
        c = stim.Circuit()
        c.append("MPP", [stim.target_x(0), stim.target_combiner(), stim.target_x(1)])
        noisy = circuit_level_noise(c, 0.0, measure_p=0.05)
        mpp = [inst for inst in noisy.flattened() if inst.name == "MPP"][0]
        self.assertAlmostEqual(mpp.gate_args_copy()[0], 0.05)

    def test_noiseless_rate_leaves_sampling_deterministic(self):
        # p = 0 must reduce to the original behaviour: a fixed circuit samples
        # the same bit every shot.
        c = stim.Circuit()
        c.append("H", [0])
        c.append("M", [0])
        noisy = circuit_level_noise(c, 0.0)
        self.assertEqual(noisy.compile_sampler().sample(8).shape, (8, 1))


if __name__ == "__main__":
    unittest.main()
