import unittest

import cirq
import scipy.linalg as la

from satisfying.error_detection import cirq_z_pstring_rotation


class TestZRotation(unittest.TestCase):
    def test_single_rz(self):
        q = cirq.LineQubit(0)
        ps = cirq.Z.on(q)
        rads = 0.1
        real_ckt = cirq_z_pstring_rotation(ps, rads)
        target_ckt = cirq.Circuit()
        target_ckt.append(cirq.Rz(rads=rads).on(q))
        self.assertTrue(la.norm(cirq.unitary(target_ckt) - cirq.unitary(real_ckt)) <= 1e-6)

    def test_twoq_rz(self):
        qs = cirq.LineQubit.range(2)
        ps = cirq.Z.on(qs[0]) * cirq.Z.on(qs[1])
        rads = 0.3
        real_ckt = cirq_z_pstring_rotation(ps, rads)
        real_unitary = cirq.unitary(real_ckt)
        target_unitary = la.expm(-1.0j * cirq.unitary(ps) * rads / 2)
        self.assertTrue(la.norm(real_unitary - target_unitary) <= 1e-6)

    def test_threeq_rz(self):
        qs = cirq.LineQubit.range(4)
        ps = cirq.Z.on(qs[0]) * cirq.Z.on(qs[1]) * cirq.Z.on(qs[3])
        rads = 0.3
        real_ckt = cirq_z_pstring_rotation(ps, rads)
        real_unitary = cirq.unitary(real_ckt)
        target_unitary = la.expm(-1.0j * cirq.unitary(ps) * rads / 2)
        self.assertTrue(la.norm(real_unitary - target_unitary) <= 1e-6)


if __name__ == "__main__":
    unittest.main()
