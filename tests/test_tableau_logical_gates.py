"""Tests for tableau (Gaussian-elimination) logical-gate synthesis.

Uses the [[4,2,2]] code with an explicit logical basis and checks the synthesized
circuit exactly: it preserves the codespace (every stabilizer maps to a +1
stabilizer) and conjugates the logical operators the way the target gate should,
signs included.
"""

import unittest

import numpy as np
import stim

from satisfying.tableau_logical_gates import (
    logical_cx, logical_h, synthesize_logical_gate,
)

STABS = [stim.PauliString("XXXX"), stim.PauliString("ZZZZ")]
XL = [stim.PauliString("XXII"), stim.PauliString("XIXI")]
ZL = [stim.PauliString("ZIZI"), stim.PauliString("ZZII")]
N = 4


def _symvec(p):
    x, z = p.to_numpy()
    return np.concatenate([x.astype(np.uint8), z.astype(np.uint8)])


def _rank(M):
    M = (M.copy() % 2)
    r = 0
    for c in range(M.shape[1]):
        piv = [i for i in range(r, M.shape[0]) if M[i, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


def _in_stabilizer_group(p):
    rows = np.array([_symvec(s) for s in STABS], dtype=np.uint8)
    return _rank(np.vstack([rows, _symvec(p)])) == _rank(rows)


class TestTableauLogicalGates(unittest.TestCase):
    def _verify(self, circ, expected_x, expected_z):
        u = circ.to_tableau()
        for s in STABS:                          # codespace preserved, exactly (+1)
            img = u(s)
            self.assertEqual(img.sign, 1)
            self.assertTrue(_in_stabilizer_group(img))
        for i in range(2):                       # logical action exact, mod stabilizers
            tx = u(XL[i]) * expected_x[i]
            tz = u(ZL[i]) * expected_z[i]
            self.assertEqual(tx.sign, 1)
            self.assertTrue(_in_stabilizer_group(tx))
            self.assertEqual(tz.sign, 1)
            self.assertTrue(_in_stabilizer_group(tz))

    def test_logical_hadamard(self):
        circ = synthesize_logical_gate(STABS, XL, ZL, logical_h(2, 0))
        # H on logical 0 swaps X0 <-> Z0 and fixes logical qubit 1.
        self._verify(circ, [ZL[0], XL[1]], [XL[0], ZL[1]])

    def test_logical_cnot(self):
        circ = synthesize_logical_gate(STABS, XL, ZL, logical_cx(2, 0, 1))
        # CX(0,1): X0 -> X0 X1, Z1 -> Z0 Z1, X1 and Z0 fixed.
        self._verify(circ, [XL[0] * XL[1], XL[1]], [ZL[0], ZL[0] * ZL[1]])


if __name__ == "__main__":
    unittest.main()
