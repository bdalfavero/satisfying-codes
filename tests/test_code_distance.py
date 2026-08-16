"""Tests for the exact distance certifier.

The certifier's distance is checked against a brute-force search over all 4^n
Paulis (min weight of a Pauli that commutes with every stabilizer but is not in
the stabilizer group), on small codes where that is feasible.
"""

import itertools
import unittest

import numpy as np
import stim

from satisfying.code_distance import code_distance, logical_operators


def _sym(p):
    x, z = p.to_numpy()
    return tuple(np.concatenate([x, z]).astype(int))


def brute_distance(stabilizers):
    n = len(stabilizers[0])
    gens = [_sym(s) for s in stabilizers]
    group = set()
    for bits in itertools.product([0, 1], repeat=len(gens)):
        v = np.zeros(2 * n, dtype=int)
        for b, g in zip(bits, gens):
            if b:
                v ^= np.array(g)
        group.add(tuple(v))
    paulis = {0: "I", 1: "X", 2: "Y", 3: "Z"}
    best = None
    for mask in itertools.product(range(4), repeat=n):
        P = stim.PauliString([paulis[m] for m in mask])
        if all(P.commutes(s) for s in stabilizers) and _sym(P) not in group:
            w = sum(1 for m in mask if m)
            best = w if best is None or w < best else best
    return best


def ps(strings):
    return [stim.PauliString(s) for s in strings]


CODES = {
    "[[4,2,2]]": (ps(["XXXX", "ZZZZ"]), 2, 2),
    "[[5,1,3]]": (ps(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]), 1, 3),
    "[[6,2,2]] reps": (ps(["ZZIIII", "IIZZII", "IIIIZZ", "XXXXXX"]), 2, 2),
}


class TestCodeDistance(unittest.TestCase):
    def test_known_distances(self):
        for name, (stabs, _k, d) in CODES.items():
            dist, witness = code_distance(stabs)
            self.assertEqual(dist, d, msg=name)
            # the witness must really be a weight-d logical: commutes with all
            # stabilizers and is nonzero.
            self.assertTrue(all(witness.commutes(s) for s in stabs), msg=f"{name} commutes")
            self.assertEqual(sum(1 for c in str(witness) if c in "XYZ"), d, msg=f"{name} weight")

    def test_matches_brute_force(self):
        for name, (stabs, _k, _d) in CODES.items():
            self.assertEqual(code_distance(stabs)[0], brute_distance(stabs), msg=name)

    def test_logical_count_is_2k(self):
        for name, (stabs, k, _d) in CODES.items():
            self.assertEqual(len(logical_operators(stabs)), 2 * k, msg=name)
            # every logical commutes with every stabilizer (lies in the normalizer)
            for lg in logical_operators(stabs):
                self.assertTrue(all(lg.commutes(s) for s in stabs), msg=f"{name} normalizer")


if __name__ == "__main__":
    unittest.main()
