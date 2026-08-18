"""Tests for discover_code and its lazy path.

These guard the behaviour that matters when the encoding or solver is changed
(for example folding native XOR or symmetry breaking into the default): the
lazy and eager paths must agree, a returned code must actually be valid, and
known SAT / UNSAT parameters must come out right.
"""

import unittest

import stim

from satisfying.sat import (
    _discover_code_xor, _min_weight_commuting, discover_code,
    discover_code_portfolio, enumerate_errors,
)


def detects_all_low_weight(stabilizers, n, d):
    """Every nonzero Pauli of weight < d anticommutes with some stabilizer."""
    errors = sum([enumerate_errors(n, w) for w in range(1, d)], start=[])
    return all(any(not e.commutes(s) for s in stabilizers) for e in errors)


def mutually_commute(stabilizers):
    return all(stabilizers[i].commutes(stabilizers[j])
               for i in range(len(stabilizers)) for j in range(i))


class TestDiscoverCode(unittest.TestCase):
    SMALL = [(6, 2, 2), (8, 2, 2), (8, 1, 3), (9, 1, 3), (10, 2, 3)]

    def test_lazy_matches_eager(self):
        # The lazy default and the eager cross-check must return the same answer.
        for n, k, d in self.SMALL:
            sat_eager, *_ = discover_code(n, k, d, lazy=False)
            sat_lazy, *_ = discover_code(n, k, d, lazy=True)
            self.assertEqual(sat_eager, sat_lazy, msg=f"[[{n},{k},{d}]]")

    def test_found_code_is_valid(self):
        # A SAT result must be a real code: generators commute and every error
        # below distance d is detected.
        for n, k, d in [(8, 1, 3), (9, 1, 3), (12, 2, 3)]:
            sat, stabilizers, _, _ = discover_code(n, k, d)
            self.assertTrue(sat, msg=f"[[{n},{k},{d}]] should be SAT")
            self.assertTrue(mutually_commute(stabilizers), msg=f"[[{n},{k},{d}]] commute")
            self.assertTrue(detects_all_low_weight(stabilizers, n, d),
                            msg=f"[[{n},{k},{d}]] detection")

    def test_known_sat(self):
        # [[4,2,2]] exists; the solver should find a distance-2 code on 4 qubits.
        sat, stabilizers, _, _ = discover_code(4, 2, 2)
        self.assertTrue(sat)
        self.assertTrue(detects_all_low_weight(stabilizers, 4, 2))

    def test_known_unsat(self):
        # One stabilizer (n-k=1) cannot detect all weight-1 errors on its qubits,
        # so [[3,2,2]] has no code. Both paths must agree it is UNSAT.
        self.assertFalse(discover_code(3, 2, 2, lazy=True)[0])
        self.assertFalse(discover_code(3, 2, 2, lazy=False)[0])

    def test_max_weight_yields_qldpc_code(self):
        # With a check-weight bound, every generator acts on at most that many
        # qubits, and the code is still valid (commutes, detects all weight < d).
        sat, stabilizers, _, _ = discover_code(10, 2, 3, max_weight=4)
        self.assertTrue(sat)
        self.assertTrue(all(s.weight <= 4 for s in stabilizers),
                        msg=f"weights {[s.weight for s in stabilizers]}")
        self.assertTrue(mutually_commute(stabilizers))
        self.assertTrue(detects_all_low_weight(stabilizers, 10, 3))

    def test_symmetry_breaking_is_sound(self):
        # Symmetry breaking must not change the SAT/UNSAT answer (it only removes
        # permuted duplicate solutions).
        for n, k, d in [(8, 1, 3), (10, 2, 3), (4, 2, 2), (3, 2, 2)]:
            without, *_ = discover_code(n, k, d, symmetry=False)
            with_sym, *_ = discover_code(n, k, d, symmetry=True)
            self.assertEqual(without, with_sym, msg=f"[[{n},{k},{d}]]")

    def test_seed_weight_matches_unseeded(self):
        # Eagerly seeding low-weight detection constraints must not change the
        # SAT/UNSAT answer, only how the lazy loop reaches it. A SAT result must
        # still be a valid code.
        for n, k, d in [(8, 1, 3), (10, 2, 3), (4, 2, 2), (3, 2, 2)]:
            base, *_ = discover_code(n, k, d, seed_weight=0)
            for sw in (1, 2):
                sat, stabilizers, _, _ = discover_code(n, k, d, seed_weight=sw)
                self.assertEqual(base, sat, msg=f"[[{n},{k},{d}]] seed={sw}")
                if sat:
                    self.assertTrue(detects_all_low_weight(stabilizers, n, d),
                                    msg=f"[[{n},{k},{d}]] seed={sw} detection")

    def test_portfolio_matches_single_solver(self):
        # The portfolio must return the same SAT/UNSAT answer as a single solver.
        for n, k, d in [(8, 1, 3), (4, 2, 2), (3, 2, 2)]:
            winner = discover_code_portfolio(n, k, d, timeout=120)
            self.assertIsNotNone(winner, msg=f"[[{n},{k},{d}]] returned nothing")
            sat_single, *_ = discover_code(n, k, d)
            self.assertEqual(winner[1][0], sat_single, msg=f"[[{n},{k},{d}]]")

    def test_xor_path_matches_and_is_valid(self):
        # The native-XOR solver (the portfolio's high-d member) must agree with
        # the default path on SAT/UNSAT and return a valid code when SAT.
        for n, k, d in [(8, 1, 3), (10, 2, 3), (4, 2, 2), (3, 2, 2)]:
            sat_xor, stabilizers, _, _ = _discover_code_xor(n, k, d)
            sat_def, *_ = discover_code(n, k, d)
            self.assertEqual(sat_xor, sat_def, msg=f"[[{n},{k},{d}]]")
            if sat_xor:
                self.assertTrue(mutually_commute(stabilizers), msg=f"[[{n},{k},{d}]] commute")
                self.assertTrue(detects_all_low_weight(stabilizers, n, d),
                                msg=f"[[{n},{k},{d}]] detection")

    def test_min_weight_commuting_matches_brute_force(self):
        # The cut-finder must return the true minimum-weight nonzero Pauli that
        # commutes with every stabilizer.
        cases = [
            ([stim.PauliString("ZZ")], 2),
            ([stim.PauliString("XXXX"), stim.PauliString("ZZZZ")], 4),
            ([stim.PauliString("ZZI"), stim.PauliString("IZZ")], 3),
        ]
        for stabilizers, n in cases:
            weight, witness = _min_weight_commuting(stabilizers, n)
            self.assertTrue(all(witness.commutes(s) for s in stabilizers))
            brute = None
            for w in range(1, n + 1):
                hits = [e for e in enumerate_errors(n, w)
                        if all(e.commutes(s) for s in stabilizers)]
                if hits:
                    brute = w
                    break
            self.assertEqual(weight, brute, msg=f"n={n}")


if __name__ == "__main__":
    unittest.main()
