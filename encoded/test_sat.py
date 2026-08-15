import unittest
import warnings
from pysat.formula import (
    Atom, Neg, And, XOr,
    PYSAT_TRUE, PYSAT_FALSE
)
from pysat.solvers import Glucose3
import numpy as np
import stim
from encoded.stabilizer_code import StabilizerCode
# Alias so pytest does not collect this helper as a test function.
from encoded.add_stabilizers import test_group_membership as check_group_membership
from encoded.sat import (
    solve_single_stabilizer, VariableString, ErrorConstraint,
    VarStringsCommuteConstraint, solve_multiple_stabilizers,
    vector_formula_equality, unique_syndrome_formula,
    enumerate_errors, solve_to_correct_errors,
    group_memebership_formula,
    fixed_to_variable_commutation_constraint,
    syndrome_not_zero_formula,
    register_tensor_product, combinatorial_tensor_product,
    CommutationConstraint,
    solve_detectable_builder,
    increase_code_distance,
    extend_distance_lazy,
    solve_detectable_mutate,
    discover_code,
    solve_css,
    solve_css_any_split,
    discover_code_logicals
)


def pauli_to_row(pstring: stim.PauliString) -> np.ndarray:
    """Binary symplectic row [x | z] for a fixed Pauli string."""

    xs, zs = pstring.to_numpy()
    return np.hstack((xs, zs))


def syndrome_of(err: stim.PauliString, stabilizers) -> tuple:
    """Syndrome of an error with respect to a list of fixed stabilizers."""

    return tuple(int(not err.commutes(s)) for s in stabilizers)

class TestSingleStabilizer(unittest.TestCase):

    def test_zzi_detect_iix(self):
        stabilizers = [stim.PauliString("ZZI")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IIX")
        new_stabilizer = solve_single_stabilizer(code, [err], pad=False)
        comm_tests = [new_stabilizer.commutes(stabilizer) for stabilizer in stabilizers]
        err_comm_test = not new_stabilizer.commutes(err)
        self.assertTrue(all(comm_tests + [err_comm_test]))

    def test_repetition_distance_four(self):
        stabilizers = [stim.PauliString("ZZI"), stim.PauliString("IZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("XXXI")
        err2 = stim.PauliString("IIIX")
        new_stabilizer = solve_single_stabilizer(code, [err, err2], pad=True)
        mask = list(new_stabilizer)
        # new_stabilizer should have two Z's and two I's.
        num_zs = mask.count(3)
        num_ids = mask.count(0)
        self.assertTrue((num_zs == 2) and (num_ids == 2))


class TestErrorConstraints(unittest.TestCase):

    def test_zzi_xii(self):
        var_string = VariableString(3, 0)
        err = stim.PauliString("XII")
        assignment_string = stim.PauliString("ZZI")
        assignment_ints = var_string.assignment_from_stim(assignment_string)
        formula = ErrorConstraint(err).to_formula([var_string])
        self.assertTrue(formula.satisfied(model=assignment_ints))

    def test_phase_flip_izi(self):
        var_string1 = VariableString(3, 0)
        var_string2 = VariableString(3, 1)
        err = stim.PauliString("IZI")
        assignment_string1 = stim.PauliString("XXI")
        assignment_string2 = stim.PauliString("XIX")
        assignment_ints1 = var_string1.assignment_from_stim(assignment_string1)
        assignment_ints2 = var_string2.assignment_from_stim(assignment_string2)
        assignment_ints = assignment_ints1 + assignment_ints2
        formula = ErrorConstraint(err).to_formula([var_string1, var_string2])
        self.assertTrue(formula.satisfied(model=assignment_ints))

    def test_phase_flip_xii(self):
        var_string1 = VariableString(3, 0)
        var_string2 = VariableString(3, 1)
        err = stim.PauliString("XII")
        assignment_string1 = stim.PauliString("XXI")
        assignment_string2 = stim.PauliString("XIX")
        assignment_ints1 = var_string1.assignment_from_stim(assignment_string1)
        assignment_ints2 = var_string2.assignment_from_stim(assignment_string2)
        assignment_ints = assignment_ints1 + assignment_ints2
        formula = ErrorConstraint(err).to_formula([var_string1, var_string2])
        self.assertFalse(formula.satisfied(model=assignment_ints))

    def test_phase_flip_completion_xii(self):
        var_string1 = VariableString(3, 0)
        err = stim.PauliString("XII")
        assignment_string1 = stim.PauliString("XXI")
        code = StabilizerCode.from_stim([assignment_string1])
        assignment_string2 = stim.PauliString("XIX")
        assignment_ints = var_string1.assignment_from_stim(assignment_string2)
        formula = ErrorConstraint(err, code).to_formula([var_string1])
        self.assertFalse(formula.satisfied(model=assignment_ints))

    def test_bit_flip_completion_xii(self):
        var_string1 = VariableString(3, 0)
        err = stim.PauliString("IXI")
        assignment_string1 = stim.PauliString("ZZI")
        code = StabilizerCode.from_stim([assignment_string1])
        assignment_string2 = stim.PauliString("ZIZ")
        assignment_ints = var_string1.assignment_from_stim(assignment_string2)
        formula = ErrorConstraint(err, code).to_formula([var_string1])
        self.assertTrue(formula.satisfied(model=assignment_ints))


class TestVariableString(unittest.TestCase):

    def test_ip_xx_zz(self):
        """The strings XX and ZZ commute, so if we build the inner product
        formula and assign the binary forms of those strings, then
        the formula should evaluate to False."""

        pstring1 = stim.PauliString("XX")
        pstring2 = stim.PauliString("ZZ")
        var_string1 = VariableString(2, 0)
        var_string2 = VariableString(2, 1)
        ip_formula = var_string1.inner(var_string2)
        assignment1 = var_string1.assignment_from_stim(pstring1)
        assignment2 = var_string2.assignment_from_stim(pstring2)
        assignment = assignment1 + assignment2
        self.assertFalse(ip_formula.satisfied(assignment))

    def test_ip_xx_xz(self):
        """The strings XX and XZ anticommute, so if we build the inner product
        formula and assign the binary forms of those strings, then
        the formula should evaluate to True."""

        pstring1 = stim.PauliString("XX")
        pstring2 = stim.PauliString("XZ")
        var_string1 = VariableString(2, 0)
        var_string2 = VariableString(2, 1)
        ip_formula = var_string1.inner(var_string2)
        assignment1 = var_string1.assignment_from_stim(pstring1)
        assignment2 = var_string2.assignment_from_stim(pstring2)
        assignment = assignment1 + assignment2
        self.assertTrue(ip_formula.satisfied(assignment))

    def test_ip_xxii_iizz(self):
        """The strings XXII and IIZZ commute, so if we build the inner
        product formula and assign the binary forms of those strings, then
        the formula should evaluate to False."""

        pstring1 = stim.PauliString("XX__")
        pstring2 = stim.PauliString("__ZZ")
        var_string1 = VariableString(4, 0)
        var_string2 = VariableString(4, 1)
        ip_formula = var_string1.inner(var_string2)
        assignment1 = var_string1.assignment_from_stim(pstring1)
        assignment2 = var_string2.assignment_from_stim(pstring2)
        assignment = assignment1 + assignment2
        self.assertFalse(ip_formula.satisfied(assignment))

    def test_from_stim_no_vars(self):
        pstring = stim.PauliString("IXYZ")
        var_string = VariableString.from_stim(pstring, 4, 0)
        x_atoms, z_atoms = var_string.atoms
        target_x_atoms = [PYSAT_FALSE, PYSAT_TRUE, PYSAT_TRUE, PYSAT_FALSE]
        target_z_atoms = [PYSAT_FALSE, PYSAT_FALSE, PYSAT_TRUE, PYSAT_TRUE]
        self.assertTrue((x_atoms == target_x_atoms) and (target_z_atoms == z_atoms))

    def test_from_stim_two_vars(self):
        pstring = stim.PauliString("IXYZ")
        var_string = VariableString.from_stim(pstring, 6, 0)
        x_atoms, z_atoms = var_string.atoms
        target_x_atoms = [PYSAT_FALSE, PYSAT_TRUE, PYSAT_TRUE, PYSAT_FALSE]
        target_z_atoms = [PYSAT_FALSE, PYSAT_FALSE, PYSAT_TRUE, PYSAT_TRUE]
        self.assertTrue((x_atoms[:4] == target_x_atoms) and (target_z_atoms == z_atoms[:4]) and (len(x_atoms) == 6))

    def test_from_stim_to_stim(self):
        pstring = stim.PauliString("IXYZ")
        var_string = VariableString.from_stim(pstring, 4, 0)
        pstring_from_var = var_string.assign_to_stim([])
        self.assertEqual(pstring_from_var, pstring)

    def test_from_stim_to_stim_with_vars(self):
        pstring = stim.PauliString("IXYZ")
        var_string = VariableString.from_stim(pstring, 6, 0)
        x_atoms, z_atoms = var_string.atoms
        assignment = [x_atoms[4].name, -x_atoms[5].name, -z_atoms[4].name, z_atoms[5].name]
        pstring_from_var = var_string.assign_to_stim(assignment)
        target_pstring = pstring + stim.PauliString("XZ")
        self.assertEqual(pstring_from_var, target_pstring)


class TestVarStringsCommute(unittest.TestCase):

    def test_xx_zz(self):
        pstring1 = stim.PauliString("XX")
        pstring2 = stim.PauliString("ZZ")
        var_string1 = VariableString(2, 0)
        var_string2 = VariableString(2, 1)
        constraint = VarStringsCommuteConstraint([var_string1, var_string2])
        commute_formula = constraint.to_formula()
        assignment1 = var_string1.assignment_from_stim(pstring1)
        assignment2 = var_string2.assignment_from_stim(pstring2)
        assignment = assignment1 + assignment2
        self.assertTrue(commute_formula.satisfied(assignment))

    def test_422(self):
        stabilizers = [stim.PauliString("XXXX"), stim.PauliString("ZZZZ")]
        var_strings = [VariableString(4, i) for i in range(len(stabilizers))]
        assignments = []
        for var_string, stabilizer in zip(var_strings, stabilizers):
            assignments.append(var_string.assignment_from_stim(stabilizer))
        assignment = sum(assignments, start=[])
        constraint = VarStringsCommuteConstraint(var_strings)
        constraint_formula = constraint.to_formula()
        self.assertTrue(constraint_formula.satisfied(assignment))

    def test_513(self):
        stabilizers = [
            stim.PauliString("XZZXI"),
            stim.PauliString("IXZZX"),
            stim.PauliString("XIXZZ"),
            stim.PauliString("ZXIXZ")
        ]
        var_strings = [VariableString(5, i) for i in range(len(stabilizers))]
        assignments = []
        for var_string, stabilizer in zip(var_strings, stabilizers):
            assignments.append(var_string.assignment_from_stim(stabilizer))
        assignment = sum(assignments, start=[])
        constraint = VarStringsCommuteConstraint(var_strings)
        constraint_formula = constraint.to_formula()
        self.assertTrue(constraint_formula.satisfied(assignment))

    def test_three_strings_one_anticommuting_pair(self):
        """With XX, ZZ, XZ the pair (XX, ZZ) commutes but (XX, XZ) does not,
        so the constraint must be violated. Regression test: the formula was
        previously Neg(And(...)), which only required one commuting pair."""

        pstrings = [stim.PauliString("XX"), stim.PauliString("ZZ"), stim.PauliString("XZ")]
        var_strings = [VariableString(2, i) for i in range(len(pstrings))]
        assignment = []
        for var_string, pstring in zip(var_strings, pstrings):
            assignment += var_string.assignment_from_stim(pstring)
        constraint = VarStringsCommuteConstraint(var_strings)
        constraint_formula = constraint.to_formula()
        self.assertFalse(constraint_formula.satisfied(assignment))


class TestMultipleStabilizers(unittest.TestCase):

    def test_zzi_detect_iix(self):
        stabilizers = [stim.PauliString("ZZI")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IIX")
        new_stabilizers = solve_multiple_stabilizers(code, [err], 1)
        new_stabilizer = new_stabilizers[0]
        comm_tests = [new_stabilizer.commutes(stabilizer) for stabilizer in stabilizers]
        err_comm_test = not new_stabilizer.commutes(err)
        self.assertTrue(all(comm_tests + [err_comm_test]))

    def test_repetition_distance_four(self):
        stabilizers = [stim.PauliString("ZZI"), stim.PauliString("IZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("XXXI")
        err2 = stim.PauliString("IIIX")
        new_stabilizers = solve_multiple_stabilizers(code, [err, err2], 1)
        new_stabilizer = new_stabilizers[0]
        mask = list(new_stabilizer)
        # new_stabilizer should have two Z's and two I's.
        num_zs = mask.count(3)
        num_ids = mask.count(0)
        self.assertTrue((num_zs == 2) and (num_ids == 2))

    def test_zz_add_two(self):
        stabilizers = [stim.PauliString("ZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("Z_"), stim.PauliString("XX")]
        new_stabilizers = solve_multiple_stabilizers(code, errs, 2)
        all_tests = []
        for err in errs:
            comm_tests = [not stab.commutes(err) for stab in new_stabilizers]
            all_tests.append(any(comm_tests))
        for new_stabilizer in new_stabilizers:
            for stabilizer in stabilizers:
                all_tests.append(new_stabilizer.commutes(stabilizer))
        self.assertTrue(all(all_tests))

    def test_zzi_detect_iix_change_original(self):
        stabilizers = [stim.PauliString("ZZI")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IIX")
        new_stabilizers = solve_multiple_stabilizers(code, [err], 1, change_original=True)
        comm_tests = []
        for i, stab_i in enumerate(new_stabilizers):
            for j, stab_j in enumerate(new_stabilizers):
                if j > i:
                    comm_tests.append(stab_i.commutes(stab_j))
        err_comm_test = any([not stabilizer.commutes(err) for stabilizer in new_stabilizers])
        self.assertTrue(all(comm_tests + [err_comm_test]))

    def test_zz_add_two_change_original(self):
        stabilizers = [stim.PauliString("ZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("Z_"), stim.PauliString("XX")]
        new_stabilizers = solve_multiple_stabilizers(code, errs, 2, change_original=True)
        all_tests = []
        for err in errs:
            comm_tests = [not stab.commutes(err) for stab in new_stabilizers]
            all_tests.append(any(comm_tests) or check_group_membership(err, new_stabilizers))
        for i, stab_i in enumerate(new_stabilizers):
            for j, stab_j in enumerate(new_stabilizers):
                if j > i:
                    all_tests.append(stab_i.commutes(stab_j))
        self.assertTrue(all(all_tests))

    def test_zizi_iziz_err_zizi(self):
        """Detect an error that is already a stabilizer (the Fermi-Hubbard
        case from the oops-all-vars branch). Such an error acts trivially on
        the code space, so a valid solution either anticommutes with it or
        keeps it inside the stabilizer group."""

        stabilizers = [stim.PauliString("ZIZI"), stim.PauliString("IZIZ")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IZIZ")
        new_stabilizers = solve_multiple_stabilizers(code, [err], 1, change_original=True)
        self.assertIsNotNone(new_stabilizers)
        detected = any(not stabilizer.commutes(err) for stabilizer in new_stabilizers)
        trivial = check_group_membership(err, new_stabilizers)
        self.assertTrue(detected or trivial)

    def test_repetition_distance_four_change_original(self):
        stabilizers = [stim.PauliString("ZZI"), stim.PauliString("IZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("XXXI")
        err2 = stim.PauliString("IIIX")
        new_stabilizers = solve_multiple_stabilizers(code, [err, err2], 1, change_original=True)
        new_stabilizer = new_stabilizers[0]
        mask = list(new_stabilizer)
        # new_stabilizer should have two Z's and two I's.
        num_zs = mask.count(3)
        num_ids = mask.count(0)
        self.assertTrue((num_zs == 2) and (num_ids == 2))


class TestVectorEquality(unittest.TestCase):

    def test_two_atoms(self):
        x = Atom("x")
        y = Atom("y")
        vec1 = [x]
        vec2 = [y]
        eq_formula = vector_formula_equality(vec1, vec2)
        eq_formula.clausify()
        self.assertTrue(eq_formula.satisfied([x, y]))

    def test_two_atoms_neq(self):
        x = Atom("x")
        y = Atom("y")
        vec1 = [Neg(x)]
        vec2 = [y]
        eq_formula = vector_formula_equality(vec1, vec2)
        eq_formula.clausify()
        self.assertTrue(eq_formula.satisfied([x, Neg(y)]))

    def test_four_atoms(self):
        x = Atom("x")
        y = Atom("y")
        z = Atom("z")
        w = Atom("w")
        vec1 = [Neg(x), And(z, w)]
        vec2 = [y, XOr(x, w)]
        eq_formula = vector_formula_equality(vec1, vec2)
        eq_formula.clausify()
        self.assertFalse(eq_formula.satisfied([x, Neg(y), z, w]))


class TestUniqueSyndrome(unittest.TestCase):

    def test_zzi_izz(self):
        """If we start with a code that has only <ZZI> and assign the new stabilizer to be
        IZZ, then we should get a code that can correct all single-qubit bit flip errors."""

        stabilizer = stim.PauliString("ZZ_")
        code = StabilizerCode.from_stim([stabilizer])
        var_string = VariableString(3, 0)
        x_atoms, z_atoms = var_string.x_atoms, var_string.z_atoms
        assignment = [Neg(x_atoms[0]), Neg(x_atoms[1]), Neg(x_atoms[2]), Neg(z_atoms[0]), z_atoms[1], z_atoms[2]]
        errs = [stim.PauliString("X__"), stim.PauliString("_X_"), stim.PauliString("__X")]
        unique_formula = unique_syndrome_formula(code, [var_string], errs)
        self.assertTrue(unique_formula.satisfied(assignment))

    def test_zzi_iiz(self):
        """If we start with a code that has only <ZZI> and assign the new stabilizer to be
        IIZ, then we should get a code that cannot correct all single-qubit bit flip errors."""

        stabilizer = stim.PauliString("ZZ_")
        code = StabilizerCode.from_stim([stabilizer])
        var_string = VariableString(3, 0)
        x_atoms, z_atoms = var_string.x_atoms, var_string.z_atoms
        assignment = [Neg(x_atoms[0]), Neg(x_atoms[1]), Neg(x_atoms[2]), Neg(z_atoms[0]), Neg(z_atoms[1]), z_atoms[2]]
        errs = [stim.PauliString("X__"), stim.PauliString("_X_"), stim.PauliString("__X")]
        unique_formula = unique_syndrome_formula(code, [var_string], errs)
        self.assertFalse(unique_formula.satisfied(assignment))

    def test_xxi_ixx(self):
        """If we start with a code that has only <XXI> and assign the new stabilizer to be
        IXX, then we should get a code that can correct all single-qubit phase flip errors."""

        stabilizer = stim.PauliString("XX_")
        code = StabilizerCode.from_stim([stabilizer])
        var_string = VariableString(3, 0)
        x_atoms, z_atoms = var_string.x_atoms, var_string.z_atoms
        assignment = [Neg(x_atoms[0]), x_atoms[1], x_atoms[2], Neg(z_atoms[0]), Neg(z_atoms[1]), Neg(z_atoms[2])]
        errs = [stim.PauliString("Z__"), stim.PauliString("_Z_"), stim.PauliString("__Z")]
        unique_formula = unique_syndrome_formula(code, [var_string], errs)
        self.assertTrue(unique_formula.satisfied(assignment))

    def test_five_qubit(self):
        """Start with the first three stabilizers of the five-qubit code and add on the other two as variables.
        Test that all desired errors have unique syndromes."""

        stabilizers = [
            stim.PauliString("XZZXI"),
            stim.PauliString("IXZZX"),
            stim.PauliString("XIXZZ")
        ]
        code = StabilizerCode.from_stim(stabilizers)
        var_strings = [VariableString(5, 0), VariableString(5, 1)]
        x_atoms1, z_atoms1 = var_strings[0].x_atoms, var_strings[0].z_atoms
        x_atoms2, z_atoms2 = var_strings[1].x_atoms, var_strings[1].z_atoms
        assignment = [
            # First string
            x_atoms1[0], Neg(x_atoms1[1]), x_atoms1[2], Neg(x_atoms1[3]), Neg(x_atoms1[4]),
            Neg(z_atoms1[0]), Neg(z_atoms1[1]), Neg(z_atoms1[2]), z_atoms1[3], z_atoms1[4],
            # Second string
            Neg(x_atoms2[0]), x_atoms2[1], Neg(x_atoms2[2]), x_atoms2[3], Neg(x_atoms2[4]),
            z_atoms2[0], Neg(z_atoms2[1]), Neg(z_atoms2[2]), Neg(z_atoms2[3]), z_atoms2[4],
        ]
        errs = enumerate_errors(5, 1)
        unique_formula = unique_syndrome_formula(code, var_strings, errs)
        self.assertTrue(unique_formula.satisfied(assignment))

    def test_five_qubit_uncorrectable(self):
        """Start with the first three stabilizers of the five-qubit code and add on the other two as variables.
        Test that all weight-two errors cannot be corrected."""

        stabilizers = [
            stim.PauliString("XZZXI"),
            stim.PauliString("IXZZX"),
            stim.PauliString("XIXZZ")
        ]
        code = StabilizerCode.from_stim(stabilizers)
        var_strings = [VariableString(5, 0), VariableString(5, 1)]
        x_atoms1, z_atoms1 = var_strings[0].x_atoms, var_strings[0].z_atoms
        x_atoms2, z_atoms2 = var_strings[1].x_atoms, var_strings[1].z_atoms
        assignment = [
            # First string
            x_atoms1[0], Neg(x_atoms1[1]), x_atoms1[2], Neg(x_atoms1[3]), Neg(x_atoms1[4]),
            Neg(z_atoms1[0]), Neg(z_atoms1[1]), Neg(z_atoms1[2]), z_atoms1[3], z_atoms1[4],
            # Second string
            Neg(x_atoms2[0]), x_atoms2[1], Neg(x_atoms2[2]), x_atoms2[3], Neg(x_atoms2[4]),
            z_atoms2[0], Neg(z_atoms2[1]), Neg(z_atoms2[2]), Neg(z_atoms2[3]), z_atoms2[4],
        ]
        errs = enumerate_errors(5, 2)
        unique_formula = unique_syndrome_formula(code, var_strings, errs)
        self.assertFalse(unique_formula.satisfied(assignment))


class TestCorrectErrors(unittest.TestCase):
    """Test the function sat.solve_to_correct_errors."""

    def test_zzi(self):
        stabilizer = stim.PauliString("ZZ")
        code = StabilizerCode.from_stim([stabilizer])
        errs = [stim.PauliString("X__"), stim.PauliString("_X_"), stim.PauliString("__X")]
        new_stabilizers = solve_to_correct_errors(code, errs, 1)
        self.assertTrue(new_stabilizers[0][-1] == 3 or new_stabilizers[0][-1] == 2)

    def test_extended_repetition(self):
        """This case shows a subtlety. If we insert all single-qubit phase flip errors
        into the errs list below, the algorithm will fail to find a solution. This is because
        the phase flip errors of the extended repetition code can only be corrected up
        to a stabilizer."""

        stabilizers = [stim.PauliString("ZZ_"), stim.PauliString("_ZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("Z__"), stim.PauliString("_Z_"), stim.PauliString("__Z")]
        new_stabilizers = solve_to_correct_errors(code, errs, 1)
        self.assertTrue(new_stabilizers[0].weight >= 0)

    def test_zz_correct_xi_ix(self):
        stabilizers = [stim.PauliString("ZZ")]
        errs = [stim.PauliString("__"), stim.PauliString("X_"), stim.PauliString("_X")]
        code = StabilizerCode.from_stim(stabilizers)
        new_stabilizers = solve_to_correct_errors(code, errs, 1)
        self.assertFalse(new_stabilizers[0].commutes(stim.PauliString("XX")))

    def test_zz_correct_arbitrary(self):
        stabilizers = [stim.PauliString("ZZ")]
        errs = [
            stim.PauliString("__"),
            stim.PauliString("X_"), stim.PauliString("_X"),
            stim.PauliString("Z_"), stim.PauliString("_Z"),
        ]
        code = StabilizerCode.from_stim(stabilizers)
        new_stabilizers = solve_to_correct_errors(code, errs, 2)
        tests = []
        for err in errs:
            if err != stim.PauliString("_" * len(err)):
                tests.append(any([not err.commutes(stab) for stab in new_stabilizers + stabilizers]))
        self.assertTrue(all(tests))


class TestGroupMembership(unittest.TestCase):

    def test_id_in_zzi_izz(self):
        """I is always in <ZZI, IZZ>, so d=[00] satisfies the formula."""

        s1 = stim.PauliString("ZZ_")
        s2 = stim.PauliString("_ZZ")
        code = StabilizerCode.from_stim([s1, s2])
        pstring = stim.PauliString("___")
        formula, ds = group_memebership_formula(code, [], pstring, 0)
        self.assertTrue(formula.satisfied([Neg(ds[0]), Neg(ds[1])]))

    def test_ziz_in_zzi_izz(self):
        """ZIZ = ZZI * IZZ, so d=[11] satisfies the formula."""

        s1 = stim.PauliString("ZZ_")
        s2 = stim.PauliString("_ZZ")
        code = StabilizerCode.from_stim([s1, s2])
        pstring = stim.PauliString("Z_Z")
        formula, ds = group_memebership_formula(code, [], pstring, 0)
        self.assertTrue(formula.satisfied([ds[0], ds[1]]))

    def test_ziz_in_zzi_izz_var_string(self):
        """Same as test_ziz_in_zzi_izz, but the second string is variable and we assign
        it to be IZZ."""

        s1 = stim.PauliString("ZZ_")
        code = StabilizerCode.from_stim([s1])
        s2 = VariableString(3, 0)
        xs, zs = s2.atoms
        pstring = stim.PauliString("Z_Z")
        formula, ds = group_memebership_formula(code, [s2], pstring, 0)
        self.assertTrue(formula.satisfied([
            ds[0], ds[1],
            Neg(xs[0]), Neg(xs[1]), Neg(xs[2]),
            Neg(zs[0]), zs[1], zs[2],
        ]))

    def test_yy_in_xx_zz(self):
        """Test that YY is in <XX, ZZ>."""

        s1 = stim.PauliString("XX")
        s2 = stim.PauliString("ZZ")
        code = StabilizerCode.from_stim([s1, s2])
        pstring = stim.PauliString("YY")
        formula, ds = group_memebership_formula(code, [], pstring, 0)
        self.assertTrue(formula.satisfied([ds[0], ds[1]]))

    def test_yz_not_in_xx_zz(self):
        """Test that YZ is not in <XX, ZZ>."""

        s1 = stim.PauliString("XX")
        s2 = stim.PauliString("ZZ")
        code = StabilizerCode.from_stim([s1, s2])
        pstring = stim.PauliString("YZ")
        formula, _ = group_memebership_formula(code, [], pstring, 0)
        g = Glucose3()
        for clause in list(formula):
            g.add_clause(clause)
        result = g.solve()
        self.assertFalse(result)

    def test_yy_in_xx_zz_var_strings(self):
        """Test that YY is in <XX, ZZ>. Use variable strings."""

        s1 = VariableString(2, 0)
        s2 = VariableString(2, 1)
        xs1, zs1 = s1.atoms
        xs2, zs2 = s2.atoms
        pstring = stim.PauliString("YY")
        formula, ds = group_memebership_formula(None, [s1, s2], pstring, 0)
        self.assertTrue(formula.satisfied([
            ds[0], ds[1],
            xs1[0], xs1[1], Neg(zs1[0]), Neg(zs1[1]),
            Neg(xs2[0]), Neg(xs2[1]), zs2[0], zs2[1]
        ]))



class TestFixedToVariableCommutation(unittest.TestCase):
    """Tests for fixed_to_variable_commutation_constraint."""

    def test_commuting_assignment_satisfies(self):
        """ZZ commutes with the fixed row XX, so the commutes=True formula holds."""

        var_string = VariableString(2, 0)
        row = pauli_to_row(stim.PauliString("XX"))
        formula = fixed_to_variable_commutation_constraint(row, var_string, True)
        assignment = var_string.assignment_from_stim(stim.PauliString("ZZ"))
        self.assertTrue(formula.satisfied(assignment))

    def test_anticommuting_assignment_violates(self):
        """XZ anticommutes with the fixed row XX, so the commutes=True formula fails."""

        var_string = VariableString(2, 0)
        row = pauli_to_row(stim.PauliString("XX"))
        formula = fixed_to_variable_commutation_constraint(row, var_string, True)
        assignment = var_string.assignment_from_stim(stim.PauliString("XZ"))
        self.assertFalse(formula.satisfied(assignment))

    def test_anticommute_constraint(self):
        """The commutes=False formula holds for an anticommuting assignment."""

        var_string = VariableString(2, 0)
        row = pauli_to_row(stim.PauliString("XX"))
        formula = fixed_to_variable_commutation_constraint(row, var_string, False)
        assignment = var_string.assignment_from_stim(stim.PauliString("XZ"))
        self.assertTrue(formula.satisfied(assignment))

    def test_single_pauli_row(self):
        """A weight-one fixed row exercises the single-literal branches."""

        var_string = VariableString(2, 0)
        row = pauli_to_row(stim.PauliString("Z_"))
        formula = fixed_to_variable_commutation_constraint(row, var_string, True)
        commuting = var_string.assignment_from_stim(stim.PauliString("Z_"))
        anticommuting = var_string.assignment_from_stim(stim.PauliString("X_"))
        self.assertTrue(formula.satisfied(commuting))
        self.assertFalse(formula.satisfied(anticommuting))

    def test_identity_row(self):
        """The identity commutes with everything and anticommutes with nothing."""

        var_string = VariableString(2, 0)
        row = pauli_to_row(stim.PauliString("__"))
        self.assertIs(
            fixed_to_variable_commutation_constraint(row, var_string, True), PYSAT_TRUE
        )
        self.assertIs(
            fixed_to_variable_commutation_constraint(row, var_string, False), PYSAT_FALSE
        )

    def test_exhaustive_two_qubits(self):
        """For every fixed/assigned pair of two-qubit Paulis, the formula value
        must match stim's commutation result."""

        paulis = ["__", "X_", "Y_", "Z_", "_X", "XX", "YZ", "ZZ", "YY"]
        for fixed_str in paulis:
            fixed = stim.PauliString(fixed_str)
            row = pauli_to_row(fixed)
            for assigned_str in paulis:
                assigned = stim.PauliString(assigned_str)
                var_string = VariableString(2, 0)
                formula = fixed_to_variable_commutation_constraint(row, var_string, True)
                assignment = var_string.assignment_from_stim(assigned)
                if formula is PYSAT_TRUE:
                    value = True
                elif formula is PYSAT_FALSE:
                    value = False
                else:
                    value = formula.satisfied(assignment)
                self.assertEqual(
                    value, fixed.commutes(assigned),
                    msg=f"fixed={fixed_str}, assigned={assigned_str}"
                )


class TestSyndromeNotZero(unittest.TestCase):
    """Tests for syndrome_not_zero_formula."""

    def test_zero_syndrome(self):
        """XX_ commutes with both ZZ_ and the assigned __Z, so snz is False."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ_")])
        var_string = VariableString(3, 0)
        assignment = var_string.assignment_from_stim(stim.PauliString("__Z"))
        err = stim.PauliString("XX_")
        formula = syndrome_not_zero_formula(code, [var_string], err)
        self.assertFalse(formula.satisfied(assignment))

    def test_nonzero_from_fixed_code(self):
        """X__ anticommutes with ZZ_, so snz is True for any assignment."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ_")])
        var_string = VariableString(3, 0)
        assignment = var_string.assignment_from_stim(stim.PauliString("__Z"))
        err = stim.PauliString("X__")
        formula = syndrome_not_zero_formula(code, [var_string], err)
        self.assertTrue(formula.satisfied(assignment))

    def test_nonzero_from_variable_string(self):
        """__X commutes with the code but anticommutes with the assigned __Z."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ_")])
        var_string = VariableString(3, 0)
        assignment = var_string.assignment_from_stim(stim.PauliString("__Z"))
        err = stim.PauliString("__X")
        formula = syndrome_not_zero_formula(code, [var_string], err)
        self.assertTrue(formula.satisfied(assignment))


class TestEnumerateErrors(unittest.TestCase):

    def test_count_weight_one(self):
        errs = enumerate_errors(3, 1)
        self.assertEqual(len(errs), 9)

    def test_count_weight_two(self):
        # C(4, 2) * 3^2 = 54
        errs = enumerate_errors(4, 2)
        self.assertEqual(len(errs), 54)

    def test_all_unique_and_correct_weight(self):
        errs = enumerate_errors(4, 2)
        self.assertEqual(len(set(str(e) for e in errs)), len(errs))
        self.assertTrue(all(e.weight == 2 for e in errs))
        self.assertTrue(all(len(e) == 4 for e in errs))


class TestTensorProducts(unittest.TestCase):

    def test_register_tensor_product(self):
        strings1 = [stim.PauliString("XX")]
        strings2 = [stim.PauliString("Z")]
        result = register_tensor_product(strings1, strings2)
        self.assertEqual(result, [stim.PauliString("XX_"), stim.PauliString("__Z")])

    def test_combinatorial_tensor_product(self):
        errs1 = [stim.PauliString("X_"), stim.PauliString("Z_")]
        errs2 = [stim.PauliString("Y")]
        result = combinatorial_tensor_product(errs1, errs2)
        self.assertEqual(result, [stim.PauliString("X_Y"), stim.PauliString("Z_Y")])

    def test_combinatorial_count(self):
        errs1 = enumerate_errors(2, 1)
        errs2 = enumerate_errors(2, 1)
        result = combinatorial_tensor_product(errs1, errs2)
        self.assertEqual(len(result), len(errs1) * len(errs2))
        self.assertTrue(all(len(e) == 4 for e in result))


class TestCommutationConstraintClass(unittest.TestCase):

    def test_all_commute(self):
        """XXXX commutes with both ZZZZ-code rows under all_commute=True."""

        code = StabilizerCode.from_stim(
            [stim.PauliString("ZZ__"), stim.PauliString("__ZZ")]
        )
        var_string = VariableString(4, 0)
        formula = CommutationConstraint(code, True).to_formula(var_string)
        assignment = var_string.assignment_from_stim(stim.PauliString("XXXX"))
        self.assertTrue(formula.satisfied(assignment))

    def test_all_commute_violated(self):
        """X___ anticommutes with ZZ__, violating all_commute=True."""

        code = StabilizerCode.from_stim(
            [stim.PauliString("ZZ__"), stim.PauliString("__ZZ")]
        )
        var_string = VariableString(4, 0)
        formula = CommutationConstraint(code, True).to_formula(var_string)
        assignment = var_string.assignment_from_stim(stim.PauliString("X___"))
        self.assertFalse(formula.satisfied(assignment))

    def test_anticommute_any(self):
        """With commutes=False and all_commute=False, anticommuting with one row suffices."""

        code = StabilizerCode.from_stim(
            [stim.PauliString("ZZ__"), stim.PauliString("__ZZ")]
        )
        var_string = VariableString(4, 0)
        formula = CommutationConstraint(code, False, all_commute=False).to_formula(var_string)
        assignment = var_string.assignment_from_stim(stim.PauliString("X___"))
        self.assertTrue(formula.satisfied(assignment))


class TestSolverOutputProperties(unittest.TestCase):
    """Property-based checks of solver outputs: rather than asserting an exact
    Pauli string (solutions are generally not unique), assert the semantic
    properties the solution must satisfy."""

    def assert_valid_stabilizer_set(self, stabilizers):
        """All stabilizers must mutually commute."""

        for i in range(len(stabilizers)):
            for j in range(i):
                self.assertTrue(
                    stabilizers[i].commutes(stabilizers[j]),
                    msg=f"Stabilizers {stabilizers[j]} and {stabilizers[i]} anticommute."
                )

    def assert_correctable(self, stabilizers, errs):
        """Each error must be detectable or a stabilizer, and each pair of
        errors must have distinct syndromes or differ by a stabilizer."""

        self.assert_valid_stabilizer_set(stabilizers)
        for err in errs:
            detectable = syndrome_of(err, stabilizers) != (0,) * len(stabilizers)
            trivial = check_group_membership(err, stabilizers)
            self.assertTrue(
                detectable or trivial,
                msg=f"Error {err} is undetectable and not a stabilizer."
            )
        for i in range(len(errs)):
            for j in range(i):
                if syndrome_of(errs[i], stabilizers) == syndrome_of(errs[j], stabilizers):
                    self.assertTrue(
                        check_group_membership(errs[i] * errs[j], stabilizers),
                        msg=f"Errors {errs[i]} and {errs[j]} share a syndrome "
                            "but do not differ by a stabilizer."
                    )

    def test_zz_single_qubit_bit_flips(self):
        """Regression test: solving <ZZ> + one qubit against all single bit flips
        must not leave any error with a zero syndrome (previously the solver
        could return a stabilizer leaving __X undetectable)."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [stim.PauliString("X__"), stim.PauliString("_X_"), stim.PauliString("__X")]
        new_stabilizers = solve_to_correct_errors(code, errs, 1)
        # solve_to_correct_errors pads `code` in place, so code.to_stim() is
        # already on n + m qubits here.
        stabilizers = code.to_stim() + new_stabilizers
        self.assert_correctable(stabilizers, errs)

    def test_zz_arbitrary_single_qubit_errors(self):
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [
            stim.PauliString("__"),
            stim.PauliString("X_"), stim.PauliString("_X"),
            stim.PauliString("Z_"), stim.PauliString("_Z"),
        ]
        new_stabilizers = solve_to_correct_errors(code, errs, 2)
        stabilizers = code.to_stim() + new_stabilizers
        padded_errs = [err + stim.PauliString("__") for err in errs]
        self.assert_correctable(stabilizers, padded_errs)

    def test_multiple_stabilizers_detect_all(self):
        """solve_multiple_stabilizers output must detect every requested error."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [stim.PauliString("Z_"), stim.PauliString("XX")]
        new_stabilizers = solve_multiple_stabilizers(code, errs, 2)
        stabilizers = code.to_stim()
        padded_errs = [err + stim.PauliString("__") for err in errs]
        self.assert_valid_stabilizer_set(stabilizers + new_stabilizers)
        for err in padded_errs:
            detected = any(not err.commutes(s) for s in stabilizers + new_stabilizers)
            trivial = check_group_membership(err, stabilizers + new_stabilizers)
            self.assertTrue(detected or trivial, msg=f"Error {err} not detected.")

    def test_multiple_stabilizers_three_added_commute(self):
        """Regression test: with three or more added stabilizers, the result
        must still be a mutually commuting set (previously the commutation
        constraint only required one commuting pair)."""

        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = enumerate_errors(2, 1)
        errs = [err + stim.PauliString("___") for err in errs]
        new_stabilizers = solve_multiple_stabilizers(code, errs, 3)
        self.assertIsNotNone(new_stabilizers)
        self.assert_valid_stabilizer_set(code.to_stim() + new_stabilizers)


class TestMaxDetection(unittest.TestCase):
    """Tests for the weighted MAX-SAT solver solve_max_detection."""

    def test_full_detection_when_satisfiable(self):
        from encoded.sat import solve_max_detection
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [stim.PauliString("__X")]
        new_stabilizers, detected = solve_max_detection(code, errs, 1)
        self.assertIsNotNone(new_stabilizers)
        self.assertEqual(detected, [True])

    def test_prioritizes_heavy_errors(self):
        """Detecting all nine weight-1 errors on three qubits with one added
        stabilizer is provably unsatisfiable. With Z errors weighted 10x,
        the optimum sacrifices exactly one weight-1.0 error and never a Z."""

        from encoded.sat import solve_max_detection
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = enumerate_errors(3, 1)
        weights = [
            10.0 if set(str(e).replace("+", "")) <= {"Z", "_"} else 1.0
            for e in errs
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new_stabilizers, detected = solve_max_detection(
                code, errs, 1, weights=weights
            )
        self.assertIsNotNone(new_stabilizers)
        sacrificed = [
            (e, w) for e, d, w in zip(errs, detected, weights) if not d
        ]
        self.assertEqual(len(sacrificed), 1)
        self.assertEqual(sacrificed[0][1], 1.0)
        # The result must still be a valid extension.
        padded = [stim.PauliString("ZZ_")]
        for stabilizer in new_stabilizers:
            for old in padded:
                self.assertTrue(stabilizer.commutes(old))


class TestMaxCorrection(unittest.TestCase):
    """Tests for the weighted MAX-SAT solver solve_max_correction."""

    def test_uses_stabilizer_equivalence(self):
        """Four errors with only three non-zero syndromes available is still
        fully correctable because Z__ and _Z_ differ by the stabilizer ZZ_,
        so the optimum has zero cost."""

        from encoded.sat import solve_max_correction
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [
            stim.PauliString("X__"), stim.PauliString("_X_"),
            stim.PauliString("Z__"), stim.PauliString("_Z_"),
        ]
        new_stabilizers, detected, confused = solve_max_correction(code, errs, 1)
        self.assertIsNotNone(new_stabilizers)
        self.assertTrue(all(detected))
        self.assertEqual(confused, [])

    def test_optimal_sacrifice(self):
        """All nine weight-1 errors with one added stabilizer cannot be fully
        correctable. With Z errors weighted 10x, RC2 is exact, so the lost
        weight must equal the instance's optimum (17.0: hand-checked - any
        solution detecting all Z errors forces a heavy confused pair)."""

        from encoded.sat import solve_max_correction
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = enumerate_errors(3, 1)
        weights = [
            10.0 if set(str(e).replace("+", "")) <= {"Z", "_"} else 1.0
            for e in errs
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new_stabilizers, detected, confused = solve_max_correction(
                code, errs, 1, weights=weights
            )
        self.assertIsNotNone(new_stabilizers)
        lost = sum(w for w, d in zip(weights, detected) if not d)
        lost += sum(min(weights[j], weights[i]) for j, i in confused)
        self.assertAlmostEqual(lost, 17.0)
        for stabilizer in new_stabilizers:
            self.assertTrue(stabilizer.commutes(stim.PauliString("ZZ_")))


class TestIncreaseDistanceErrors(unittest.TestCase):

    def test_low_weight_register_one_errors_included(self):
        """Regression test: increase_distance must constrain ALL weights
        1..d1 on the first register, not only weight d1. The [[4,2,2]] base
        has distance 2, so weight-2 logicals (e.g. XXII) are not detected by
        the original stabilizers and previously went unconstrained for
        d1 = 3, yielding 'distance 4' codes that were really distance 2."""

        from encoded.sat import increase_distance
        code = StabilizerCode.from_stim(
            [stim.PauliString("XXXX"), stim.PauliString("ZZZZ")]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, errs = increase_distance(code, 3, 1, 0, 1)
        errs_as_str = {str(e) for e in errs}
        self.assertIn(str(stim.PauliString("XX___")), errs_as_str)
        self.assertIn(str(stim.PauliString("X____")), errs_as_str)


class TestUnsatReturnsNone(unittest.TestCase):
    """Unsatisfiable instances must warn and return None rather than crash."""

    def test_single_stabilizer_unsat(self):
        # Nothing can anticommute with the identity error.
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = [stim.PauliString("__")]
        with self.assertWarns(UserWarning):
            result = solve_single_stabilizer(code, errs)
        self.assertIsNone(result)

    def test_multiple_stabilizers_unsat(self):
        # One added stabilizer cannot make all nine weight-one errors on
        # three qubits detectable.
        code = StabilizerCode.from_stim([stim.PauliString("ZZ")])
        errs = enumerate_errors(3, 1)
        with self.assertWarns(UserWarning):
            result = solve_multiple_stabilizers(code, errs, 1)
        self.assertIsNone(result)


class TestAssignFromModel(unittest.TestCase):

    def test_unassigned_variable_raises(self):
        """An incomplete model must raise rather than silently return."""

        var_string = VariableString(2, 0)
        with self.assertRaises(ValueError):
            var_string.assign_from_model([])

    def test_round_trip_through_model_ints(self):
        """Assigning from integer literals matching the atom names reproduces
        the intended Pauli string."""

        var_string = VariableString(2, 0)
        pstring = stim.PauliString("YZ")
        xs, zs = pstring.to_numpy()
        model = []
        for i, x_atom in enumerate(var_string.x_atoms):
            model.append(x_atom.name if xs[i] else -x_atom.name)
        for i, z_atom in enumerate(var_string.z_atoms):
            model.append(z_atom.name if zs[i] else -z_atom.name)
        self.assertEqual(var_string.assign_to_stim(model), pstring)

class TestDetectableBuilder(unittest.TestCase):

    def test_zzi_detect_iix(self):
        stabilizers = [stim.PauliString("ZZI")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IIX")
        sat, new_stabilizers, _, _ = solve_detectable_builder(code.to_stim(), [err], 1)
        self.assertTrue(sat)
        new_stabilizer = new_stabilizers[0]
        comm_tests = [new_stabilizer.commutes(stabilizer) for stabilizer in stabilizers]
        err_comm_test = not new_stabilizer.commutes(err)
        self.assertTrue(all(comm_tests + [err_comm_test]))

    def test_repetition_distance_four(self):
        """Solutions are not unique, so assert the properties any valid
        solution must have rather than an exact Pauli string: the extension
        is a mutually commuting set that detects every requested error."""

        stabilizers = [stim.PauliString("ZZI"), stim.PauliString("IZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("XXXI"), stim.PauliString("IIIX")]
        sat, new_stabilizers, _, _ = solve_detectable_builder(code.to_stim(), errs, 1)
        self.assertTrue(sat)
        all_stabilizers = [s + stim.PauliString("_") for s in stabilizers] + new_stabilizers
        for i, stab_i in enumerate(all_stabilizers):
            for stab_j in all_stabilizers[:i]:
                self.assertTrue(
                    stab_i.commutes(stab_j),
                    msg=f"{stab_j} and {stab_i} anticommute.",
                )
        for err in errs:
            self.assertTrue(
                any(not err.commutes(s) for s in all_stabilizers),
                msg=f"Error {err} not detected.",
            )

    def test_already_detected_errors_are_free(self):
        """Regression test: X_ and Y_ are already detected by ZZ, so only Z_
        needs a new stabilizer and the instance is satisfiable. Previously
        every error was forced onto the new stabilizers, which is impossible
        for all three Paulis on one qubit, giving a spurious UNSAT."""

        stabilizers = [stim.PauliString("ZZ")]
        errs = [stim.PauliString("X_"), stim.PauliString("Y_"), stim.PauliString("Z_")]
        sat, new_stabilizers, _, _ = solve_detectable_builder(stabilizers, errs, 1)
        self.assertTrue(sat)
        all_stabilizers = [s + stim.PauliString("_") for s in stabilizers] + new_stabilizers
        for err in errs:
            self.assertTrue(any(not err.commutes(s) for s in all_stabilizers))

    def test_zz_add_two(self):
        stabilizers = [stim.PauliString("ZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("Z_"), stim.PauliString("XX")]
        sat, new_stabilizers, _, _ = solve_detectable_builder(code.to_stim(), errs, 2)
        all_tests = []
        for err in errs:
            comm_tests = [not stab.commutes(err) for stab in new_stabilizers]
            all_tests.append(any(comm_tests))
        for new_stabilizer in new_stabilizers:
            for stabilizer in stabilizers:
                all_tests.append(new_stabilizer.commutes(stabilizer))
        self.assertTrue(all(all_tests))


class TestIncreaseCodeDistance(unittest.TestCase):

    def test_repetition(self):
        stabilizers = [stim.PauliString("ZZ_"), stim.PauliString("_ZZ")]
        d = 1
        m = 2
        sat, new_stabilizers, _, _ = increase_code_distance(stabilizers, d, m)
        self.assertTrue(sat)
        errs = enumerate_errors(4, 1)
        for stab1 in new_stabilizers:
            for stab2 in new_stabilizers:
                self.assertTrue(stab1.commutes(stab2))
        for err in errs:
            self.assertTrue(any([not stab.commutes(err) for stab in new_stabilizers]))

    def test_distance_actually_increases(self):
        # Regression: the extended code's true distance (min-weight nontrivial
        # logical, via code_distance) must be one more than the input, not just
        # detect the weight-exactly-d errors. The bug enumerated only weight-d
        # errors, which left weight < d errors on the new qubits undetected and
        # silently collapsed the distance back to 1.
        from encoded.code_distance import code_distance

        # bare Fermi-Hubbard code on 6 qubits, distance 1.
        stabs = [stim.PauliString("Z_Z_Z_"), stim.PauliString("_Z_Z_Z")]
        self.assertEqual(code_distance(stabs)[0], 1)

        # 1 -> 2
        sat, d1, _, _ = increase_code_distance(stabs, 1, 2)
        self.assertTrue(sat)
        d1 = [s if len(s) == 8 else s + stim.PauliString("_" * (8 - len(s))) for s in d1]
        self.assertEqual(code_distance(d1)[0], 2)

        # 2 -> 3 (the case the weight-exactly-d bug broke)
        sat, d2, _, _ = increase_code_distance(d1, 2, 4)
        self.assertTrue(sat)
        d2 = [s if len(s) == 12 else s + stim.PauliString("_" * (12 - len(s))) for s in d2]
        self.assertEqual(code_distance(d2)[0], 3)

    def test_extend_distance_lazy_mutate_qldpc(self):
        # The lazy extension reaches the target distance, and with mutation and a
        # weight cap it stays qLDPC. (The no-mutation path is exercised through
        # increase_code_distance above.)
        from encoded.code_distance import code_distance

        stabs = [stim.PauliString("Z_Z_Z_"), stim.PauliString("_Z_Z_Z")]  # FH, distance 1
        sat, code, _, _ = extend_distance_lazy(stabs, 2, 2, mutate=True, max_weight=4)
        self.assertTrue(sat)
        self.assertGreaterEqual(code_distance(code)[0], 2)
        self.assertTrue(all(s.weight <= 4 for s in code))

    def test_extend_distance_lazy_cut_budget(self):
        # max_cuts bounds the cut loop. Targeting distance 3 needs weight-2 cuts
        # beyond the weight-1 seed, so max_cuts=0 returns None (undetermined, not a
        # proof of infeasibility) rather than looping.
        stabs = [stim.PauliString("Z_Z_Z_"), stim.PauliString("_Z_Z_Z")]  # FH, distance 1
        sat, code, _, _ = extend_distance_lazy(stabs, 3, 2, mutate=True, seed_weight=1, max_cuts=0)
        self.assertIsNone(sat)
        self.assertEqual(code, [])


class TestDetectableMutate(unittest.TestCase):

    def test_zzi_detect_iix(self):
        # solve_detectable_mutate returns the full code (modified originals plus
        # additions); it must commute pairwise and detect the error.
        stabilizers = [stim.PauliString("ZZI")]
        code = StabilizerCode.from_stim(stabilizers)
        err = stim.PauliString("IIX")
        sat, new_code, _, _ = solve_detectable_mutate(code.to_stim(), [err], 1)
        self.assertTrue(sat)
        self.assertTrue(all(new_code[i].commutes(new_code[j])
                            for i in range(len(new_code)) for j in range(i)))
        self.assertTrue(any(not s.commutes(err) for s in new_code))

    def test_repetition_distance_four(self):
        """Solutions are not unique, so assert the properties any valid
        solution must have rather than an exact Pauli string: the extension
        is a mutually commuting set that detects every requested error."""

        stabilizers = [stim.PauliString("ZZI"), stim.PauliString("IZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("XXXI"), stim.PauliString("IIIX")]
        sat, new_stabilizers, _, _ = solve_detectable_mutate(code.to_stim(), errs, 1)
        self.assertTrue(sat)
        all_stabilizers = [s + stim.PauliString("_") for s in stabilizers] + new_stabilizers
        for i, stab_i in enumerate(all_stabilizers):
            for stab_j in all_stabilizers[:i]:
                self.assertTrue(
                    stab_i.commutes(stab_j),
                    msg=f"{stab_j} and {stab_i} anticommute.",
                )
        for err in errs:
            self.assertTrue(
                any(not err.commutes(s) for s in all_stabilizers),
                msg=f"Error {err} not detected.",
            )

    def test_already_detected_errors_are_free(self):
        """Regression test: X_ and Y_ are already detected by ZZ, so only Z_
        needs a new stabilizer and the instance is satisfiable. Previously
        every error was forced onto the new stabilizers, which is impossible
        for all three Paulis on one qubit, giving a spurious UNSAT."""

        stabilizers = [stim.PauliString("ZZ")]
        errs = [stim.PauliString("X_"), stim.PauliString("Y_"), stim.PauliString("Z_")]
        sat, new_stabilizers, _, _ = solve_detectable_mutate(stabilizers, errs, 1)
        self.assertTrue(sat)
        all_stabilizers = [s + stim.PauliString("_") for s in stabilizers] + new_stabilizers
        for err in errs:
            self.assertTrue(any(not err.commutes(s) for s in all_stabilizers))

    def test_zz_add_two(self):
        stabilizers = [stim.PauliString("ZZ")]
        code = StabilizerCode.from_stim(stabilizers)
        errs = [stim.PauliString("Z_"), stim.PauliString("XX")]
        sat, new_stabilizers, _, _ = solve_detectable_mutate(code.to_stim(), errs, 2)
        self.assertTrue(sat)
        all_tests = []
        for err in errs:
            comm_tests = [not stab.commutes(err) for stab in new_stabilizers]
            all_tests.append(any(comm_tests))
        for new_stabilizer in new_stabilizers:
            for stabilizer in stabilizers:
                all_tests.append(new_stabilizer.commutes(stabilizer))
        self.assertTrue(all(all_tests))


class TestSolveDetectableMutate(unittest.TestCase):
    """The mutation extension lets the original stabilizers take support on the
    new qubits, instead of being padded with identity."""

    def test_extends_fermi_hubbard_to_distance_3(self):
        # n=4 Fermi-Hubbard: extend the distance-2 code to detect all weight-2
        # errors (distance 3). The fixed-stabilizer builder is infeasible here
        # (verified separately); mutation makes it feasible, and the returned
        # code must commute pairwise and detect every passed error.
        fh = [stim.PauliString("IZIZ"), stim.PauliString("ZIZI")]
        _, new2, _, _ = solve_detectable_builder(fh, enumerate_errors(6, 1), 2)
        code2 = [s + stim.PauliString("__") for s in fh] + new2   # 6-qubit distance-2 code
        errors = enumerate_errors(10, 2)
        sat, code, _, _ = solve_detectable_mutate(code2, errors, 4)
        self.assertTrue(sat)
        self.assertEqual(len(code[0]), 10)
        self.assertTrue(all(code[i].commutes(code[j])
                            for i in range(len(code)) for j in range(i)))
        self.assertTrue(all(any(not e.commutes(s) for s in code) for e in errors))

    def test_max_weight_keeps_extension_qldpc(self):
        # Grow a weight-3 qLDPC [[8,2,2]] code to distance 3 with max_weight=4:
        # every stabilizer of the grown code (mutated originals and additions)
        # must stay within the cap, and the code must be valid. The bound runs
        # over fixed and variable Pauli components alike, which is the case the
        # plain weight bound (all-variable strings) does not exercise.
        sat, stabs, _, _ = discover_code(8, 2, 2, max_weight=3)
        self.assertTrue(sat)
        errors = sum((enumerate_errors(10, w) for w in (1, 2)), [])
        sat, code, _, _ = solve_detectable_mutate(stabs, errors, 2, max_weight=4)
        self.assertTrue(sat)
        self.assertTrue(all(s.weight <= 4 for s in code),
                        msg=f"weights {[s.weight for s in code]}")
        self.assertTrue(all(code[i].commutes(code[j])
                            for i in range(len(code)) for j in range(i)))
        self.assertTrue(all(any(not e.commutes(s) for s in code) for e in errors))


class TestCSS(unittest.TestCase):

    def test_steane(self):
        stabilizers = [stim.PauliString("ZZZZ")]
        n = 7
        errs = sum([enumerate_errors(n, w) for w in range(1, 3)], start=[])
        m = 3
        k = 1
        k1 = 4
        sat, new_stabilizers, *_ = solve_css(
            stabilizers, errs, m, k, k1,
            solver_name="glucose3"
        )
        self.assertTrue(sat)
        all_stabilizers = stabilizers + new_stabilizers
        for err in errs:
            self.assertTrue(any([not err.commutes(stab) for stab in all_stabilizers]))
        for stab1 in all_stabilizers:
            for stab2 in all_stabilizers:
                self.assertTrue(stab1.commutes(stab2))

    def test_any_split_finds_steane(self):
        # solve_css_any_split sweeps the rank split so k1 need not be given. From
        # the three Hamming Z-checks (no added qubits, m=0) it should build the
        # full Steane code, with every weight-<=2 error detected.
        z_checks = [stim.PauliString("___ZZZZ"), stim.PauliString("_ZZ__ZZ"),
                    stim.PauliString("Z_Z_Z_Z")]
        errs = sum([enumerate_errors(7, w) for w in range(1, 3)], start=[])
        sat, new_stabilizers, k1 = solve_css_any_split(z_checks, errs, m=0, k=1)
        self.assertTrue(sat)
        self.assertIsNotNone(k1)
        all_stabilizers = z_checks + new_stabilizers
        for stab1 in all_stabilizers:
            for stab2 in all_stabilizers:
                self.assertTrue(stab1.commutes(stab2))
        for err in errs:
            self.assertTrue(any(not err.commutes(stab) for stab in all_stabilizers))


class TestDiscoverLogicals(unittest.TestCase):

    def test_513(self):
        n = 5
        k = 1
        d = 3
        sat, stabilizers, xls, zls, *_ = discover_code_logicals(n,k,d)

        self.assertTrue(sat)

        for stab1 in stabilizers:
            for stab2 in stabilizers:
                self.assertTrue(stab1.commutes(stab2))

        for stab in stabilizers:
            for logical in xls + zls:
                self.assertTrue(stab.commutes(logical))

        for zl1 in zls:
            for zl2 in zls:
                self.assertTrue(zl1.commutes(zl2))

        for xl1 in xls:
            for xl2 in xls:
                self.assertTrue(xl1.commutes(xl2))

        for zl in zls:
            for xl in xls:
                self.assertFalse(zl.commutes(xl))


if __name__ == "__main__":
    unittest.main()
