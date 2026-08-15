from typing import Self
from warnings import warn
from time import perf_counter_ns
from itertools import combinations, product
import numpy as np
import stim
from pysat.formula import Atom, Formula, And, Or, XOr, Neg, PYSAT_TRUE, PYSAT_FALSE, WCNF, IDPool
from pysat.solvers import Glucose3, Solver
from pysat.examples.rc2 import RC2, RC2Stratified
from encoded.stabilizer_code import StabilizerCode
from encoded.code_distance import code_distance

class VariableString:
    """A representation of a Pauli string with unknowns.
    Attributes:
    n - The number of qubits.
    idx - The index of this string in the set, e.g. 0 for the first Pauli string we are solving for."""

    def __init__(self, n: int, idx: int, x_atoms: list[Atom] | None=None, z_atoms: list[Atom] | None=None):

        assert idx >= 0
        if x_atoms is None:
            assert z_atoms is None, "If x atoms are not passed, then z atoms cannot be either."

        self._n = n
        self._idx = idx
        if x_atoms is None:
            self._x_atoms = []
            self._z_atoms = []
            for i in range(n):
                self._x_atoms.append(Atom(f"x_{idx}_{i}"))
                self._z_atoms.append(Atom(f"z_{idx}_{i}"))
        else:
            self._x_atoms = x_atoms
            self._z_atoms = z_atoms
        for atom in self._x_atoms + self._z_atoms:
            atom.clausify()

    @staticmethod
    def from_stim(pstring: stim.PauliString, n: int, idx: int, fill_id: bool=False) -> "VariableString":
        """Initialize a variable string from a Pauli string. If n is greater than the
        size of the string that is passed, then the support on the remaining qubits will be variable.

        Arguments:
        pstring - stim string to fill from.
        n - total qubits.
        idx - Index to add to Atom names.
        fill_id - If True and n > |pstring|, then set all unspecified qubits
        at the end to be identity. Otherwise, make them variables (the default behavior)."""

        assert n >= len(pstring), f"More qubits on passed stim string ({len(pstring)}) than value of n ({n})."

        x_atoms = []
        z_atoms = []
        # First fill in the existing Paulis.
        for i, p in enumerate(pstring):
            if p == 1:
                x_atoms.append(PYSAT_TRUE)
                z_atoms.append(PYSAT_FALSE)
            elif p == 2:
                x_atoms.append(PYSAT_TRUE)
                z_atoms.append(PYSAT_TRUE)
            elif p == 3:
                x_atoms.append(PYSAT_FALSE)
                z_atoms.append(PYSAT_TRUE)
            else:
                x_atoms.append(PYSAT_FALSE)
                z_atoms.append(PYSAT_FALSE)
        # Now do the variables.
        m = len(pstring)
        for i in range(n - m):
            if not fill_id:
                x_atoms.append(Atom(f"x_{idx}_{i + n}"))
                z_atoms.append(Atom(f"z_{idx}_{i + n}"))
            else:
                x_atoms.append(PYSAT_FALSE)
                z_atoms.append(PYSAT_FALSE)
        return VariableString(n, idx, x_atoms, z_atoms)

    @property
    def n(self):
        return self._n

    @property
    def x_atoms(self):
        return self._x_atoms

    @property
    def z_atoms(self):
        return self._z_atoms

    @property
    def x_names(self):
        """Names assigned to x_atoms by pysat."""

        return [x_atom.name for x_atom in self._x_atoms]

    @property
    def z_names(self):
        """Names assigned to z_atoms by pysat."""

        return [z_atom.name for z_atom in self._z_atoms]

    @property
    def atoms(self):
        return (self._x_atoms, self._z_atoms)

    def assign_from_model(self, model: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Given a satisfying assignment from pysat, get the x and z components of the string
        as binary arrays. e.g. if the variable string has atoms with names ([1, 2, 3], [4, 5, 6])
        and the assignment is [-1, 2, 3, -4, -5, -6, 10, -11], then return ([False, True, True], [False, False, False])."""

        x_names = [x_atom.name for x_atom in self._x_atoms]
        z_names = [z_atom.name for z_atom in self._z_atoms]
        x_bools = [None] * len(x_names)
        z_bools = [None] * len(z_names)

        # If we partially initialized from a stim PauliString,
        # then some qubits are already assigned.
        x_atoms, z_atoms = self.atoms
        for i, x_atom in enumerate(x_atoms):
            if x_atom == PYSAT_TRUE:
                x_bools[i] = True
            if x_atom == PYSAT_FALSE:
                x_bools[i] = False
        for i, z_atom in enumerate(z_atoms):
            if z_atom == PYSAT_TRUE:
                z_bools[i] = True
            if z_atom == PYSAT_FALSE:
                z_bools[i] = False

        for assignment in model:
            if -assignment in x_names:
                i = x_names.index(-assignment)
                x_bools[i] = False
            if assignment in x_names:
                i = x_names.index(assignment)
                x_bools[i] = True
            if -assignment in z_names:
                i = z_names.index(-assignment)
                z_bools[i] = False
            if assignment in z_names:
                i = z_names.index(assignment)
                z_bools[i] = True
        for i, x_bool in enumerate(x_bools):
            if x_bool is None:
                raise ValueError(f"Value at position {i} of x_bools is None.")
        for i, z_bool in enumerate(z_bools):
            if z_bool is None:
                raise ValueError(f"Value at position {i} of z_bools is None.")
        return (np.array(x_bools), np.array(z_bools))

    def assign_to_stim(self, model: list[int]) -> stim.PauliString:
        xs, zs = self.assign_from_model(model)
        return stim.PauliString.from_numpy(xs=xs, zs=zs)

    def assignment_from_stim(self, pstring: stim.PauliString) -> list[int]:
        """Given a stim.PauliString, return an assignment of the variables."""

        assert len(pstring) == self.n
        xs, zs = pstring.to_numpy()
        assignment = []
        for i, x in enumerate(xs):
            if x:
                assignment.append(self._x_atoms[i])
            else:
                assignment.append(Neg(self._x_atoms[i]))
        for i, z in enumerate(zs):
            if z:
                assignment.append(self._z_atoms[i])
            else:
                assignment.append(Neg(self._z_atoms[i]))
        return assignment

    def non_weight_zero_constraint(self):
        """Build a formula that asserts that this string cannot be the identity."""

        return Or(*self._x_atoms, *self._z_atoms)

    def new_qubit_constraint(self, inds: list[int]):
        """Build a formula that ensures that at least one of some subset of qubits
        has support in the Pauli string."""

        x_atoms = [self._x_atoms[i] for i in inds]
        z_atoms = [self._z_atoms[i] for i in inds]
        return Or(*x_atoms, *z_atoms)

    # TODO Generalize this to include the case where one string is in a numpy array.
    def inner(self, other: Self) -> Formula:
        """Formula for the symplectic inner product with another variable Pauli string."""

        assert self.n == other.n

        subformulas = []
        for i in range(self.n):
            subformulas.append(XOr(And(self.x_atoms[i], other.z_atoms[i]), And(self.z_atoms[i], other.x_atoms[i])))
        return XOr(*subformulas)


def group_memebership_formula(
    code: StabilizerCode | None, var_strings: list[VariableString], pstring: stim.PauliString,
    idx: int
) -> tuple[Formula, list[Atom]]:
    """Given an optional code and some optional variable strings that together define a subgroup,
    test if some Pauli string is in the group. This is done by adding some slack variables d1,..., dm
    and testing if there is a set of di values s.t. q = d1 u1 + ... + dm um, where
    q is the supplied Pauli string and u1,..., um are generators of the subgroup.

    Arguments:
    code - The existing stabilizers. If None, only variable strings are used.
    var_strings - Variable strings.
    pstring - The string we are testing the group membership of.
    idx - An integer index to add to the atoms of the slack variables. Used to distinguish multiple
    versions of this formula that get put into a larger formula."""

    if code is not None:
        n = code.n
        for var_string in var_strings:
            assert var_string.n == n
    else:
        n = max([var_string.n for var_string in var_strings])
    assert len(pstring) <= n

    m = len(var_strings)
    if code is not None:
        code_rows = [code_string.to_numpy() for code_string in code.to_stim()]
    else:
        code_rows = []
    ds = [Atom(f"d_{i}_{idx}") for i in range(m + len(code_rows))]

    # Components of the tested string, padded with identity at the end.
    ps_xs, ps_zs = pstring.to_numpy()
    pad = np.zeros(n - len(pstring), dtype=bool)
    ps_comps = (np.concatenate((ps_xs, pad)), np.concatenate((ps_zs, pad)))

    # For each qubit and each x/z component, assert
    # XOR_j (d_j AND u_j) == p, where u_j are the generator components and
    # p the component of the tested string. Constants are folded here rather
    # than left for pysat to simplify: a fixed generator component contributes
    # the slack literal d_j when 1 and nothing when 0.
    subformulas = []
    for i in range(n): # Loop over qubits.
        for comp in range(2): # 0 -> x components, 1 -> z components.
            terms = []
            for j, var_string in enumerate(var_strings):
                atom = var_string.atoms[comp][i]
                if atom is PYSAT_FALSE:
                    continue
                elif atom is PYSAT_TRUE:
                    terms.append(ds[j])
                else:
                    terms.append(And(ds[j], atom))
            for j, row in enumerate(code_rows):
                if row[comp][i]:
                    terms.append(ds[m + j])
            target = bool(ps_comps[comp][i])
            if not terms:
                if target:
                    # The tested component is 1 but no generator can supply it.
                    subformulas.append(PYSAT_FALSE)
                continue
            parity = XOr(*terms) if len(terms) > 1 else terms[0]
            subformulas.append(parity if target else Neg(parity))
    if not subformulas:
        return PYSAT_TRUE, ds
    return And(*subformulas), ds


def fixed_to_variable_commutation_constraint(row: np.ndarray, var_string: VariableString, commutes: bool) -> Formula:
    """Given a Pauli string as a row of a check matrix and a variable string,
    build a formula that tests wether the variable string would (anti-)commute with the
    fixed row."""

    n = row.size // 2
    xs, zs = row[:n], row[n:]
    x_vars, z_vars = var_string.atoms
    # If we have a row [rx, rz] and a variable string [x, z],
    # the contraints become (x_i1 ^ ... ^ x_iq) ^ (z_j1 ^ ... ^ z_js),
    # where i1, ..., iq are the indices for which rz[i] = 1
    # and j1, ..., js are the indices for which rx[j] = 1.
    # The variable string may hold PYSAT_TRUE/PYSAT_FALSE constants (when it
    # was partially built from a fixed Pauli string). Fold those into a
    # constant parity here: pysat cannot clausify constants inside an XOr.
    literals = []
    constant_parity = False
    for var in [z_vars[i] for i in range(n) if xs[i]] + [x_vars[i] for i in range(n) if zs[i]]:
        if var is PYSAT_TRUE:
            constant_parity = not constant_parity
        elif var is PYSAT_FALSE:
            continue
        else:
            literals.append(var)
    # The string anticommutes with the row iff XOR(literals) != constant_parity.
    # So the formula must assert XOR(literals) == constant_parity for
    # commutation and XOR(literals) == NOT constant_parity otherwise.
    target = constant_parity == commutes
    if len(literals) == 0:
        # XOR of nothing is False.
        return PYSAT_FALSE if target else PYSAT_TRUE
    elif len(literals) == 1:
        return literals[0] if target else Neg(literals[0])
    else:
        parity = XOr(*literals)
        return parity if target else Neg(parity)


class CommutationConstraint:
    """A constraints that says the new stabilizers should (anti-)commute with some set of Pauli strings."""

    def __init__(self, strings: StabilizerCode, commutes: bool=True, all_commute: bool=True):
        self._strings = strings
        self._commutes = commutes
        self._all_commute = all_commute

    @property
    def n(self):
        return self._strings.n

    def to_formula(self, var_string: VariableString) -> Formula:
        """Convert this constraint to a pysat Formula."""

        assert self.n == var_string.n

        subformulas = []
        for row in self._strings.check_matrix:
            subformulas.append(fixed_to_variable_commutation_constraint(row, var_string, self._commutes))
        if self._all_commute:
            return And(*subformulas)
        else:
            return Or(*subformulas)


class ErrorConstraint:
    """This constraint says that at least one the variable strings should anticommute with the
    given error. There should be one of these contraints per error we wish to correct."""

    def __init__(self, err: stim.PauliString, code: StabilizerCode | None=None):
        self._err = err
        self._code = code
        if self._code is not None:
            self._code_anticommutators = [not err.commutes(stabilizer) for stabilizer in self._code.to_stim()]
        else:
            self._code_anticommutators = None

    def to_formula(self, var_strings: list[VariableString]) -> Formula:
        xs, zs = self._err.to_numpy()
        row = np.hstack((xs, zs))
        subformulas = []
        for var_string in var_strings:
            subformulas.append(fixed_to_variable_commutation_constraint(row, var_string, False))
        if self._code is None:
            return Or(*subformulas)
        else:
            anticommutator_atoms = []
            for bool in self._code_anticommutators:
                if bool:
                    anticommutator_atoms.append(PYSAT_TRUE)
                else:
                    anticommutator_atoms.append(PYSAT_FALSE)
            return Or(*anticommutator_atoms, *subformulas)


class VarStringsCommuteConstraint:

    def __init__(self, var_strings: list[VariableString]):
        self._var_strings = var_strings

    def to_formula(self):
        if len(self._var_strings) <= 1:
            return PYSAT_TRUE
        else:
            subformulas = []
            for i in range(len(self._var_strings)):
                for j in range(i):
                    subformulas.append(self._var_strings[i].inner(self._var_strings[j]))
        # Every pair must commute, i.e. every symplectic inner product must be
        # zero. Note that Neg(And(...)) would only say that at least one pair
        # commutes, which previously allowed solutions whose "stabilizers"
        # anticommute with each other for three or more variable strings.
        return And(*[Neg(subformula) for subformula in subformulas])


class _CnfBuilder:
    """Accumulates CNF clauses over integer literals.

    The solver entry points encode their constraints with this builder instead
    of the pysat Formula classes: profiling showed that Formula construction
    and clausification (object interning, repr-based hashing) take an order of
    magnitude longer than the actual SAT solve."""

    def __init__(self):
        self.clauses = []
        self.num_vars = 0

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def add(self, clause: list[int]):
        self.clauses.append(clause)

    def add_unsat(self):
        """Make the formula unsatisfiable."""

        v = self.new_var()
        self.add([v])
        self.add([-v])

    def and_lit(self, a: int, b: int) -> int:
        """Fresh literal t with t <-> (a AND b)."""

        t = self.new_var()
        self.add([-t, a])
        self.add([-t, b])
        self.add([t, -a, -b])
        return t

    def neg_literal(self, a: int | bool):
        """Ensure this literal is False."""

        if not isinstance(a, bool):
            self.add([-a])
        else:
            if a:
                raise ValueError(f"Passed {a} to neg_literal.")

    def xor_lit(self, literals: list[int]) -> int:
        """Literal equivalent to XOR of the given literals (len >= 1),
        built as a chain of Tseitin-encoded two-input XORs."""

        current = literals[0]
        for lit in literals[1:]:
            out = self.new_var()
            self.add([-current, -lit, -out])
            self.add([current, lit, -out])
            self.add([current, -lit, out])
            self.add([-current, lit, out])
            current = out
        return current

    def assert_parity(self, literals: list[int], constant: bool, target: bool):
        """Assert XOR(literals) XOR constant == target."""

        want = constant != target
        if not literals:
            if want:
                self.add_unsat()
            return
        out = self.xor_lit(literals)
        self.add([out] if want else [-out])

    def parity_lit(self, literals: list[int], constant: bool):
        """Literal equivalent to XOR(literals) XOR constant, or
        (None, constant) when there are no literals."""

        if not literals:
            return None, constant
        out = self.xor_lit(literals)
        return (out if not constant else -out), None

    def assert_lex_le(self, us: list[int], vs: list[int]):
        """Assert the bit vector us is lexicographically <= vs.

        Sound symmetry breaking for interchangeable rows or columns: it removes
        permuted duplicate solutions without removing all of them, so it cannot
        change satisfiability."""

        eq_prev = None
        for u, v in zip(us, vs):
            if eq_prev is None:
                self.add([-u, v])
            else:
                self.add([-eq_prev, -u, v])
            eq = self.new_var()
            self.add([-eq, -u, v])
            self.add([-eq, u, -v])
            if eq_prev is None:
                self.add([eq, -u, -v])
                self.add([eq, u, v])
            else:
                self.add([-eq, eq_prev])
                self.add([eq, -eq_prev, -u, -v])
                self.add([eq, -eq_prev, u, v])
            eq_prev = eq


class _CnfVarString:
    """A Pauli string with unknowns for the direct CNF encoding. Each x/z
    component per qubit is either a fixed bool or an integer CNF variable."""

    def __init__(self, xs: list, zs: list):
        self.xs = xs
        self.zs = zs
        self.n = len(xs)

    @staticmethod
    def fresh(n: int, builder: _CnfBuilder) -> "_CnfVarString":
        return _CnfVarString(
            [builder.new_var() for _ in range(n)],
            [builder.new_var() for _ in range(n)],
        )

    @staticmethod
    def from_stim(pstring: stim.PauliString, n: int, builder: _CnfBuilder) -> "_CnfVarString":
        """Fixed components from pstring; variables on the remaining qubits."""

        ps_xs, ps_zs = pstring.to_numpy()
        xs = [bool(v) for v in ps_xs] + [builder.new_var() for _ in range(n - len(pstring))]
        zs = [bool(v) for v in ps_zs] + [builder.new_var() for _ in range(n - len(pstring))]
        return _CnfVarString(xs, zs)

    def comp(self, comp: int) -> list:
        return self.xs if comp == 0 else self.zs

    def variable_lits(self) -> list[int]:
        return [v for v in self.xs + self.zs if not isinstance(v, bool)]

    def to_stim(self, positives: set) -> stim.PauliString:
        xs = [v if isinstance(v, bool) else v in positives for v in self.xs]
        zs = [v if isinstance(v, bool) else v in positives for v in self.zs]
        return stim.PauliString.from_numpy(
            xs=np.array(xs, dtype=bool), zs=np.array(zs, dtype=bool)
        )


def _anticommute_terms(row_xs: np.ndarray, row_zs: np.ndarray, cvs: _CnfVarString):
    """Literals and constant parity of the symplectic product between a fixed
    row (which may be shorter than the variable string; missing qubits are
    identity) and a CNF variable string."""

    literals = []
    constant = False
    for q in range(len(row_xs)):
        if row_xs[q]:
            v = cvs.zs[q]
            if v is True:
                constant = not constant
            elif v is not False:
                literals.append(v)
        if row_zs[q]:
            v = cvs.xs[q]
            if v is True:
                constant = not constant
            elif v is not False:
                literals.append(v)
    return literals, constant


def _symplectic_terms(builder: _CnfBuilder, cvs1: _CnfVarString, cvs2: _CnfVarString):
    """Literals and constant parity of the symplectic product between two
    CNF variable strings."""

    literals = []
    constant = False
    for q in range(cvs1.n):
        for a, c in ((cvs1.xs[q], cvs2.zs[q]), (cvs1.zs[q], cvs2.xs[q])):
            if a is False or c is False:
                continue
            elif a is True and c is True:
                constant = not constant
            elif a is True:
                literals.append(c)
            elif c is True:
                literals.append(a)
            else:
                literals.append(builder.and_lit(a, c))
    return literals, constant


def _group_membership_clauses(
    builder: _CnfBuilder, selector: int, cnf_var_strings: list[_CnfVarString],
    code_rows: list, err_xs: np.ndarray, err_zs: np.ndarray, n: int
):
    """Clauses asserting that selector implies the error is in the group
    generated by the variable strings and the fixed code rows, via slack
    variables d_j as in group_memebership_formula. Definitional clauses for
    the slack products are unconditional; only the parity assertions are
    gated on the selector."""

    m = len(cnf_var_strings)
    ds = [builder.new_var() for _ in range(m + len(code_rows))]
    for q in range(n):
        for comp in range(2):
            terms = []
            for j, cvs in enumerate(cnf_var_strings):
                bit = cvs.comp(comp)[q]
                if bit is False:
                    continue
                elif bit is True:
                    terms.append(ds[j])
                else:
                    terms.append(builder.and_lit(ds[j], bit))
            for j, row in enumerate(code_rows):
                if row[comp][q]:
                    terms.append(ds[m + j])
            err_comp = err_xs if comp == 0 else err_zs
            target = bool(err_comp[q]) if q < len(err_comp) else False
            if not terms:
                if target:
                    # No generator can supply this component: the error is
                    # not in the group, so the selector cannot be chosen.
                    builder.add([-selector])
                continue
            out = builder.xor_lit(terms)
            builder.add([-selector, out] if target else [-selector, -out])


def _detect_or_trivial_clause(
    builder: _CnfBuilder, cnf_var_strings: list[_CnfVarString], code_rows: list,
    err: stim.PauliString, n_prime: int
) -> list[int]:
    """Clause that is satisfied iff the error anticommutes with some variable
    string or lies in the group generated by the variable strings and the
    fixed code rows (whose definitional clauses are added to the builder)."""

    err_xs, err_zs = err.to_numpy()
    or_clause = []
    for cvs in cnf_var_strings:
        literals, constant = _anticommute_terms(err_xs, err_zs, cvs)
        lit, _ = builder.parity_lit(literals, constant)
        if lit is not None:
            or_clause.append(lit)
    selector = builder.new_var()
    _group_membership_clauses(
        builder, selector, cnf_var_strings, code_rows, err_xs, err_zs, n_prime
    )
    or_clause.append(selector)
    return or_clause


def solve_detectable_builder(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString], m: int,
    solver_name: str = "cadical300"
) -> tuple[bool, list[stim.PauliString], int, int]:
    """Solve to make errors detectable with the optimized code. Errors that
    the original stabilizers already detect are satisfied for free and are
    skipped; the remaining errors must each anticommute with one of the new
    stabilizers (strict detection - no group-membership escape, so an error
    equal to a stabilizer makes the instance unsatisfiable).

    Arguments:
    stabilizers - The original stabilizers of the code.
    errors - The errors that should be detectable.
    m - The number of qubits to add.
    solver_name - The name of the solver to use.

    Returns:
    sat - Whether a solution was found.
    new_stabilizers - The stabilizers that are added to the code.
    num_vars - The number of variables in the problem.
    num_clauses - The number of clauses in the problem."""

    n = max([len(stab) for stab in stabilizers])
    n_prime = n + m
    old_rows = [(stab + stim.PauliString("_" * m)).to_numpy() for stab in stabilizers]
    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    for cvs in strings:
        for row_xs, row_zs in old_rows:
            lits, const = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(lits, const, False)
        builder.add([v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])])
    for i in range(m):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for err in errors:
        # Already detected by the original code: satisfied for free.
        if any(not err.commutes(stab) for stab in stabilizers):
            continue
        err_xs, err_zs = err.to_numpy()
        or_clause = []
        for cvs in strings:
            lits, const = _anticommute_terms(err_xs, err_zs, cvs)
            lit, _ = builder.parity_lit(lits, const)
            if lit is not None:
                or_clause.append(lit)
        builder.add(or_clause)
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        new = [cvs.to_stim(positives) for cvs in strings]
        allst = [s + stim.PauliString("_" * m) for s in stabilizers] + new
        assert all(allst[i].commutes(allst[j]) for i in range(len(allst)) for j in range(i))
        assert all(any(not e.commutes(s) for s in allst) for e in errors)
        return sat, new, num_vars, num_clauses
    else:
        return sat, [], num_vars, num_clauses


def get_clauses_detectable(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString], m: int
) -> list[list[int]]:
    """Get the claues for the problem in solve_detectable_builder.

    Arguments:
    stabilizers - The original stabilizers of the code.
    errors - The errors that should be detectable.
    m - The number of qubits to add.
    solver_name - The name of the solver to use.

    Returns:
    sat - Whether a solution was found.
    new_stabilizers - The stabilizers that are added to the code.
    num_vars - The number of variables in the problem.
    num_clauses - The number of clauses in the problem."""

    n = max([len(stab) for stab in stabilizers])
    n_prime = n + m
    old_rows = [(stab + stim.PauliString("_" * m)).to_numpy() for stab in stabilizers]
    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    for cvs in strings:
        for row_xs, row_zs in old_rows:
            lits, const = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(lits, const, False)
        builder.add([v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])])
    for i in range(m):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for err in errors:
        # Already detected by the original code: satisfied for free.
        if any(not err.commutes(stab) for stab in stabilizers):
            continue
        err_xs, err_zs = err.to_numpy()
        or_clause = []
        for cvs in strings:
            lits, const = _anticommute_terms(err_xs, err_zs, cvs)
            lit, _ = builder.parity_lit(lits, const)
            if lit is not None:
                or_clause.append(lit)
        builder.add(or_clause)
    return builder.clauses


def solve_detectable_mutate(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString], m: int,
    solver_name: str = "cadical300", max_weight: int | None = None
) -> tuple[bool, list[stim.PauliString], int, int]:
    """Solve to make errors detectable with the optimized code. Errors that
    the original stabilizers already detect are satisfied for free and are
    skipped; the remaining errors must each anticommute with one of the new
    stabilizers (strict detection - no group-membership escape, so an error
    equal to a stabilizer makes the instance unsatisfiable). This is like
    solve_detectable_builder, but the original stabilizers do not have to be identity
    on the new qubits.

    Arguments:
    stabilizers - The original stabilizers of the code.
    errors - The errors that should be detectable.
    m - The number of qubits to add.
    solver_name - The name of the solver to use.
    max_weight - If set, every stabilizer of the extended code (the mutated
        originals and the additions) acts on at most this many qubits, keeping
        the grown code qLDPC. Mutation can give an original new support, so this
        usually has to be at least the original check weight plus some headroom.

    Returns:
    sat - Whether a solution was found.
    code - The full new code: the originals (fixed on their qubits, possibly
        modified on the new ones) together with the m added stabilizers, all on
        n+m qubits. (Unlike solve_detectable_builder, the originals may change,
        so the whole code is returned rather than only the additions.)
    num_vars - The number of variables in the problem.
    num_clauses - The number of clauses in the problem."""

    n = max([len(stab) for stab in stabilizers])
    n_prime = n + m
    builder = _CnfBuilder()
    # The originals keep their fixed support on the first n qubits but are free
    # on the m new ones (this is the "mutation"); the additions are fully free.
    old_strings = [_CnfVarString.from_stim(stab, n_prime, builder) for stab in stabilizers]
    new_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    strings = old_strings + new_strings
    # Each added stabilizer must touch the new qubits (otherwise it lives on the
    # original n and adds nothing).
    for cvs in new_strings:
        builder.add([v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])])
    # Optional qLDPC bound: cap the weight of every stabilizer in the grown code.
    if max_weight is not None:
        for cvs in strings:
            _bound_string_weight(builder, cvs, n_prime, max_weight)
    # Every pair of stabilizers must commute.
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    # Each error must anticommute with some stabilizer. An error is free only
    # when a stabilizer *definitely* anticommutes it regardless of the variable
    # assignment (a constant-odd parity, e.g. the fixed part of a mutated
    # original on an original-qubit error). We cannot use the input stabilizers
    # to decide this, since mutating an original on the new qubits can flip its
    # commutation with an error that has new-qubit support.
    for err in errors:
        err_xs, err_zs = err.to_numpy()
        or_clause = []
        detected = False
        for cvs in strings:
            lits, const = _anticommute_terms(err_xs, err_zs, cvs)
            lit, parity = builder.parity_lit(lits, const)
            if lit is not None:
                or_clause.append(lit)
            elif parity:                 # constant odd: this stabilizer always detects it
                detected = True
                break
        if not detected:
            builder.add(or_clause)
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        code = [cvs.to_stim(positives) for cvs in strings]
        assert all(code[i].commutes(code[j]) for i in range(len(code)) for j in range(i))
        assert all(any(not e.commutes(s) for s in code) for e in errors)
        return sat, code, num_vars, num_clauses
    else:
        return sat, [], num_vars, num_clauses


def _min_weight_commuting(stabilizers: list[stim.PauliString], n: int) -> tuple[int, stim.PauliString]:
    """Minimum-weight nonzero Pauli that commutes with every given stabilizer.

    For the lazy code search: any such Pauli of weight below d is an undetected
    error the current candidate code must be forced to rule out. Solved as a
    small MaxSAT over the 2n symplectic variables, with no dependence on the
    number of errors, so it does not reintroduce the eager enumeration."""

    pool = IDPool()
    xs = [pool.id() for _ in range(n)]
    zs = [pool.id() for _ in range(n)]
    wcnf = WCNF()

    def commute_zero(literals: list[int]):
        # Assert XOR(literals) == 0 (the symplectic product is even) via a
        # Tseitin chain of fresh equivalence variables.
        if not literals:
            return
        acc = literals[0]
        for lit in literals[1:]:
            out = pool.id()
            wcnf.append([-out, -acc, -lit])
            wcnf.append([-out, acc, lit])
            wcnf.append([out, -acc, lit])
            wcnf.append([out, acc, -lit])
            acc = out
        wcnf.append([-acc])

    for stab in stabilizers:
        sx, sz = stab.to_numpy()
        literals = [xs[i] for i in range(n) if sz[i]] + [zs[i] for i in range(n) if sx[i]]
        commute_zero(literals)
    active = [pool.id() for _ in range(n)]
    for i in range(n):
        wcnf.append([-xs[i], active[i]])
        wcnf.append([-zs[i], active[i]])
        wcnf.append([xs[i], zs[i], -active[i]])
        wcnf.append([-active[i]], weight=1)
    wcnf.append([active[i] for i in range(n)])  # forbid the all-identity Pauli
    with RC2(wcnf) as rc2:
        model = rc2.compute()
    positives = set(lit for lit in model if lit > 0)
    weight = sum(1 for i in range(n) if active[i] in positives)
    codes = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
    mask = [codes[(1 if xs[i] in positives else 0, 1 if zs[i] in positives else 0)] for i in range(n)]
    return weight, stim.PauliString(mask)


def _add_anticommute_clause(builder: "_CnfBuilder", strings: list, err: stim.PauliString) -> list[int]:
    """Add the clause forcing some generator to anticommute with err. Returns
    the clause literals (also appended to the builder)."""
    err_xs, err_zs = err.to_numpy()
    or_clause = []
    for cvs in strings:
        lits, const = _anticommute_terms(err_xs, err_zs, cvs)
        lit, _ = builder.parity_lit(lits, const)
        if lit is not None:
            or_clause.append(lit)
    builder.add(or_clause)
    return or_clause


def _detection_clause(builder: "_CnfBuilder", strings: list, err: stim.PauliString):
    """Clause forcing some string to anticommute with (detect) err, or None if a
    fixed component of some string already detects it unconditionally."""
    err_xs, err_zs = err.to_numpy()
    or_clause = []
    for cvs in strings:
        lits, const = _anticommute_terms(err_xs, err_zs, cvs)
        lit, parity = builder.parity_lit(lits, const)
        if lit is not None:
            or_clause.append(lit)
        elif parity:
            return None
    return or_clause


def extend_distance_lazy(
    stabilizers: list[stim.PauliString], d: int, m: int, max_weight: int | None = None,
    mutate: bool = False, seed_weight: int = 1, solver_name: str = "cadical300",
    max_cuts: int | None = None,
) -> tuple[bool | None, list[stim.PauliString], int, int]:
    """Extend a code to distance d by adding m qubits, generating the error
    constraints lazily instead of enumerating all of them up front.

    The grown code must detect every error of weight below d, so its distance is at
    least d. Errors up to seed_weight are added eagerly; the rest are cut on demand:
    solve, find the lowest-weight undetected logical with code_distance, forbid it,
    repeat. This avoids materializing the sum_w C(n,w) 3^w error clauses the eager
    path builds, the memory bottleneck for large n or d. The oracle is the true code
    distance (a min-weight logical), so it works on seeds that already have
    low-weight stabilizers, where the min-weight commuting Pauli would just be one of
    those checks.

    mutate=False keeps the originals fixed (a Grassl extension); mutate=True lets
    them change on the new qubits. max_weight caps every check weight (qLDPC).

    The cut loop is unbounded by default and can run for a long time on hard
    instances; max_cuts caps the number of cutting-plane rounds. Returns
    (sat, full_code, num_vars, num_clauses): sat is True with the code on success,
    False if the constraints are unsatisfiable, and None if the cut budget was
    exhausted without deciding (the instance is still open, not proven infeasible)."""
    n = max(len(stab) for stab in stabilizers)
    n_prime = n + m
    pad = stim.PauliString("_" * m)
    builder = _CnfBuilder()
    old_strings = [_CnfVarString.from_stim(stab if mutate else stab + pad, n_prime, builder)
                   for stab in stabilizers]
    new_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    strings = old_strings + new_strings
    for cvs in new_strings:
        builder.add([v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])])
    if max_weight is not None:
        for cvs in strings:
            _bound_string_weight(builder, cvs, n_prime, max_weight)
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for w in range(1, seed_weight + 1):
        for err in enumerate_errors(n_prime, w):
            clause = _detection_clause(builder, strings, err)
            if clause is not None:
                builder.add(clause)
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    cuts = 0
    while g.solve():
        positives = set(lit for lit in g.get_model() if lit > 0)
        code = [cvs.to_stim(positives) for cvs in strings]
        dist, logical = code_distance(code)
        if dist >= d:
            return True, code, builder.num_vars, len(builder.clauses)
        if max_cuts is not None and cuts >= max_cuts:
            return None, [], builder.num_vars, len(builder.clauses)
        before = len(builder.clauses)
        clause = _detection_clause(builder, strings, logical)
        builder.add(clause if clause else [])
        for added in builder.clauses[before:]:
            g.add_clause(added)
        cuts += 1
    return False, [], builder.num_vars, len(builder.clauses)


def increase_code_distance(
    stabilizers: list[stim.PauliString], d: int, m: int, mutate: bool=False, solver_name: str="cadical300"
) -> tuple[bool, list[stim.PauliString], int, int]:
    """Given a code with distance d, increase the distance by one. Keeps the
    originals fixed (a Grassl extension) and uses the lazy extension, so it does not
    enumerate every weight-<= d error up front.

    Returns (sat, originals + additions, num_vars, num_clauses)."""
    sat, code, num_vars, num_clauses = extend_distance_lazy(
        stabilizers, d + 1, m, mutate=mutate, solver_name=solver_name
    )
    new_stabilizers = code[len(stabilizers):] if sat else []
    return sat, stabilizers + new_stabilizers, num_vars, num_clauses


def _bound_string_weight(builder: "_CnfBuilder", cvs, n: int, max_weight: int) -> None:
    """Constrain a generator to act non-trivially on at most max_weight qubits,
    so the code is qLDPC (bounded check weight). Adds an indicator a_q = x_q OR
    z_q per variable qubit and an at-most cardinality constraint over them.

    Components may be fixed bools (the originals in a mutation extension keep
    fixed support on their own qubits) or CNF variables. A qubit fixed active
    just lowers the remaining budget; a qubit fixed inactive is dropped; only
    qubits with a variable component need an indicator."""
    from pysat.card import CardEnc, EncType
    actives = []
    fixed_active = 0
    for q in range(n):
        comps = [c for c in (cvs.xs[q], cvs.zs[q])
                 if isinstance(c, int) and not isinstance(c, bool)]
        if any(c is True for c in (cvs.xs[q], cvs.zs[q])):
            fixed_active += 1                     # constant support, no variable
            continue
        if not comps:
            continue                              # constant identity on this qubit
        a = builder.new_var()
        builder.add([-a, *comps])                 # a -> (x_q or z_q)
        for c in comps:
            builder.add([a, -c])                  # x_q or z_q -> a
        actives.append(a)
    bound = max_weight - fixed_active
    if bound < 0:                                 # already over the cap: infeasible
        builder.add([])
        return
    if bound >= len(actives):                     # cap cannot bind, skip
        return
    enc = CardEnc.atmost(lits=actives, bound=bound,
                         top_id=builder.num_vars, encoding=EncType.seqcounter)
    for clause in enc.clauses:
        builder.add(clause)
    builder.num_vars = max(builder.num_vars, enc.nv)


def discover_code(n: int, k: int, d: int, solver_name: str="maplecm", lazy: bool=True,
                  symmetry: bool=False, seed_weight: int=1,
                  max_weight: int | None=None) -> list[stim.PauliString]:
    """Discover a code with the given parameters. All strings in the code are
    variable and the solver enforces that every error of weight below d is
    detectable (anticommutes with some stabilizer).

    With lazy=True (the default) the detection constraints are generated by
    cutting planes: the solver proposes a code, the lowest-weight undetected
    error is found and ruled out, and this repeats until none of weight below d
    remains. This avoids materializing the sum_w C(n,w) 3^w errors and their
    clauses that the eager path (lazy=False) builds up front, which is the
    memory bottleneck for large n or d. Both paths return the same answer; the
    eager path is kept for cross-checking.

    symmetry adds lex ordering over the generators and qubit columns. It is
    sound (it cannot change satisfiability) and prunes the permutation symmetry
    of the search, but in testing it did not speed up the hard instances and
    slightly slowed the easy ones, so it is off by default and kept for
    experimentation (for example pairing it with a solver that exploits it).

    Arguments:
    n - Number of physical qubits.
    k - Number of logical qubits.
    d - Distance of the code.
    solver_name - Name of the solver for pysat. Defaults to 'maplecm', which
        measured fastest and most consistent as n grows (n=40 d=3: 13s, vs 37s
        for mergesat3 and a timeout for cadical300). The default matters: solver
        choice was the dominant time lever on these instances.
    lazy - Generate detection constraints lazily instead of enumerating all
        errors. Defaults to True.
    symmetry - Add lex symmetry breaking over generators and qubits. Defaults
        to False (sound but not a measured win).
    max_weight - If set, constrain every generator to act on at most this many
        qubits (bounded check weight), so the discovered code is qLDPC. Defaults
        to None (unbounded, dense general stabilizer codes).
    seed_weight - In the lazy path, eagerly add the detection constraints for
        all errors up to this weight before starting the cut loop, then go lazy
        for the rest. Almost every early cut is a weight-1 error (the solver
        keeps proposing codes that miss a single-qubit error and they get cut
        one at a time), so seeding weight 1 replaces tens of main solves with
        the 3n weight-1 clauses up front: about 4x at n=30 d=3 and 1.4x at the
        n=40 frontier, with no measured loss. Defaults to 1. Seeding weight 2 as
        well reintroduces the O(n^2) eager cost and was slower, so the default
        stops at 1. Capped at d-1 (errors of weight >= d need not be detected).

    Returns:
    sat - Whether the solver found a solution.
    stabilizers - Stabilizers of the code, if found.
    num_vars - Number of variables.
    num_clauses - Number of clauses."""

    assert k < n

    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n, builder) for _ in range(n-k)]
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)

    if max_weight is not None:
        for s in strings:
            _bound_string_weight(builder, s, n, max_weight)

    if symmetry:
        # Generators are interchangeable, and so are the qubits; order both.
        for i in range(len(strings) - 1):
            builder.assert_lex_le(strings[i].xs + strings[i].zs,
                                  strings[i + 1].xs + strings[i + 1].zs)
        for q in range(n - 1):
            col = [s.xs[q] for s in strings] + [s.zs[q] for s in strings]
            nxt = [s.xs[q + 1] for s in strings] + [s.zs[q + 1] for s in strings]
            builder.assert_lex_le(col, nxt)

    if lazy:
        # Seed the cheap low-weight detection constraints eagerly; the cut loop
        # below handles the rest. Capped at d-1 since heavier errors are allowed.
        for w in range(1, min(seed_weight, d - 1) + 1):
            for err in enumerate_errors(n, w):
                _add_anticommute_clause(builder, strings, err)
        g = Solver(name=solver_name, bootstrap_with=builder.clauses)
        while True:
            if not g.solve():
                return False, [], builder.num_vars, len(builder.clauses)
            positives = set(lit for lit in g.get_model() if lit > 0)
            candidate = [cvs.to_stim(positives) for cvs in strings]
            weight, violating = _min_weight_commuting(candidate, n)
            if weight >= d:
                assert all(candidate[i].commutes(candidate[j])
                           for i in range(len(candidate)) for j in range(i))
                return True, candidate, builder.num_vars, len(builder.clauses)
            # Rule out this one undetected error and re-solve.
            before = len(builder.clauses)
            _add_anticommute_clause(builder, strings, violating)
            for clause in builder.clauses[before:]:
                g.add_clause(clause)

    errors = sum([enumerate_errors(n, w) for w in range(1, d)], start=[])
    for err in errors:
        _add_anticommute_clause(builder, strings, err)
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        new = [cvs.to_stim(positives) for cvs in strings]
        allst = new
        assert all(allst[i].commutes(allst[j]) for i in range(len(allst)) for j in range(i))
        assert all(any(not e.commutes(s) for s in allst) for e in errors)
        return sat, new, num_vars, num_clauses
    else:
        return sat, [], num_vars, num_clauses

def discover_code_from_errors(n: int, k: int, errors, solver_name: str="maplecm", lazy: bool=True,
                  symmetry: bool=False, seed_weight: int=1,
                  max_weight: int | None=None, conflict_limit=None) -> list[stim.PauliString]:
    """Discover a code with the given parameters. All strings in the code are
    variable and the solver enforces that every error of weight below d is
    detectable (anticommutes with some stabilizer).

    With lazy=True (the default) the detection constraints are generated by
    cutting planes: the solver proposes a code, the lowest-weight undetected
    error is found and ruled out, and this repeats until none of weight below d
    remains. This avoids materializing the sum_w C(n,w) 3^w errors and their
    clauses that the eager path (lazy=False) builds up front, which is the
    memory bottleneck for large n or d. Both paths return the same answer; the
    eager path is kept for cross-checking.

    symmetry adds lex ordering over the generators and qubit columns. It is
    sound (it cannot change satisfiability) and prunes the permutation symmetry
    of the search, but in testing it did not speed up the hard instances and
    slightly slowed the easy ones, so it is off by default and kept for
    experimentation (for example pairing it with a solver that exploits it).

    Arguments:
    n - Number of physical qubits.
    k - Number of logical qubits.
    d - Distance of the code.
    solver_name - Name of the solver for pysat. Defaults to 'maplecm', which
        measured fastest and most consistent as n grows (n=40 d=3: 13s, vs 37s
        for mergesat3 and a timeout for cadical300). The default matters: solver
        choice was the dominant time lever on these instances.
    lazy - Generate detection constraints lazily instead of enumerating all
        errors. Defaults to True.
    symmetry - Add lex symmetry breaking over generators and qubits. Defaults
        to False (sound but not a measured win).
    max_weight - If set, constrain every generator to act on at most this many
        qubits (bounded check weight), so the discovered code is qLDPC. Defaults
        to None (unbounded, dense general stabilizer codes).
    seed_weight - In the lazy path, eagerly add the detection constraints for
        all errors up to this weight before starting the cut loop, then go lazy
        for the rest. Almost every early cut is a weight-1 error (the solver
        keeps proposing codes that miss a single-qubit error and they get cut
        one at a time), so seeding weight 1 replaces tens of main solves with
        the 3n weight-1 clauses up front: about 4x at n=30 d=3 and 1.4x at the
        n=40 frontier, with no measured loss. Defaults to 1. Seeding weight 2 as
        well reintroduces the O(n^2) eager cost and was slower, so the default
        stops at 1. Capped at d-1 (errors of weight >= d need not be detected).

    Returns:
    sat - Whether the solver found a solution.
    stabilizers - Stabilizers of the code, if found.
    num_vars - Number of variables.
    num_clauses - Number of clauses."""

    assert k < n

    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n, builder) for _ in range(n-k)]
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)

    if max_weight is not None:
        for s in strings:
            _bound_string_weight(builder, s, n, max_weight)

    if symmetry:
        # Generators are interchangeable, and so are the qubits; order both.
        for i in range(len(strings) - 1):
            builder.assert_lex_le(strings[i].xs + strings[i].zs,
                                  strings[i + 1].xs + strings[i + 1].zs)
        for q in range(n - 1):
            col = [s.xs[q] for s in strings] + [s.zs[q] for s in strings]
            nxt = [s.xs[q + 1] for s in strings] + [s.zs[q + 1] for s in strings]
            builder.assert_lex_le(col, nxt)

    for err in errors:
        _add_anticommute_clause(builder, strings, err)
    if lazy:
        # Seed the cheap low-weight detection constraints eagerly; the cut loop
        # below handles the rest. Capped at d-1 since heavier errors are allowed.
        # for w in range(1, min(seed_weight, d - 1) + 1):
        #     for err in enumerate_errors(n, w):
        g = Solver(name=solver_name, bootstrap_with=builder.clauses)
        while True:
            if not g.solve():
                return False, [], builder.num_vars, len(builder.clauses)
            positives = set(lit for lit in g.get_model() if lit > 0)
            candidate = [cvs.to_stim(positives) for cvs in strings]
            weight, violating = _min_weight_commuting(candidate, n)
            if weight >= d:
                assert all(candidate[i].commutes(candidate[j])
                           for i in range(len(candidate)) for j in range(i))
                return True, candidate, builder.num_vars, len(builder.clauses)
            # Rule out this one undetected error and re-solve.
            before = len(builder.clauses)
            _add_anticommute_clause(builder, strings, violating)
            for clause in builder.clauses[before:]:
                g.add_clause(clause)

    # errors = sum([enumerate_errors(n, w) for w in range(1, d)], start=[])
    g = Solver(name=solver_name, bootstrap_with=builder.clauses, use_timer=True)
    if conflict_limit is not None:
        g.conf_budget(conflict_limit)
    start = perf_counter_ns()
    sat = g.solve_limited()
    # sat = g.solve()
    stats = g.accum_stats()
    # print(g.time())
    stop = perf_counter_ns()
    solve_runtime = stop-start
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        new = [cvs.to_stim(positives) for cvs in strings]
        allst = new
        assert all(allst[i].commutes(allst[j]) for i in range(len(allst)) for j in range(i))
        assert all(any(not e.commutes(s) for s in allst) for e in errors)
        return sat, new, num_vars, num_clauses, solve_runtime, stats
    else:
        return sat, [], num_vars, num_clauses, solve_runtime, stats



def get_clauses_discover(
        n: int, k: int, errors: list[stim.PauliString],
        symmetry: bool=False, max_weight: int | None=None
    ) -> list[stim.PauliString, list[_CnfVarString]]:
    """Get the clauses for the problem in discover_code.

    Arguments:
    n - Number of physical qubits.
    k - Number of logical qubits.
    errors - Errors to correct for.
    symmetry - Add lex symmetry breaking over generators and qubits. Defaults
        to False (sound but not a measured win).
    max_weight - If set, constrain every generator to act on at most this many
        qubits (bounded check weight), so the discovered code is qLDPC. Defaults
        to None (unbounded, dense general stabilizer codes).

    Returns:
    clauses - List of clauses for the problem."""

    assert k < n

    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n, builder) for _ in range(n-k)]
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)

    if max_weight is not None:
        for s in strings:
            _bound_string_weight(builder, s, n, max_weight)

    if symmetry:
        # Generators are interchangeable, and so are the qubits; order both.
        for i in range(len(strings) - 1):
            builder.assert_lex_le(strings[i].xs + strings[i].zs,
                                  strings[i + 1].xs + strings[i + 1].zs)
        for q in range(n - 1):
            col = [s.xs[q] for s in strings] + [s.zs[q] for s in strings]
            nxt = [s.xs[q + 1] for s in strings] + [s.zs[q + 1] for s in strings]
            builder.assert_lex_le(col, nxt)

    for err in errors:
        _add_anticommute_clause(builder, strings, err)
    return builder.clauses, strings


def assign_strings_from_model(model: list[int], strings: list[_CnfVarString]) -> list[stim.PauliString]:
    """Given a model produced by a solver, assign values to variable strings."""

    positives = set(lit for lit in model if lit > 0)
    new = [cvs.to_stim(positives) for cvs in strings]
    return new

def discover_code_logicals(n: int, k: int, d: int, solver_name: str="maplecm", lazy: bool=True,
                  symmetry: bool=False, seed_weight: int=1,
                  max_weight: int | None=None) -> list[stim.PauliString]:
    """Discover a code with the given parameters. All strings in the code are
    variable and the solver enforces that every error of weight below d is
    detectable (anticommutes with some stabilizer).

    With lazy=True (the default) the detection constraints are generated by
    cutting planes: the solver proposes a code, the lowest-weight undetected
    error is found and ruled out, and this repeats until none of weight below d
    remains. This avoids materializing the sum_w C(n,w) 3^w errors and their
    clauses that the eager path (lazy=False) builds up front, which is the
    memory bottleneck for large n or d. Both paths return the same answer; the
    eager path is kept for cross-checking.

    symmetry adds lex ordering over the generators and qubit columns. It is
    sound (it cannot change satisfiability) and prunes the permutation symmetry
    of the search, but in testing it did not speed up the hard instances and
    slightly slowed the easy ones, so it is off by default and kept for
    experimentation (for example pairing it with a solver that exploits it).

    Arguments:
    n - Number of physical qubits.
    k - Number of logical qubits.
    d - Distance of the code.
    solver_name - Name of the solver for pysat. Defaults to 'maplecm', which
        measured fastest and most consistent as n grows (n=40 d=3: 13s, vs 37s
        for mergesat3 and a timeout for cadical300). The default matters: solver
        choice was the dominant time lever on these instances.
    lazy - Generate detection constraints lazily instead of enumerating all
        errors. Defaults to True.
    symmetry - Add lex symmetry breaking over generators and qubits. Defaults
        to False (sound but not a measured win).
    max_weight - If set, constrain every generator to act on at most this many
        qubits (bounded check weight), so the discovered code is qLDPC. Defaults
        to None (unbounded, dense general stabilizer codes).
    seed_weight - In the lazy path, eagerly add the detection constraints for
        all errors up to this weight before starting the cut loop, then go lazy
        for the rest. Almost every early cut is a weight-1 error (the solver
        keeps proposing codes that miss a single-qubit error and they get cut
        one at a time), so seeding weight 1 replaces tens of main solves with
        the 3n weight-1 clauses up front: about 4x at n=30 d=3 and 1.4x at the
        n=40 frontier, with no measured loss. Defaults to 1. Seeding weight 2 as
        well reintroduces the O(n^2) eager cost and was slower, so the default
        stops at 1. Capped at d-1 (errors of weight >= d need not be detected).

    Returns:
    sat - Whether the solver found a solution.
    stabilizers - Stabilizers of the code, if found.
    num_vars - Number of variables.
    num_clauses - Number of clauses."""

    assert k < n

    builder = _CnfBuilder()
    strings = [_CnfVarString.fresh(n, builder) for _ in range(n-k)]
    xlogicals = [_CnfVarString.fresh(n, builder) for _ in range(k)]
    zlogicals = [_CnfVarString.fresh(n, builder) for _ in range(k)]

    # Assert that the stabilizers commute with each other.
    for i in range(len(strings)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)

    # Assert that all logicals commute with all stabilizers.
    for pstring in strings:
        for logical in xlogicals + zlogicals:
            lits, const = _symplectic_terms(builder, pstring, logical)
            builder.assert_parity(lits, const, False)

    # Assert that XL and ZL anticommute:
    for xl in xlogicals:
        for zl in zlogicals:
            lits, const = _symplectic_terms(builder, xl, zl)
            builder.assert_parity(lits, const, True)

    # Assert that the logical Zs commute with each other.
    for i in range(len(zlogicals)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, zlogicals[i], zlogicals[j])
            builder.assert_parity(lits, const, False)

    # Assert that the logical Xs commute with each other.
    for i in range(len(xlogicals)):
        for j in range(i):
            lits, const = _symplectic_terms(builder, xlogicals[i], xlogicals[j])
            builder.assert_parity(lits, const, False)

    if max_weight is not None:
        for s in strings:
            _bound_string_weight(builder, s, n, max_weight)

    if symmetry:
        # Generators are interchangeable, and so are the qubits; order both.
        for i in range(len(strings) - 1):
            builder.assert_lex_le(strings[i].xs + strings[i].zs,
                                  strings[i + 1].xs + strings[i + 1].zs)
        for q in range(n - 1):
            col = [s.xs[q] for s in strings] + [s.zs[q] for s in strings]
            nxt = [s.xs[q + 1] for s in strings] + [s.zs[q + 1] for s in strings]
            builder.assert_lex_le(col, nxt)

    if lazy:
        # Seed the cheap low-weight detection constraints eagerly; the cut loop
        # below handles the rest. Capped at d-1 since heavier errors are allowed.
        for w in range(1, min(seed_weight, d - 1) + 1):
            for err in enumerate_errors(n, w):
                _add_anticommute_clause(builder, strings, err)
        g = Solver(name=solver_name, bootstrap_with=builder.clauses)
        while True:
            if not g.solve():
                return False, [], [], [], builder.num_vars, len(builder.clauses)
            positives = set(lit for lit in g.get_model() if lit > 0)
            candidate = [cvs.to_stim(positives) for cvs in strings]
            xls = [cvs.to_stim(positives) for cvs in xlogicals]
            zls = [cvs.to_stim(positives) for cvs in zlogicals]
            weight, violating = _min_weight_commuting(candidate, n)
            if weight >= d:
                assert all(candidate[i].commutes(candidate[j])
                           for i in range(len(candidate)) for j in range(i))
                return True, candidate, xls, zls, builder.num_vars, len(builder.clauses)
            # Rule out this one undetected error and re-solve.
            before = len(builder.clauses)
            _add_anticommute_clause(builder, strings, violating)
            for clause in builder.clauses[before:]:
                g.add_clause(clause)

    errors = sum([enumerate_errors(n, w) for w in range(1, d)], start=[])
    for err in errors:
        _add_anticommute_clause(builder, strings, err)
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        new = [cvs.to_stim(positives) for cvs in strings]
        xls = [cvs.to_stim(positives) for cvs in xlogicals]
        zls = [cvs.to_stim(positives) for cvs in zlogicals]
        allst = new
        assert all(allst[i].commutes(allst[j]) for i in range(len(allst)) for j in range(i))
        assert all(any(not e.commutes(s) for s in allst) for e in errors)
        return sat, new, xls, zls, num_vars, num_clauses
    else:
        return sat, [], [], [], num_vars, num_clauses


class _CmsBuilder:
    """CNF + native-XOR builder for CryptoMiniSat. The commutation and detection
    constraints are all parities, so feeding them as XOR clauses lets the solver
    use Gaussian elimination instead of unit propagation over Tseitin CNF."""

    def __init__(self):
        self.clauses = []
        self.xor_clauses = []  # (literals, rhs)
        self.num_vars = 0

    def new_var(self):
        self.num_vars += 1
        return self.num_vars

    def and_lit(self, a, b):
        t = self.new_var()
        self.clauses += [[-t, a], [-t, b], [t, -a, -b]]
        return t

    def parity_var(self, literals):
        r = self.new_var()
        self.xor_clauses.append((literals + [r], False))
        return r

    def assert_parity(self, literals, target):
        self.xor_clauses.append((list(literals), target))

    def assert_lex_le(self, us, vs):
        eq_prev = None
        for u, v in zip(us, vs):
            if eq_prev is None:
                self.clauses.append([-u, v])
            else:
                self.clauses.append([-eq_prev, -u, v])
            eq = self.new_var()
            self.clauses.append([-eq, -u, v])
            self.clauses.append([-eq, u, -v])
            if eq_prev is None:
                self.clauses.append([eq, -u, -v])
                self.clauses.append([eq, u, v])
            else:
                self.clauses.append([-eq, eq_prev])
                self.clauses.append([eq, -eq_prev, -u, -v])
                self.clauses.append([eq, -eq_prev, u, v])
            eq_prev = eq


def _discover_code_xor(n: int, k: int, d: int, symmetry: bool=True):
    """Lazy discover_code with native XOR (CryptoMiniSat) and lex symmetry.

    Same cutting-plane loop and _min_weight_commuting cut-finder as discover_code,
    but the parity-heavy main solve goes to CryptoMiniSat's Gaussian elimination.
    This loses to maplecm at low d but wins by orders of magnitude at d >= 5,
    where the instance is dominated by commutation constraints (e.g. [[18,2,5]]:
    4s here vs 94s for maplecm). The portfolio races it against the CDCL solvers
    so the right one wins per instance. Returns the same 4-tuple as discover_code."""

    assert k < n
    from pycryptosat import Solver as CmsSolver

    b = _CmsBuilder()
    xs = [[b.new_var() for _ in range(n)] for _ in range(n - k)]
    zs = [[b.new_var() for _ in range(n)] for _ in range(n - k)]
    for i in range(n - k):
        for j in range(i):
            terms = []
            for q in range(n):
                terms.append(b.and_lit(xs[i][q], zs[j][q]))
                terms.append(b.and_lit(zs[i][q], xs[j][q]))
            b.assert_parity(terms, False)
    if symmetry:
        for i in range(n - k - 1):
            b.assert_lex_le(xs[i] + zs[i], xs[i + 1] + zs[i + 1])
        for q in range(n - 1):
            col = [xs[i][q] for i in range(n - k)] + [zs[i][q] for i in range(n - k)]
            nxt = [xs[i][q + 1] for i in range(n - k)] + [zs[i][q + 1] for i in range(n - k)]
            b.assert_lex_le(col, nxt)

    solver = CmsSolver()
    for cl in b.clauses:
        solver.add_clause(cl)
    for lits, rhs in b.xor_clauses:
        solver.add_xor_clause(lits, rhs=rhs)
    nxor0 = len(b.xor_clauses)
    codes = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
    while True:
        sat, sol = solver.solve()
        nc = len(b.clauses) + len(b.xor_clauses)
        if not sat:
            return False, [], b.num_vars, nc
        stabs = []
        for i in range(n - k):
            mask = [codes[(1 if sol[xs[i][q]] else 0, 1 if sol[zs[i][q]] else 0)]
                    for q in range(n)]
            stabs.append(stim.PauliString(mask))
        weight, viol = _min_weight_commuting(stabs, n)
        if weight >= d:
            return True, stabs, b.num_vars, nc
        ex, ez = viol.to_numpy()
        or_clause = []
        for i in range(n - k):
            lits = ([xs[i][q] for q in range(n) if ez[q]]
                    + [zs[i][q] for q in range(n) if ex[q]])
            if lits:
                or_clause.append(b.parity_var(lits))
        for lits, rhs in b.xor_clauses[nxor0:]:
            solver.add_xor_clause(lits, rhs=rhs)
        nxor0 = len(b.xor_clauses)
        solver.add_clause(or_clause)


# Solvers raced by the portfolio. Per-instance solve time varies by orders of
# magnitude between them, so the set is deliberately diverse. "cms-xor" is the
# native-XOR CryptoMiniSat path (_discover_code_xor): it dominates at high d
# where the CDCL solvers stall, while maplecm dominates at low d, so racing both
# covers the whole frontier. The rest are pysat CDCL solvers (incremental, as the
# lazy cut loop requires; non-incremental solvers like kissat need lazy=False).
PORTFOLIO_SOLVERS = ["maplecm", "cms-xor", "mergesat3", "cadical195"]


def _portfolio_worker(n: int, k: int, d: int, solver_name: str, lazy: bool, queue) -> None:
    try:
        if solver_name == "cms-xor":
            result = _discover_code_xor(n, k, d)
        else:
            result = discover_code(n, k, d, solver_name=solver_name, lazy=lazy)
        queue.put((solver_name, result))
    except Exception:
        queue.put((solver_name, None))


def discover_code_portfolio(n: int, k: int, d: int, solvers: list[str] | None=None,
                            lazy: bool=True, timeout: float | None=None):
    """Run discover_code with several SAT solvers in parallel; return the first
    to finish.

    Per-instance solver time varies by orders of magnitude on these problems
    (some solvers finish in seconds where the default cannot finish at all), so
    a portfolio hedges it. Returns (solver_name, (sat, stabilizers, num_vars,
    num_clauses)) for the winner, or None if no solver finishes within timeout.
    Solvers must support incremental solving for the lazy path; see
    PORTFOLIO_SOLVERS."""

    import multiprocessing as mp
    from time import monotonic

    solvers = solvers or PORTFOLIO_SOLVERS
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_portfolio_worker, args=(n, k, d, s, lazy, queue))
             for s in solvers]
    for p in procs:
        p.start()
    deadline = None if timeout is None else monotonic() + timeout
    winner = None
    try:
        for _ in range(len(procs)):
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            solver_name, result = queue.get(timeout=remaining)
            if result is not None:
                winner = (solver_name, result)
                break
    except Exception:  # queue.Empty: timed out
        pass
    for p in procs:
        p.terminate()
        p.join()
    return winner


def solve_single_stabilizer(code: StabilizerCode, errs: list[stim.PauliString], pad: bool=False) -> stim.PauliString | None:
    """Find a new stabilizer so that the code can correct a new error of our choice."""

    if pad:
        code.pad(1)
    n = code.n
    var_string = VariableString(n, 0)
    nwz_formula = var_string.non_weight_zero_constraint()
    code_commute_constraint = CommutationConstraint(code, True)
    error_anticommute_constraints = [ErrorConstraint(err, code=code) for err in errs]
    code_commute_formula = code_commute_constraint.to_formula(var_string)
    error_formulas = [constraint.to_formula([var_string]) for constraint in error_anticommute_constraints]
    if pad:
        new_support_formula = var_string.new_qubit_constraint([n-1])
        total_formula = And(code_commute_formula, *error_formulas, nwz_formula, new_support_formula)
    else:
        total_formula = And(code_commute_formula, *error_formulas, nwz_formula)
    total_formula.clausify()
    g = Glucose3()
    for clause in list(total_formula):
        g.add_clause(clause)
    if not g.solve():
        warn("Solve did not succeed.")
        return None
    model = g.get_model()
    new_pstring = var_string.assign_to_stim(model)
    return new_pstring


def solve_multiple_stabilizers(
    code: StabilizerCode, errs: list[stim.PauliString], m: int,
    change_original: bool=False, verbose: bool=False, solver_name: str="glucose3"
) -> list[stim.PauliString] | None:
    """Find new stabilizers so that the code can detect new errors of our choice.

    Arguments:
    code - The current code.
    errs - The errors we should be able to detect.
    m - The number of qubits and stabilizers to add.
    change_original - If True, allow the original stabilizers to have Paulis on the added qubits.
    If False, the original stabilizers remain unchanged and are thus returned.
    verbose - whether to print debug information.

    Returns:
    A list of the new stabilizers."""

    n = code.n
    stabilizers = code.to_stim()
    n_prime = n + m
    builder = _CnfBuilder()
    if not change_original:
        code.pad(m)
        cvar_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
        padded_stabilizers = code.to_stim()
        padded_rows = [stabilizer.to_numpy() for stabilizer in padded_stabilizers]
        # The new stabilizers must commute with the existing code...
        for cvs in cvar_strings:
            for row_xs, row_zs in padded_rows:
                literals, constant = _anticommute_terms(row_xs, row_zs, cvs)
                builder.assert_parity(literals, constant, False)
        # ...and all must have support on the new qubits.
        new_support_strings = cvar_strings
        code_rows = padded_rows
    else:
        # The original stabilizers become variable on the new qubits, so they
        # are part of the unknowns; no commute-with-code constraint, and only
        # the genuinely new strings are forced to touch the new qubits.
        old_cvar_strings = [
            _CnfVarString.from_stim(stabilizer, n_prime, builder) for stabilizer in stabilizers
        ]
        new_cvar_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
        cvar_strings = old_cvar_strings + new_cvar_strings
        new_support_strings = new_cvar_strings
        code_rows = []
    # Non-weight-zero: at least one component of each string is set. Strings
    # seeded from a fixed stabilizer are already non-zero.
    for cvs in cvar_strings:
        if any(v is True for v in cvs.xs + cvs.zs):
            continue
        builder.add(cvs.variable_lits())
    # Support on the new qubits.
    for cvs in new_support_strings:
        builder.add([
            v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])
            if not isinstance(v, bool)
        ])
    # All variable strings must mutually commute.
    for i in range(len(cvar_strings)):
        for j in range(i):
            literals, constant = _symplectic_terms(builder, cvar_strings[i], cvar_strings[j])
            builder.assert_parity(literals, constant, False)
    # For each error, either some variable string anticommutes with it or it
    # is in the group generated by the variable strings and the fixed code.
    for err in errs:
        if not change_original:
            # If a fixed stabilizer already anticommutes with the error, the
            # constraint is satisfied no matter what the variable strings are.
            if any(not err.commutes(stabilizer) for stabilizer in padded_stabilizers):
                continue
        err_xs, err_zs = err.to_numpy()
        or_clause = []
        trivially_satisfied = False
        for cvs in cvar_strings:
            literals, constant = _anticommute_terms(err_xs, err_zs, cvs)
            lit, constant_value = builder.parity_lit(literals, constant)
            if lit is None:
                if constant_value:
                    trivially_satisfied = True
                    break
            else:
                or_clause.append(lit)
        if trivially_satisfied:
            continue
        selector = builder.new_var()
        _group_membership_clauses(
            builder, selector, cvar_strings, code_rows, err_xs, err_zs, n_prime
        )
        or_clause.append(selector)
        builder.add(or_clause)
    if verbose:
        print(f"{builder.num_vars} variables, {len(builder.clauses)} clauses.")
    start_time = perf_counter_ns()
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    if not sat:
        warn("Solve did not succeed.")
    end_time = perf_counter_ns()
    if verbose:
        elapsed_time = abs(end_time - start_time)
        print(f"Solve finished in {elapsed_time:5.4e} ns.")
    if not sat:
        return None
    positives = set(lit for lit in g.get_model() if lit > 0)
    return [cvs.to_stim(positives) for cvs in cvar_strings]


def solve_max_detection(
    code: StabilizerCode, errs: list[stim.PauliString], m: int,
    weights: list[float] | None = None, verbose: bool = False,
    weight_scale: int = 1000, stratified: bool | None = None,
) -> tuple[list[stim.PauliString] | None, list[bool]]:
    """Weighted partial MAX-SAT variant of solve_multiple_stabilizers: find m
    new stabilizers on m new qubits that detect as much error weight as
    possible, prioritizing errors by a physical error model.

    Validity constraints (commutation with the existing code, mutual
    commutation, support on the new qubits) are hard clauses; each error's
    detect-or-trivial constraint is a soft clause whose weight comes from the
    error model (e.g. proportional to the error's probability or rate). The
    RC2 core-guided solver maximizes the total weight of satisfied soft
    clauses, so when full detection is unsatisfiable the result sacrifices
    the cheapest errors first.

    Arguments:
    code - The current code (padded in place by m qubits).
    errs - The candidate errors.
    m - The number of qubits and stabilizers to add.
    weights - One positive weight per error; defaults to uniform weights.
    weight_scale - Float weights are scaled by this and rounded to the
    positive integers required by the WCNF format.
    verbose - Whether to print solver statistics.

    Returns:
    (new_stabilizers, detected) where detected[i] is True when errs[i] is
    detected or acts trivially on the resulting code space. new_stabilizers
    is None only if the hard constraints are unsatisfiable."""

    if weights is None:
        weights = [1.0] * len(errs)
    assert len(weights) == len(errs)
    assert all(w > 0 for w in weights)

    n = code.n
    n_prime = n + m
    builder = _CnfBuilder()
    code.pad(m)
    cvar_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    padded_stabilizers = code.to_stim()
    padded_rows = [stabilizer.to_numpy() for stabilizer in padded_stabilizers]
    for cvs in cvar_strings:
        for row_xs, row_zs in padded_rows:
            literals, constant = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(literals, constant, False)
    for cvs in cvar_strings:
        builder.add([
            v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])
            if not isinstance(v, bool)
        ])
    for i in range(len(cvar_strings)):
        for j in range(i):
            literals, constant = _symplectic_terms(builder, cvar_strings[i], cvar_strings[j])
            builder.assert_parity(literals, constant, False)

    # Soft detect-or-trivial clause per error. The group-membership block is
    # definitional (gated on its selector), so it stays hard.
    soft_clauses = []  # (clause, integer weight, error index) or None markers
    detected = [False] * len(errs)
    soft_index = []
    for i, err in enumerate(errs):
        if any(not err.commutes(stabilizer) for stabilizer in padded_stabilizers):
            detected[i] = True
            continue
        or_clause = _detect_or_trivial_clause(builder, cvar_strings, padded_rows, err, n_prime)
        soft_clauses.append((or_clause, max(1, round(weights[i] * weight_scale))))
        soft_index.append(i)

    wcnf = WCNF()
    for clause in builder.clauses:
        wcnf.append(clause)
    for clause, weight in soft_clauses:
        wcnf.append(clause, weight=weight)
    if verbose:
        print(f"{builder.num_vars} vars, {len(builder.clauses)} hard clauses, "
              f"{len(soft_clauses)} soft clauses, "
              f"{sum(detected)} errors already detected by the fixed code")
    start_time = perf_counter_ns()
    # Error-model weights typically span orders of magnitude, where plain
    # core-guided RC2 pays for cores at the global minimum weight and can
    # take thousands of iterations; stratification settles heavy clauses
    # first. Default to it whenever the weights are non-uniform.
    if stratified is None:
        stratified = len(set(weights)) > 1
    solver_cls = RC2Stratified if stratified else RC2
    with solver_cls(wcnf) as rc2:
        model = rc2.compute()
        cost = rc2.cost
    end_time = perf_counter_ns()
    if verbose:
        elapsed_time = abs(end_time - start_time)
        print(f"RC2 finished in {elapsed_time:5.4e} ns with cost {cost} "
              f"(lost weight, scaled).")
    if model is None:
        warn("Hard constraints are unsatisfiable.")
        return None, detected
    positives = set(lit for lit in model if lit > 0)
    for (clause, _), i in zip(soft_clauses, soft_index):
        detected[i] = any(
            (lit > 0 and lit in positives) or (lit < 0 and -lit not in positives)
            for lit in clause
        )
    return [cvs.to_stim(positives) for cvs in cvar_strings], detected

def discover_max_detection(
    n: int, k: int, errs: list[stim.PauliString],
    weights: list[float] | None = None, verbose: bool = False,
    weight_scale: int = 1000, stratified: bool | None = None,
    max_weight: int | None = None, css: bool=False, k1: int=1
) -> tuple[list[stim.PauliString] | None, list[bool]]:
    """Weighted partial MAX-SAT variant of solve_multiple_stabilizers: find m
    new stabilizers on m new qubits that detect as much error weight as
    possible, prioritizing errors by a physical error model.

    Validity constraints (commutation with the existing code, mutual
    commutation, support on the new qubits) are hard clauses; each error's
    detect-or-trivial constraint is a soft clause whose weight comes from the
    error model (e.g. proportional to the error's probability or rate). The
    RC2 core-guided solver maximizes the total weight of satisfied soft
    clauses, so when full detection is unsatisfiable the result sacrifices
    the cheapest errors first.

    Arguments:
    code - The current code (padded in place by m qubits).
    errs - The candidate errors.
    m - The number of qubits and stabilizers to add.
    weights - One positive weight per error; defaults to uniform weights.
    weight_scale - Float weights are scaled by this and rounded to the
    positive integers required by the WCNF format.
    verbose - Whether to print solver statistics.

    Returns:
    (new_stabilizers, detected) where detected[i] is True when errs[i] is
    detected or acts trivially on the resulting code space. new_stabilizers
    is None only if the hard constraints are unsatisfiable."""

    assert k <= n

    if weights is None:
        weights = [1.0] * len(errs)
    assert len(weights) == len(errs)
    assert all(w > 0 for w in weights)

    builder = _CnfBuilder()
    cvar_strings = [_CnfVarString.fresh(n, builder) for _ in range(n-k)]
    # padded_stabilizers = code.to_stim()
    # padded_rows = [stabilizer.to_numpy() for stabilizer in padded_stabilizers]
    # for cvs in cvar_strings:
    #     for row_xs, row_zs in padded_rows:
    #         literals, constant = _anticommute_terms(row_xs, row_zs, cvs)
    #         builder.assert_parity(literals, constant, False)
    for cvs in cvar_strings:
        builder.add([
            v for q in range(0, n) for v in (cvs.xs[q], cvs.zs[q])
            if not isinstance(v, bool)
        ])
    for i in range(len(cvar_strings)):
        for j in range(i):
            literals, constant = _symplectic_terms(builder, cvar_strings[i], cvar_strings[j])
            builder.assert_parity(literals, constant, False)
    # Optional qLDPC bound: cap the weight of every stabilizer in the grown code.
    if max_weight is not None:
        for cvs in cvar_strings:
            _bound_string_weight(builder, cvs, n, max_weight)

    # Soft detect-or-trivial clause per error. The group-membership block is
    # definitional (gated on its selector), so it stays hard.
    soft_clauses = []  # (clause, integer weight, error index) or None markers
    detected = [False] * len(errs)
    soft_index = []
    for i, err in enumerate(errs):
        # if any(not err.commutes(stabilizer) for stabilizer in padded_stabilizers):
        #     detected[i] = True
        #     continue
        # or_clause = _detect_or_trivial_clause(builder, cvar_strings, padded_rows, err, n_prime)
        or_clause = _detect_or_trivial_clause(builder, cvar_strings, [], err, n)
        soft_clauses.append((or_clause, max(1, round(weights[i] * weight_scale))))
        soft_index.append(i)
    if css:
        # Ensure that the first n+m-k1 stabilizers are Z-type
        # and the rest are X-type.
        for i, cvs in enumerate(cvar_strings):
            if i < n - k1:
                # This should be a Z-type string.
                for x in cvs.xs:
                    builder.neg_literal(x)
            else:
                # This should be a Z-type string.
                for z in cvs.zs:
                    builder.neg_literal(z)
        # Ensure that HxHz^T = 0.
        all_strings = cvar_strings
        for i in range(n - k1):
            for j in range(n - k1, len(all_strings)):
                lits, const = _zx_parity_zero(builder, all_strings[i], all_strings[j])
                builder.assert_parity(lits, const, False)

    wcnf = WCNF()
    for clause in builder.clauses:
        wcnf.append(clause)
    for clause, weight in soft_clauses:
        wcnf.append(clause, weight=weight)
    if verbose:
        print(f"{builder.num_vars} vars, {len(builder.clauses)} hard clauses, "
              f"{len(soft_clauses)} soft clauses, "
              f"{sum(detected)} errors already detected by the fixed code")
    start_time = perf_counter_ns()
    # Error-model weights typically span orders of magnitude, where plain
    # core-guided RC2 pays for cores at the global minimum weight and can
    # take thousands of iterations; stratification settles heavy clauses
    # first. Default to it whenever the weights are non-uniform.
    if stratified is None:
        stratified = len(set(weights)) > 1
    solver_cls = RC2Stratified if stratified else RC2
    with solver_cls(wcnf) as rc2:
        model = rc2.compute()
        cost = rc2.cost
    end_time = perf_counter_ns()
    if verbose:
        elapsed_time = abs(end_time - start_time)
        print(f"RC2 finished in {elapsed_time:5.4e} ns with cost {cost} "
              f"(lost weight, scaled).")
    if model is None:
        warn("Hard constraints are unsatisfiable.")
        return None, detected
    positives = set(lit for lit in model if lit > 0)
    for (clause, _), i in zip(soft_clauses, soft_index):
        detected[i] = any(
            (lit > 0 and lit in positives) or (lit < 0 and -lit not in positives)
            for lit in clause
        )
    return [cvs.to_stim(positives) for cvs in cvar_strings], detected


def solve_max_correction(
    code: StabilizerCode, errs: list[stim.PauliString], m: int,
    weights: list[float] | None = None, verbose: bool = False,
    weight_scale: int = 1000, stratified: bool | None = None,
) -> tuple[list[stim.PauliString] | None, list[bool], list[tuple[int, int]]]:
    """Weighted partial MAX-SAT variant of solve_to_correct_errors: find m new
    stabilizers on m new qubits making as much of the error set correctable
    as possible, prioritizing by a physical error model.

    Validity constraints are hard. Two families of soft clauses:
    - per error: it has a non-zero syndrome or is a stabilizer, with weight
      w_i (the error's rate under the model);
    - per pair: E_i E_j has a non-zero syndrome or is a stabilizer, with
      weight min(w_i, w_j) - when two errors share a syndrome the decoder
      corrects toward the likelier one, so the misdecoding rate is set by
      the rarer error of the pair.

    Returns:
    (new_stabilizers, detected, confused_pairs) where detected[i] is True
    when errs[i] is detectable or trivial, and confused_pairs lists index
    pairs (j, i) with j < i that share a syndrome without differing by a
    stabilizer. new_stabilizers is None only if the hard constraints are
    unsatisfiable."""

    if weights is None:
        weights = [1.0] * len(errs)
    assert len(weights) == len(errs)
    assert all(w > 0 for w in weights)

    n = code.n
    n_prime = n + m
    builder = _CnfBuilder()
    code.pad(m)
    cvar_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    padded_stabilizers = code.to_stim()
    padded_rows = [stabilizer.to_numpy() for stabilizer in padded_stabilizers]
    for cvs in cvar_strings:
        for row_xs, row_zs in padded_rows:
            literals, constant = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(literals, constant, False)
    for cvs in cvar_strings:
        builder.add([
            v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])
            if not isinstance(v, bool)
        ])
    for i in range(len(cvar_strings)):
        for j in range(i):
            literals, constant = _symplectic_terms(builder, cvar_strings[i], cvar_strings[j])
            builder.assert_parity(literals, constant, False)

    detected = [False] * len(errs)
    soft_clauses = []  # (clause, weight, ("err", i) or ("pair", j, i))
    for i, err in enumerate(errs):
        if any(not err.commutes(stabilizer) for stabilizer in padded_stabilizers):
            detected[i] = True
            continue
        or_clause = _detect_or_trivial_clause(builder, cvar_strings, padded_rows, err, n_prime)
        soft_clauses.append((or_clause, max(1, round(weights[i] * weight_scale)), ("err", i)))
    distinguished_pairs = set()
    for i in range(len(errs)):
        for j in range(i):
            pair_product = errs[i] * errs[j]
            if any(not pair_product.commutes(stabilizer) for stabilizer in padded_stabilizers):
                distinguished_pairs.add((j, i))
                continue
            or_clause = _detect_or_trivial_clause(
                builder, cvar_strings, padded_rows, pair_product, n_prime
            )
            pair_weight = max(1, round(min(weights[i], weights[j]) * weight_scale))
            soft_clauses.append((or_clause, pair_weight, ("pair", j, i)))

    wcnf = WCNF()
    for clause in builder.clauses:
        wcnf.append(clause)
    for clause, weight, _ in soft_clauses:
        wcnf.append(clause, weight=weight)
    if verbose:
        print(f"{builder.num_vars} vars, {len(builder.clauses)} hard clauses, "
              f"{len(soft_clauses)} soft clauses")
    start_time = perf_counter_ns()
    # Error-model weights typically span orders of magnitude, where plain
    # core-guided RC2 pays for cores at the global minimum weight and can
    # take thousands of iterations; stratification settles heavy clauses
    # first. Default to it whenever the weights are non-uniform.
    if stratified is None:
        stratified = len(set(weights)) > 1
    solver_cls = RC2Stratified if stratified else RC2
    with solver_cls(wcnf) as rc2:
        model = rc2.compute()
        cost = rc2.cost
    end_time = perf_counter_ns()
    if verbose:
        elapsed_time = abs(end_time - start_time)
        print(f"RC2 finished in {elapsed_time:5.4e} ns with cost {cost} "
              f"(lost weight, scaled).")
    if model is None:
        warn("Hard constraints are unsatisfiable.")
        return None, detected, []
    positives = set(lit for lit in model if lit > 0)

    def satisfied(clause):
        return any(
            (lit > 0 and lit in positives) or (lit < 0 and -lit not in positives)
            for lit in clause
        )

    confused_pairs = []
    for clause, _, tag in soft_clauses:
        if tag[0] == "err":
            detected[tag[1]] = satisfied(clause)
        elif not satisfied(clause):
            confused_pairs.append((tag[1], tag[2]))
    return [cvs.to_stim(positives) for cvs in cvar_strings], detected, confused_pairs


def enumerate_errors(n: int, w: int) -> list[stim.PauliString]:
    """Enumerate all errors on n qubits with Pauli weight w."""

    errs = []
    for support in combinations(range(n), w):
        for paulis in product(range(1, 4), repeat=w):
            mask = [0] * n
            for index, pauli in zip(support, paulis):
                mask[index] = pauli
            errs.append(stim.PauliString(mask))
    return errs


def register_tensor_product(strings1: list[stim.PauliString], strings2: list[stim.PauliString]) -> list[stim.PauliString]:
    """Given a set of Pauli strings P_1, ..., P_m1 on an n1-qubit register
    and a set Q_1, ..., Q_m2 on an n2-qubit register, return the set
    P_1 otimes I, ..., P_m1 otimes I, I otimes Q_1, ..., I otimes Q_m2."""

    n1 = max([len(pstring) for pstring in strings1])
    n2 = max([len(pstring) for pstring in strings2])
    id1 = stim.PauliString("_" * n1)
    id2 = stim.PauliString("_" * n2)
    all_strings = []
    for pstring in strings1:
        all_strings.append(pstring + id2)
    for pstring in strings2:
        all_strings.append(id1 + pstring)
    return all_strings


def combinatorial_tensor_product(errs1: list[stim.PauliString], errs2: list[stim.PauliString]) -> list[stim.PauliString]:
    """Given a set of errors P_1, ..., P_m1 on a register with n1 qubits
    and Q_1, ..., Q_m2 on a register with n2 qubits, form the set
    P_1 otimes Q_1, ..., P_1 otimes Q_m1, P_2 otimes Q_1, ..., P_m1 otimes Q_m2."""

    all_errors = []
    for pj in errs1:
        for qj in errs2:
            all_errors.append(pj + qj)
    return all_errors


def increase_distance(
    code: StabilizerCode, d1: int, d2: int, d12: int, m: int, verbose: bool=False,
    solver_name: str="glucose3"
) -> tuple[list[stim.PauliString] | None, list[stim.PauliString]]:
    """Add m new stabilizers on m new qubits to increase the distance of a code.

    Arguments:
    code - The current stabilizer code.
    d1 - The maximum weight of strings we want to detect on register 1 (the existing code)
    d2 - The maximum weight we want to detect on register 2.
    d12 - The maximum weight of errors between the two registers. Set to zero for no cross-register errors.
    m - The number of new qubits in register 2.
    verbose - Whether to print information on the solver."""

    assert d12 != 1

    n = code.n
    # Enumerate all weights 1..d1 on the first register. Errors the original
    # stabilizers already detect are skipped cheaply inside
    # solve_multiple_stabilizers, but errors of weight below d1 that the
    # original code does NOT detect (possible whenever its distance is less
    # than d1) must still be constrained: previously only weight-d1 errors
    # were enumerated, which silently produced codes of distance d1 < the
    # requested d1+1 when the base code was too weak.
    errs1 = []
    for w in range(1, d1+1):
        errs1 += enumerate_errors(n, w)
    errs2 = []
    for w in range(1, d2+1):
        errs2 += enumerate_errors(m, w)
    # Enumerate errors between the two registers up to weight d12.
    cross_errors = []
    for w in range(1, d12):
        errs_c1 = enumerate_errors(n, w)
        errs_c2 = enumerate_errors(m, d12 - w)
        cross_errors += combinatorial_tensor_product(errs_c1, errs_c2)
    errs = register_tensor_product(errs1, errs2) + cross_errors
    return solve_multiple_stabilizers(code, errs, m, verbose=verbose, solver_name=solver_name), errs


def syndrome_formula(code: StabilizerCode, var_strings: list[VariableString], err: stim.PauliString) -> list[Formula]:
    """Given a code (existing + new stabilizers), derive a formula for the syndrome vector."""

    all_formulas = []
    for stabilizer in code.to_stim():
        if err.commutes(stabilizer):
            all_formulas.append(PYSAT_FALSE)
        else:
            all_formulas.append(PYSAT_TRUE)
    xs, zs = err.to_numpy()
    row = np.hstack((xs, zs))
    for var_string in var_strings:
        all_formulas.append(fixed_to_variable_commutation_constraint(row, var_string, False))
    return all_formulas


def syndrome_not_zero_formula(code: StabilizerCode, var_strings: list[VariableString], err: stim.PauliString) -> Formula:
    """A formula that evaluate to zero if the syndrome of an error is not zero."""

    syndrome_form = syndrome_formula(code, var_strings, err)
    return Neg(And(*[Neg(f) for f in syndrome_form]))


def vector_formula_equality(vec1: list[Formula], vec2: list[Formula]) -> Formula:
    """Given two vectors of formulas, generate a formula that evaluates to True if
    the two vectors are equal for some assignment."""

    assert len(vec1) == len(vec2)
    subformulas = []
    for f1, f2 in zip(vec1, vec2):
        subformulas.append(Neg(XOr(f1, f2)))
    return And(*subformulas)


def unique_syndrome_formula(code: StabilizerCode, var_strings: list[VariableString], errs: list[stim.PauliString]) -> Formula:
    """A formula that evaluates to True if an assignment of the variable strings
    makes it so that for every pair of errors, either the errors do not have the same (non-zero)
    syndrome or the two errors are equivalant up to a stabilizer and a phase. Let the errors
    be {E_1, ..., E_m} and the be H. It suffices to test
    (AND_{i=1,j<i}^m (snz(E_i E_j) OR member(E_i E_j, H)),
    where AND is a conjunction of multiple bits member(E, H) tests
    if the error E is in the group generated by the stabilizers in H, and
    snz(E, H) checks if the syndrome of E is not zero."""

    stabilizers = code.to_stim()
    subformulas = []
    for i in range(len(errs)):
        for j in range(i):
            product = errs[i] * errs[j]
            # If a fixed stabilizer anticommutes with E_i E_j, the syndrome of
            # the product is non-zero regardless of the variable strings, so
            # the pair constraint is trivially satisfied.
            if any(not product.commutes(stabilizer) for stabilizer in stabilizers):
                continue
            snz_ij = syndrome_not_zero_formula(code, var_strings, product)
            idx = i * len(errs) + j
            membership_formula, _ = group_memebership_formula(code, var_strings, product, idx)
            subformulas.append(Or(snz_ij, membership_formula))
    if len(subformulas) == 0:
        # Only one error was passed or all pairs are already distinguished.
        return PYSAT_TRUE
    else:
        return And(*subformulas)


def solve_to_correct_errors(
    code: StabilizerCode, errs: list[stim.PauliString], m: int,
    verbose: bool=False, solver_name: str="glucose3"
) -> list[stim.PauliString] | None:
    """Given a code and a set of errors, add m stabilizers and m extra qubits such that the set of errors is correctable."""

    n = code.n
    code.pad(m)
    n_prime = n + m
    builder = _CnfBuilder()
    cvar_strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(m)]
    padded_stabilizers = code.to_stim()
    code_rows = [stabilizer.to_numpy() for stabilizer in padded_stabilizers]
    # The new stabilizers must commute with the existing code.
    for cvs in cvar_strings:
        for row_xs, row_zs in code_rows:
            literals, constant = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(literals, constant, False)
    # Support on the new qubits.
    for cvs in cvar_strings:
        builder.add([
            v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])
            if not isinstance(v, bool)
        ])
    # All variable strings must mutually commute.
    for i in range(len(cvar_strings)):
        for j in range(i):
            literals, constant = _symplectic_terms(builder, cvar_strings[i], cvar_strings[j])
            builder.assert_parity(literals, constant, False)

    def add_nonzero_syndrome_or_member(err: stim.PauliString):
        """The error must have a non-zero syndrome or act trivially on the
        code space (be in the stabilizer group). Called for errors whose
        syndrome under the fixed stabilizers is zero, so only the variable
        strings can contribute syndrome bits."""

        err_xs, err_zs = err.to_numpy()
        or_clause = []
        for cvs in cvar_strings:
            literals, constant = _anticommute_terms(err_xs, err_zs, cvs)
            lit, _ = builder.parity_lit(literals, constant)
            if lit is not None:
                or_clause.append(lit)
        selector = builder.new_var()
        _group_membership_clauses(
            builder, selector, cvar_strings, code_rows, err_xs, err_zs, n_prime
        )
        or_clause.append(selector)
        builder.add(or_clause)

    # Every pair of errors must have distinct syndromes or differ by a
    # stabilizer; equivalently, E_i E_j has a non-zero syndrome or is in the
    # group. Pairs a fixed stabilizer already distinguishes are skipped.
    for i in range(len(errs)):
        for j in range(i):
            pair_product = errs[i] * errs[j]
            if any(not pair_product.commutes(stabilizer) for stabilizer in padded_stabilizers):
                continue
            add_nonzero_syndrome_or_member(pair_product)
    # Each error must also be distinguishable from the identity: it either has
    # a non-zero syndrome or acts trivially on the code space (is a
    # stabilizer). The pairwise constraints do not enforce this unless the
    # identity is explicitly included in errs.
    for err in errs:
        if any(not err.commutes(stabilizer) for stabilizer in padded_stabilizers):
            continue
        add_nonzero_syndrome_or_member(err)
    if verbose:
        print(f"{builder.num_vars} variables, {len(builder.clauses)} clauses.")
    start_time = perf_counter_ns()
    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    if not sat:
        warn("Solve did not succeed.")
    end_time = perf_counter_ns()
    if verbose:
        elapsed_time = abs(end_time - start_time)
        print(f"Solve finished in {elapsed_time:5.4e} ns.")
    if not sat:
        return None
    positives = set(lit for lit in g.get_model() if lit > 0)
    return [cvs.to_stim(positives) for cvs in cvar_strings]


def _zx_parity_zero(builder: _CnfBuilder, cvs1: _CnfVarString, cvs2: _CnfVarString):
    """Literals and constant parity of the inner product between Z and X parts of strings."""

    assert cvs1.n == cvs2.n

    literals = []
    constant = False
    for q in range(cvs1.n):
        a = cvs1.zs[q]
        c = cvs2.xs[q]
        if a is False or c is False:
            continue
        elif a is True and c is True:
            constant = not constant
        elif a is True:
            literals.append(c)
        elif c is True:
            literals.append(a)
        else:
            literals.append(builder.and_lit(a, c))
    return literals, constant


def solve_css(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString], m: int,
    k: int, k1: int, solver_name: str = "cadical300"
) -> tuple[bool, list[stim.PauliString], int, int]:
    """Create a CSS code from initial Z-type stabilizers. Errors that
    the original stabilizers already detect are satisfied for free and are
    skipped; the remaining errors must each anticommute with one of the new
    stabilizers (strict detection - no group-membership escape, so an error
    equal to a stabilizer makes the instance unsatisfiable).

    Arguments:
    stabilizers - The original stabilizers of the code.
    errors - The errors that should be detectable.
    m - The number of qubits to add.
    k1 - The number of logical qubits in the Z-type code.
    solver_name - The name of the solver to use.

    Returns:
    sat - Whether a solution was found.
    new_stabilizers - The stabilizers that are added to the code.
    num_vars - The number of variables in the problem.
    num_clauses - The number of clauses in the problem."""

    for stabilizer in stabilizers:
        mask = list(stabilizer)
        assert all([p in [0, 3] for p in mask]), f"Stabilizer {stabilizer} is not Z-type."

    n = max([len(stab) for stab in stabilizers])
    n_prime = n + m

    # k = n - len(stabilizers)
    assert k1 >= k

    old_rows = [(stab + stim.PauliString("_" * m)).to_numpy() for stab in stabilizers]
    builder = _CnfBuilder()
    num_new = n_prime - k - len(stabilizers)
    old_strings = [_CnfVarString.from_stim(stab + stim.PauliString("_" * m), n_prime, builder) for stab in stabilizers]
    strings = [_CnfVarString.fresh(n_prime, builder) for _ in range(num_new)]
    for cvs in strings:
        for row_xs, row_zs in old_rows:
            lits, const = _anticommute_terms(row_xs, row_zs, cvs)
            builder.assert_parity(lits, const, False)
        # Each new stabilizer must act on a new qubit, so it is not in the span of
        # the originals. Only applies when qubits are actually added (m > 0);
        # when m = 0 this would be an empty (unsatisfiable) clause.
        if n_prime > n:
            builder.add([v for q in range(n, n_prime) for v in (cvs.xs[q], cvs.zs[q])])
    for i in range(num_new):
        for j in range(i):
            lits, const = _symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for err in errors:
        # Already detected by the original code: satisfied for free.
        if any(not err.commutes(stab) for stab in stabilizers):
            continue
        err_xs, err_zs = err.to_numpy()
        or_clause = []
        for cvs in strings:
            lits, const = _anticommute_terms(err_xs, err_zs, cvs)
            lit, _ = builder.parity_lit(lits, const)
            if lit is not None:
                or_clause.append(lit)
        builder.add(or_clause)
    # Ensure that the first n+m-k1 stabilizers are Z-type
    # and the rest are X-type.
    for i, cvs in enumerate(old_strings + strings):
        if i < n_prime - k1:
            # This should be a Z-type string.
            for x in cvs.xs:
                builder.neg_literal(x)
        else:
            # This should be a Z-type string.
            for z in cvs.zs:
                builder.neg_literal(z)
    # Ensure that HxHz^T = 0.
    all_strings = old_strings + strings
    for i in range(n_prime - k1):
        for j in range(n_prime - k1, len(all_strings)):
            lits, const = _zx_parity_zero(builder, all_strings[i], all_strings[j])
            builder.assert_parity(lits, const, False)

    g = Solver(name=solver_name, bootstrap_with=builder.clauses)
    sat = g.solve()
    num_vars = builder.num_vars
    num_clauses = len(builder.clauses)
    if sat:
        positives = set(lit for lit in g.get_model() if lit > 0)
        new = [cvs.to_stim(positives) for cvs in strings]
        allst = [s + stim.PauliString("_" * m) for s in stabilizers] + new
        assert all(allst[i].commutes(allst[j]) for i in range(len(allst)) for j in range(i))
        assert all(any(not e.commutes(s) for s in allst) for e in errors)
        return sat, new, num_vars, num_clauses
    else:
        return sat, [], num_vars, num_clauses


def solve_css_any_split(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString], m: int,
    k: int, solver_name: str = "cadical300"
) -> tuple[bool, list[stim.PauliString], int]:
    """Build a CSS code without having to fix the rank split k1 in advance.

    solve_css needs k1, the number of logical qubits of the Z-type subcode, which
    fixes how the n+m-k checks are divided between Z-type and X-type. The valid
    range is k <= k1 <= n+m-len(stabilizers). This tries each value and returns the
    first that succeeds.

    Returns (sat, new_stabilizers, k1), where k1 is the split that worked (or None
    if no split admits a solution)."""
    n = max(len(stab) for stab in stabilizers)
    n_prime = n + m
    for k1 in range(k, n_prime - len(stabilizers) + 1):
        sat, new, _, _ = solve_css(stabilizers, errors, m, k, k1, solver_name=solver_name)
        if sat:
            return True, new, k1
    return False, [], None


if __name__ == "__main__":
    stabilizers = [stim.PauliString("ZZZZ")]
    n = 7
    errs = sum([enumerate_errors(n, w) for w in range(1, 3)], start=[])
    m = 3
    k = 1
    k1 = 4
    sat, stabilizers, *_ = solve_css(
        stabilizers, errs, m, k, k1,
        solver_name="glucose3"
    )
    assert sat
    for stabilizer in stabilizers:
        print(stabilizer)
