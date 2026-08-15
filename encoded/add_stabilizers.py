from typing import Optional
from collections.abc import Collection
from warnings import warn
import itertools
import functools
from random import randrange, seed, sample
from copy import deepcopy
import numpy as np
import stim
from encoded.decompose_operators import generators_to_matrix
from encoded.binary_linalg import _boolean_rref, enumerate_all_solutions

def metric_tensor(nq: int) -> np.ndarray:
    id_nq = np.eye(nq).astype(bool)
    zeros_nq = np.zeros((nq, nq)).astype(bool)
    return np.vstack((
        np.hstack((zeros_nq, id_nq)),
        np.hstack((id_nq, zeros_nq))
    ))


def _form_linear_system(generators: list[stim.PauliString], errors: list[stim.PauliString]) -> tuple[np.ndarray, np.ndarray]:
    """Form the linear system that requires the new generator to commute with the existing
    generators and anticommute with the given errors."""

    max_nq_gen = max([len(gen) for gen in generators])
    max_nq_err = max([len(err) for err in errors])
    max_nq = max(max_nq_gen, max_nq_err)

    generator_matrix = generators_to_matrix(generators, max_nq=max_nq)
    error_matrix = generators_to_matrix(errors, max_nq=max_nq)
    try:
        pstring_matrix = np.hstack((generator_matrix, error_matrix))
    except ValueError as e:
        print("Failed on the hstack.")
        print("generators=")
        for gen in generators:
            print(gen)
        print("errors=")
        for err in errors:
            print(err)
        print("generator_matrix=")
        print(generator_matrix)
        print(f"with shape {generator_matrix.shape}")
        print("error_matrix=")
        print(error_matrix)
        print(f"with shape {error_matrix.shape}")
        raise e
    nq = max([len(ps) for ps in generators + errors])
    lamb = metric_tensor(nq)
    A = pstring_matrix.T @ lamb
    b = np.array([False] * len(generators) + [True] * len(errors))
    return A, b


def add_stabilizer(
    generators: list[stim.PauliString], errors: list[stim.PauliString], extra_support: Optional[stim.PauliString]=None,
    verbose: bool=False, choose_solution_randomly: bool=False
) -> list[stim.PauliString]:
    """Add a stabilizer to the code given a set of errors the new stabilizer should anticommute with.

    Arguments:
    generators - Generators of the current code.
    errors - The errors that the new stabilizer should anticommute with.
    extra_suport - If None, no support is added on extra qubit. Otherwise, we add the Pauli to the new stabilizer.
    verbose - Whether to print information while solving the system.
    choose_solution_randomly - Whether to choose one of the solutions randomly (True) or choose the
    solution with the lowest Pauli weight (False). Defaults to False."""

    A, b = _form_linear_system(generators, errors)
    if verbose:
        print("A=\n", A)
        print("b=\n", b)
    A_rref, b_rref = _boolean_rref(A, b)
    if verbose:
        print("A_rref=\n", A_rref)
        print("b_rref=\n", b_rref)
    solutions = enumerate_all_solutions(A_rref, b_rref)
    candidate_strings = []
    for x in solutions:
        xs = x[:x.size // 2]
        zs = x[(x.size // 2):]
        pstring = stim.PauliString.from_numpy(xs=xs, zs=zs)
        candidate_strings.append(pstring)
    if choose_solution_randomly:
        new_generator = candidate_strings[randrange(0, len(candidate_strings))]
    else:
        new_generator = min(candidate_strings, key=lambda ps: ps.weight)
    if extra_support is not None:
        new_generator += extra_support
        # Add identity to all the original generators.
        id_extra = stim.PauliString("I" * len(extra_support))
        old_generators = [gen + id_extra for gen in generators]
    else:
        old_generators = deepcopy(generators)
    for err in errors:
        assert not new_generator.commutes(err), f"[{new_generator}, {err}] = 0"
    new_generators = old_generators + [new_generator]
    return new_generators


def generate_stabilizer_elements(generators: list[stim.PauliString]) -> list[stim.PauliString]:
    nq = max([len(ps) for ps in generators])
    elements = []
    for string in itertools.chain.from_iterable(itertools.combinations(generators, r) for r in range(len(generators) + 1)):
        elements.append(
            functools.reduce(lambda a, b: a * b, string, stim.PauliString("_" * nq))
        )
    return elements


def stim_strings_equal_up_to_phase(ps_a: stim.PauliString, ps_b: stim.PauliString) -> bool:
    return list(ps_a) == list(ps_b)


# TODO Replace this with a function that attempts to solve the system of equations.
def test_group_membership(operator: stim.PauliString, generators: list[stim.PauliString]) -> bool:
    """Test if the operator belongs to the group with the given generators."""

    # If we pass in an operator that is too shot, add identities to the end.
    nq = max([len(gen) for gen in generators])
    if len(operator) < nq:
        new_operator = operator + stim.PauliString("_" * (nq - len(operator)))
    else:
        new_operator = operator

    equality_tests = []
    for ps in generate_stabilizer_elements(generators):
        test = stim_strings_equal_up_to_phase(new_operator, ps)
        equality_tests.append(test)
    return any(equality_tests)


def knill_laflamme_cost_function(generators: list[stim.PauliString], errors: list[float], weights: list[float]) -> float:
    """Cost function from the RL paper."""

    total_loss = 0.
    for weight, err in zip(weights, errors):
        anticommutation_tests = [not gen.commutes(err) for gen in generators]
        in_stabilizer_group = test_group_membership(err, generators)
        if any(anticommutation_tests) or in_stabilizer_group:
            # The error is correctable, so K_mu = 1.
            total_loss -= weight
    return total_loss


def knill_laflamme_correctable_cost_function(generators: list[stim.PauliString], errors: list[float], weights: list[float]) -> float:
    """Check pairs of errors."""

    total_loss = 0.
    for weight1, err1 in zip(weights, errors):
        for weight2, err2 in zip(weights, errors):
            weight = weight1 * weight2
            err = err1 * err2
            anticommutation_tests = [not gen.commutes(err) for gen in generators]
            in_stabilizer_group = test_group_membership(err, generators)
            if any(anticommutation_tests) or in_stabilizer_group:
                # The error is correctable, so K_mu = 1.
                total_loss -= weight
    return total_loss


def get_uncorrectable_errors(generators: list[stim.PauliString], errors: list[stim.PauliString]) -> list[stim.PauliString]:
    """Get the products of errors that the code cannot correct."""

    uncorrectable_errs = []
    for i, e_i in enumerate(errors):
        for j, e_j in enumerate(errors):
            e = e_i * e_j
            anti_commute_tests = [not e.commutes(g) for g in generators]
            in_group = test_group_membership(e, generators)
            if not (any(anti_commute_tests) or in_group):
                uncorrectable_errs.append(e)
    return uncorrectable_errs


def build_code_randomly(
    generators: list[stim.PauliString], errors: list[stim.PauliString], extra_support: Optional[stim.PauliString]=None,
    max_iter: int = 1_000, seed_val: int=137, errors_per_round=1
) -> list[stim.PauliString]:
    """Build a code by randomly picking the error(s) that the new stabilizer will anticommute with."""

    seed(seed_val)
    new_generators = deepcopy(generators)
    uncorrectables = get_uncorrectable_errors(new_generators, errors)
    iters = 0
    while len(uncorrectables) != 0:
        # i = randrange(len(uncorrectables))
        inds = sample(range(len(uncorrectables)), errors_per_round)
        errs = [uncorrectables[i] for i in inds]
        new_generators = add_stabilizer(new_generators, errs, extra_support=extra_support, verbose=False)
        # print("New stabilizer:", new_generators[-1])
        uncorrectables = get_uncorrectable_errors(new_generators, errors)
        # If there are now more qubits in the stabilizers than the erros, add qubits to the errors.
        nq = max(len(gen) for gen in new_generators)
        for i in range(len(uncorrectables)):
            if len(uncorrectables[i]) < nq:
                uncorrectables[i] += stim.PauliString("_" * (nq - len(uncorrectables[i])))
        iters += 1
        if iters > max_iter:
            warn(f"Exceeded max iterations ({max_iter}).")
            break
    return new_generators


def prune_duplicate_pauli_strings(strings: list[stim.PauliString]) -> list[stim.PauliString]:
    """stim.PauliString objects are not hashable, so you can't make a set of them. This function
    removed duplicated from the list."""

    new_strings = []
    for pstring in strings:
        if not any([pstring == ps for ps in new_strings]):
            new_strings.append(pstring)
    return new_strings


def all_new_codes_for_errors(
    generators: Collection[stim.PauliString], errors: list[stim.PauliString],
    extra_support: Optional[stim.PauliString] = None
) -> list[stim.PauliString]:
    """Given a code and a set of errors to correct, enumerate all new stabilizers that we could add."""

    A, b = _form_linear_system(generators, errors)
    A_rref, b_rref = _boolean_rref(A, b)
    solutions = enumerate_all_solutions(A_rref, b_rref)
    candidate_strings = []
    for x in solutions:
        xs = x[:x.size // 2]
        zs = x[(x.size // 2):]
        pstring = stim.PauliString.from_numpy(xs=xs, zs=zs)
        candidate_strings.append(pstring)
    new_codes = []
    for new_generator in candidate_strings:
        if extra_support is not None:
            new_generator += extra_support
            # Add identity to all the original generators.
            id_extra = stim.PauliString("I" * len(extra_support))
            old_generators = [gen + id_extra for gen in generators]
        else:
            old_generators = deepcopy(generators)
        for err in errors:
            assert not new_generator.commutes(err), f"[{new_generator}, {err}] = 0"
        new_generators = old_generators + [new_generator]
        new_codes.append(new_generators)
    return new_codes


def random_depth_first_search(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString],
    extra_support: Optional[stim.PauliString]=None,
    steps: int = 1, max_tries: int = 10, seed_val: int=137
) -> list[stim.PauliString]:
    """Do a depth-first search, at each step picking a random error to anticommute with
    and a random stabilizer from the list of systems of equations.

    Arguments:
    stabilizer - The initial stabilizers of the code.
    errors - The errors the new code should correct.
    steps - The number of new stabilizers to add.
    max_tries - The number of times to randomly descend down the tree.
    seed_val - Value for seeding RNG."""

    seed(seed_val)

    best_code = deepcopy(stabilizers)
    best_num_uncorredtable = len(get_uncorrectable_errors(stabilizers, errors))

    for i in range(max_tries):
        # print(f"On try {i}.")
        temp_stabilizers = deepcopy(stabilizers)
        for j in range(steps):
            # print(f"On step {j}.")
            # for stab in temp_stabilizers:
            #     print(stab)
            uncorrectables = get_uncorrectable_errors(temp_stabilizers, errors)
            # print(f"Code has {len(uncorrectables)} uncorrectable errors.")
            if len(uncorrectables) == 0:
                break
            new_err = uncorrectables[randrange(0, len(uncorrectables))]
            temp_stabilizers = add_stabilizer(
                temp_stabilizers, [new_err], extra_support=extra_support, choose_solution_randomly=True
            )
        uncorrectables = get_uncorrectable_errors(temp_stabilizers, errors)
        if len(uncorrectables) < best_num_uncorredtable:
            best_code = deepcopy(temp_stabilizers)
            best_num_uncorredtable = len(uncorrectables)
    return best_code


class StabilizerCode:
    """A stabilizer code is defined as a list of its stabilizers. This is just here so we can hash
    codes as objects to put them on a graph, since stim.PauliString objects are not serializable."""

    def __init__(self, stabilizers: list[stim.PauliString]):
        self.stabilizers = stabilizers

    def __repr__(self):
        return ";".join([str(ps) for ps in self.stabilizers])

    def __hash__(self):
        return hash(repr(self))


def depth_first_with_backtracking(
    stabilizers: list[stim.PauliString], errors: list[stim.PauliString],
    extra_support: Optional[stim.PauliString]=None,
    steps: int = 1, max_tries: int = 10, seed_val: int=137
) -> list[stim.PauliString]:
    """Construct a quantum code for some errors given the initial set of stabilizers using
    a depth-first search of the tree of solutions. If the bottom of the tree is reached but not all errors are
    correctable, then we start to go up the tree and choose a different path down."""

    seed(seed_val)

    best_code = deepcopy(stabilizers)
    best_num_uncorredtable = len(get_uncorrectable_errors(stabilizers, errors))

    for i in range(max_tries):
        temp_stabilizers = deepcopy(stabilizers)
        for j in range(steps):
            uncorrectables = get_uncorrectable_errors(temp_stabilizers, errors)
            if len(uncorrectables) == 0:
                break
            new_err = uncorrectables[randrange(0, len(uncorrectables))]
            temp_stabilizers = add_stabilizer(
                temp_stabilizers, [new_err], extra_support=extra_support, choose_solution_randomly=True
            )
        uncorrectables = get_uncorrectable_errors(temp_stabilizers, errors)
        if len(uncorrectables) < best_num_uncorredtable:
            best_code = deepcopy(temp_stabilizers)
            best_num_uncorredtable = len(uncorrectables)
    return best_code


if __name__ == "__main__":
    stabilizers = [stim.PauliString("ZZ")]
    errors = [stim.PauliString("X_"), stim.PauliString("_X")]
    new_stabilizers = random_depth_first_search(
        stabilizers, errors, extra_support=stim.PauliString("Z"),
        steps=1
    )
    for stab in new_stabilizers:
        print(stab)
