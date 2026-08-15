"""Representation of a rotated surface code. See https://errorcorrectionzoo.org/c/rotated_surface"""

import stim
import networkx as nx

def dict_to_pstring(pauli_dict: dict[int, str], n: int) -> stim.PauliString:
    """Convert a dictionary mapping integers to Pauli operators
    into a Pauli string. All unspecified Paulis will be I.
    Indices start at zero.
    For example:
    {1: 'X', 3: 'Y'}, n=4 -> IXIY."""

    for key, _ in pauli_dict.items():
        assert key < n

    chars = []
    for i in range(n):
        if i in pauli_dict.keys():
            assert pauli_dict[i] in ["X", "Y", "Z"]
            chars.append(pauli_dict[i])
        else:
            chars.append("I")
    return stim.PauliString("".join(chars))


class SurfaceCode:

    def __init__(self, d: int):
        assert d % 2 != 0, "Implemented only for odd distance."

        self.d = d
        self.n = d ** 2
        self.k = 1
        self._graph = nx.grid_2d_graph(d, d)
        self._intialize_stabilizers()

    @property
    def stabilizers(self):
        return self._stabilizers

    def _intialize_stabilizers(self):
        self._stabilizers = []
        for node in self._graph.nodes:
            # Build the stabilizer that has this qubit
            # as its north-west corner.
            i, j = node # (row, column)
            if (i != self.d - 1) and (j != self.d - 1):
                if i % 2 == 0:
                    if j % 2 == 0:
                        pauli = "X"
                    else:
                        pauli = "Z"
                else:
                    if j % 2 == 0:
                        pauli = "Z"
                    else:
                        pauli = "X"
                this_idx = self._grid_indices_to_linear_index(i, j)
                east_idx = self._grid_indices_to_linear_index(i, j+1)
                south_idx = self._grid_indices_to_linear_index(i+1, j)
                se_idx = self._grid_indices_to_linear_index(i+1, j+1)
                pauli_dict = {idx: pauli for idx in [this_idx, south_idx, east_idx, se_idx]}
                self._stabilizers.append(dict_to_pstring(pauli_dict, self.n))
            # If we are in the first row, there is a weight-two Z check if j is even.
            if (i == 0) and j % 2 == 0 and j != self.d - 1:
                pauli = "Z"
                this_idx = self._grid_indices_to_linear_index(i, j)
                east_idx = self._grid_indices_to_linear_index(i, j+1)
                pauli_dict = {idx: pauli for idx in [this_idx, east_idx]}
                self._stabilizers.append(dict_to_pstring(pauli_dict, self.n))
            # If we are in the last row, there is a weight-two Z check if j is even.
            if (i == self.d-1) and j % 2 != 0 and j != self.d - 1:
                pauli = "Z"
                this_idx = self._grid_indices_to_linear_index(i, j)
                east_idx = self._grid_indices_to_linear_index(i, j+1)
                pauli_dict = {idx: pauli for idx in [this_idx, east_idx]}
                self._stabilizers.append(dict_to_pstring(pauli_dict, self.n))
            # If we are in the first column, there is a weight-two X check if i is odd.
            if j == 0 and i % 2 != 0:
                pauli = "X"
                this_idx = self._grid_indices_to_linear_index(i, j)
                south_idx = self._grid_indices_to_linear_index(i+1, j)
                pauli_dict = {idx: pauli for idx in [this_idx, south_idx]}
                self._stabilizers.append(dict_to_pstring(pauli_dict, self.n))
            # If we are in the last column, there is a weight-two X check if i is even.
            if j == self.d - 1 and i % 2 == 0 and i != self.d - 1:
                pauli = "X"
                this_idx = self._grid_indices_to_linear_index(i, j)
                south_idx = self._grid_indices_to_linear_index(i+1, j)
                pauli_dict = {idx: pauli for idx in [this_idx, south_idx]}
                self._stabilizers.append(dict_to_pstring(pauli_dict, self.n))

    def _grid_indices_to_linear_index(self, i: int, j: int) -> int:
        """Convert the (i,j) indices from the networkx graph to linear indices
        following a row-major order."""

        assert i < self.d
        assert j < self.d
        return i * self.d + j

if __name__ == "__main__":
    d = 3
    code = SurfaceCode(d)
    for stabilizer in code.stabilizers:
        print(stabilizer)
