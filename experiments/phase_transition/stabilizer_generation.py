import numpy as np
import stim

N = 10  # Number of physical qubits
NUM_ERRS = 5
NUM_CANDIDATES = 20

errs = []
while len(errs) < NUM_ERRS:
    eps = np.random.rand(2 * N) > 0.5  # BS form of error
    xs = eps[:N]
    zs = eps[N:]
    err = stim.PauliString.from_numpy(xs=xs, zs=zs)
    if err not in errs:
        errs.append(err)

print("Errors:")
for err in errs:
    print(err)

candidates = []
while len(candidates) < NUM_CANDIDATES:
    eps = np.random.rand(2 * N) > 0.5  # BS form of error
    xs = eps[:N]
    zs = eps[N:]
    candidate = stim.PauliString.from_numpy(xs=xs, zs=zs)
    if candidate not in candidates:
        candidates.append(candidate)

print("Candidates:")
for candidate in candidates:
    print(candidate)

b = np.zeros((len(candidates), len(errs)), dtype=bool)
for i, candidate in enumerate(candidates):
    for j, err in enumerate(errs):
        b[i, j] = candidate.commutes(err)
print("b=")
print(b)
