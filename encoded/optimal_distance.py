"""Maximum achievable distance for given (n, k).

discover_code answers "does an [[n,k,d]] code exist" for a fixed d. The optimal
question is "what is the largest d for which one exists." Feasibility is monotone
in d (a distance-d code also has distance d-1), so we search upward from d=1 and
stop at the first d that is infeasible; the previous d is the maximum.

Two facts shape the search:

  - The quantum Singleton bound, k <= n - 2(d-1), caps d at (n-k)//2 + 1. No code
    beats it, so the search never probes above it. A code that reaches the bound
    is optimal with no infeasibility proof needed.
  - Lazy solving is fast at finding codes but slow at proving none exist; eager
    solving is the reverse (it hands the solver the whole constraint set at
    once). So each distance is decided by racing a lazy and an eager solve and
    taking whichever concludes first.

Proving infeasibility is genuinely hard, so the result is honest about it: it
reports the largest distance confirmed achievable, the smallest proven
infeasible (if any), and the bound. When those pin the value it is exact;
otherwise the achievable distance is a certified lower bound.
"""

import multiprocessing as mp
import resource
from time import monotonic
from typing import NamedTuple

from encoded.sat import _discover_code_xor, discover_code

CAP_GB = 4.0  # memory cap for the eager worker, which can be large at high d


def singleton_bound(n: int, k: int) -> int:
    """Largest distance allowed by the quantum Singleton bound k <= n - 2(d-1)."""
    return (n - k) // 2 + 1


class MaxDistance(NamedTuple):
    n: int
    k: int
    achievable: int           # largest d proven SAT
    infeasible: int | None    # smallest d proven UNSAT, if any
    bound: int                # quantum Singleton bound
    exact: int | None         # the distance, when it is pinned down
    code: list                # stabilizers achieving `achievable`


# The race strategies, each good at a different outcome/regime:
#   lazy   - lazy + maplecm, fast at finding a code at low distance
#   xor    - native-XOR CryptoMiniSat, fast at finding a code at high distance
#   eager  - eager + cadical, fast at proving no code exists
_STRATEGIES = ("lazy", "xor", "eager")


def _worker(n: int, k: int, d: int, strategy: str, queue, max_weight=None) -> None:
    try:
        if strategy == "lazy":
            sat, code, *_ = discover_code(n, k, d, lazy=True, max_weight=max_weight)
        elif strategy == "xor":
            sat, code, *_ = _discover_code_xor(n, k, d)
        else:
            resource.setrlimit(resource.RLIMIT_AS, (int(CAP_GB * 1024**3),) * 2)
            sat, code, *_ = discover_code(n, k, d, lazy=False, solver_name="cadical195",
                                          max_weight=max_weight)
        queue.put((sat, code))
    except Exception:        # eager OOM (MemoryError) or any solver failure
        queue.put((None, None))


def feasible(n: int, k: int, d: int, timeout: float | None = None, max_weight=None):
    """Decide whether an [[n,k,d]] code exists, racing the solve strategies.

    With max_weight set the code must be qLDPC (bounded check weight); the
    native-XOR strategy does not support that bound, so it is dropped (qLDPC
    distances are low, so lazy + eager suffice). Returns ("sat", stabilizers),
    ("unsat", []), or ("unknown", None) on timeout."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    strategies = _STRATEGIES if max_weight is None else ("lazy", "eager")
    procs = [ctx.Process(target=_worker, args=(n, k, d, strategy, queue, max_weight))
             for strategy in strategies]
    for p in procs:
        p.start()
    deadline = None if timeout is None else monotonic() + timeout
    out = ("unknown", None)
    try:
        for _ in range(len(procs)):
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            sat, code = queue.get(timeout=remaining)
            if sat is None:           # a worker errored/OOMed; wait for the other
                continue
            out = ("sat", code) if sat else ("unsat", [])
            break
    except Exception:                 # queue.Empty: timed out
        pass
    for p in procs:
        p.terminate()
        p.join()
    return out


def max_distance(n: int, k: int, timeout: float | None = 120.0,
                 max_weight=None) -> MaxDistance:
    """Largest distance achievable for an [[n,k,*]] code.

    Searches d = 1, 2, ... up to the Singleton bound, deciding each with
    `feasible`. `timeout` bounds each decision; if a decision is unknown the
    search stops and `achievable` is reported as a certified lower bound.
    With max_weight set, the codes must be qLDPC (bounded check weight)."""
    assert k < n
    bound = singleton_bound(n, k)
    achievable, infeasible, code = 0, None, []
    for d in range(1, bound + 1):
        status, c = feasible(n, k, d, timeout, max_weight)
        if status == "sat":
            achievable, code = d, c
        elif status == "unsat":
            infeasible = d
            break
        else:                          # unknown: cannot determine higher d
            break
    # exact when the bound is reached (nothing higher can exist) or the next
    # distance was proven infeasible.
    exact = achievable if (achievable == bound or infeasible == achievable + 1) else None
    return MaxDistance(n, k, achievable, infeasible, bound, exact, code)


if __name__ == "__main__":
    import sys
    n, k = int(sys.argv[1]), int(sys.argv[2])
    r = max_distance(n, k)
    exact = f"exactly {r.exact}" if r.exact is not None else f">= {r.achievable}"
    print(f"[[{n},{k},d]]: distance {exact} (Singleton bound {r.bound})")
    if r.code:
        print("achieving code:")
        for s in r.code:
            print(" ", s)
