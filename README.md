# Qodesign

Companion repository for the paper *Satisfying Quantum Codes: Physics-Informed
and Hardware-Aware Code Design with SAT Solvers*
([arXiv:2608.23460](https://arxiv.org/abs/2608.23460)). The
`qodesign` package formulates quantum code discovery and extension as Boolean
satisfiability problems; the `experiments/` directory contains the scripts and
notebooks that produce the data and figures in the paper.

## Installation

```
pip install -e .
```

or, with uv,

```
uv pip install -e .
```

The plotting and analysis dependencies used by the notebooks are optional:

```
pip install -e ".[experiments]"
```

## Quickstart

Ask the solver for a [[5, 1, 3]] code (the smallest code correcting an
arbitrary single-qubit error):

```python
from qodesign.sat import discover_code

sat, stabilizers, num_vars, num_clauses = discover_code(n=5, k=1, d=3)
for s in stabilizers:
    print(s)
```

This solves in well under a second and prints a stabilizer group such as

```
+YXYY_
+YZ_ZZ
+X_YZY
+YYX_Y
```

(solutions are not unique). Infeasible parameters come back as UNSAT rather
than hanging: `discover_code(n=4, k=1, d=3)` returns `sat=False`, a proof that
no [[4, 1, 3]] code exists. Sweeping the number of errors the code must handle
traces out a SAT-UNSAT phase transition, with the hardest instances at the
boundary:

![SAT probability and solve time across the [[4,1]] code-design phase
transition](docs/phase_transition_4_1_4.png)

## Layout

| Path | Contents |
|---|---|
| `qodesign/` | The package: SAT formulations (`sat.py`), stabilizer codes (`stabilizer_code.py`), exact code distance (`code_distance.py`), surface-code sampling and exact maximum-likelihood decoding (`surface_sampling.py`), state preparation and noisy simulation (`prep_circuit.py`, `circuit_noise.py`, `error_detection.py`) |
| `tests/` | Test suite (`pytest tests/`) |
| `experiments/fh_ops/` | Fermi-Hubbard logical-operations experiment |
| `experiments/fh_extension/` | Fermi-Hubbard code extension and timing |
| `experiments/maxsat/` | MAX-SAT bias tailoring |
| `experiments/surface/` | Surface-like code sampling and memory experiments |
| `experiments/phase_transition/` | SAT-UNSAT phase transition study |

## Replicating results

### Fermi-Hubbard logical operations (`experiments/fh_ops/`)

Run `fh_simple_noise.py` and `fh_realistic_noise.py` to produce the CSV files,
then `plots.ipynb` to produce the figures.

### Fermi-Hubbard code extension (`experiments/fh_extension/`)

The Slurm scripts `fh_individual_n48.sh`, `fh_individual_n100.sh`, and
`fh_n30.sh` produce the data in `fh_data_new/` (they submit array jobs running
`fh_individual.py`; adjust the `#SBATCH` account and mail directives for your
cluster). `plots_fh.ipynb` then produces the plots. The notebook reads from
`fh_data_new/`, so leave the output directory as the scripts write it.

### MAX-SAT bias tailoring (`experiments/maxsat/`)

Run `maxsat_tailoring_plot.py` to produce `maxsat_tailoring_output.pkl`, then
`plots_tailoring.ipynb` to produce the plots.

### Surface-like code sampling (`experiments/surface/`)

The Slurm script `bss_sample_slurm.sh` samples codes with `bss_sampling.py`,
writing `surface_codes.pkl`. Convert the pickled codes to JSON with
`convert_stabilizers.py`, which writes `surface_codes.json`. The Slurm script
`bss_eval_slurm.sh` then runs the memory experiment for every sampled code with
`bss_eval.py`, storing results in `data/`. The CSS and XZZX reference curves in
`bias_sampled_lers.csv` come from `css_xzzx_performance.py`. Finally,
`surface_analysis.ipynb` produces the plots.

### SAT-UNSAT phase transition (`experiments/phase_transition/`)

`phase_transition_parallel.py` generates random code-design instances over a
grid of (n, k, w) and records the satisfiability and solver runtime per
instance, parallelized over all cores; edit the parameter ranges in its
`__main__` block to select the sweep. It writes
`phase_transition_results_final.csv`. The analysis notebooks read the combined
results from `data/random_code_design.csv`, so place (or symlink) the output
there before running them:

1. `phase_transition.ipynb` produces the per-parameter transition curves and
   the runtime panels.
2. `phase_transition_data_collapse.ipynb` fits the logistic transitions,
   performs the model selection for the critical-point scaling, and produces
   the predicted-versus-observed and data-collapse figures. Its intermediate
   CSV outputs (`all_logistic_fits.csv`, `final_scaling_parameters.csv`, and
   related files) are written alongside the notebook.
3. `bound_rate.ipynb` produces the phase diagram against the
   Gilbert-Varshamov and Singleton bounds.

`finding_codes_script.py` and `finding_codes.ipynb` run the related
code-existence sweeps at fixed distance; `surface_critical_value.py` evaluates
the fitted critical-point model at surface-code parameters.

## Tests

```
pytest tests/
```

## Citing

If you use this code, cite the paper:

```bibtex
@misc{dalfavero2026satisfying,
  title={Satisfying Quantum Codes: Physics-Informed and Hardware-Aware Code Design with SAT Solvers},
  author={DalFavero, Ben and Watkins, William M. and LaBorde, Margarite L. and Russo, Vincent and Egger, Ethan and Quiroz, Gregory and LaRose, Ryan},
  year={2026},
  eprint={2608.23460},
  archivePrefix={arXiv},
  primaryClass={quant-ph}
}
```

## License

Apache 2.0.
