# Satisfying codes

## Installation

To install with pip, run
```
pip install -e .
```
in the current directory. To use uv, run
```
uv pip install -e .
```

## Replicating results

The code for the Fermi-Hubbard experiment with logical operations is in `experiments/fh_ops/`. Run `fh_realistic_noise.py` and `fh_simple_noise.py` to produce the CSV files, then use `plots.ipynb` to produce the figures.

The code for testing extension of the Fermi-Hubbard code is in `experiments/fh_extension`. The Slurm scripts `fh_inidividual_n48.sh`, `fh_individual_n100.sh`, and `fh_n30.sh` will produce the data in directory `fh_data_new`. Then `plots_fh.ipynb` will produce the plots. Note that the data must be in the proper directory.

The demo of tailoring to biased noise with MAX-SAT is in `experiments/maxsat`. Run maxsat_tailoring_plot.py` to produce `maxsat_tailoring_output.pkl`, then use `plots_tailoring.ipynb` to produce the plots.

To sample surface codes, use the code in `experiments/surface`. The Slurm script `bss_samplsample_slurm.sh` produces the samples, and the Slurm script `bss_eval_slurm.sh` then runs the memory experiment for all sampled code. The resulting data are sotred in `data/` and `surface_analysis.ipynb` produces the plots. The script `surface_codes.json` is needed to convert the pickled codes into a JSON file. The file `bias_sampled_lers.csv` is produced by `css_xzzx_performance.py`.