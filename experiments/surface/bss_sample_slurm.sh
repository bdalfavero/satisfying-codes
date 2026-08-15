#!/bin/bash --login

#SBATCH --time=04:00:00
#SBATCH --mem=10G
#SBATCH --job-name=bss-sample
#SBATCH --mail-user=dalfaver@msu.edu
#SBATCH --mail-type=ALL
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module restore conda-modules
conda activate encoded

python ~/encoded-private-repo/experiments/sat/bss_sampling.py 10000 --output-fname=surface_codes.pkl
