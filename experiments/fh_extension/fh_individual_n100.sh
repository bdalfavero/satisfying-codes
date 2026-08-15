#!/bin/bash --login

#SBATCH --array=1-20
#SBATCH --time=60:00:00
#SBATCH --mem=60G
#SBATCH --job-name=fh-individual-n100
#SBATCH --mail-user=dalfaver@msu.edu
#SBATCH --mail-type=ALL
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

module unload Python
module load Miniforge3
conda activate encoded

python ~/encoded-private-repo/experiments/sat/extension_timing/fh_individual.py 100 $SLURM_ARRAY_TASK_ID
