#!/bin/bash --login

#SBATCH --array=0-9
#SBATCH --time=05:00:00
#SBATCH --mem=12G
#SBATCH --job-name=bss-eval
#SBATCH --mail-user=dalfaver@msu.edu
#SBATCH --mail-type=ALL
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

TOTAL_CODES=10000

set -e

module restore conda-modules
conda activate encoded

read -r start end <<< $(./start_end.pl $TOTAL_CODES 10 $SLURM_ARRAY_TASK_ID)
# echo $SLURM_ARRAY_JOB_ID, $SLURM_ARRAY_TASK_ID, $start, $end
python ~/encoded-private-repo/experiments/sat/bss_eval.py surface_codes.pkl output_${SLURM_ARRAY_TASK_ID}.csv --start=$start --end=$end
