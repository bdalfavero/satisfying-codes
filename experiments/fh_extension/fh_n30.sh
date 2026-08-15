#!/bin/bash --login

#SBATCH --array=0-139
#SBATCH --time=40:00:00
#SBATCH --mem=20G
#SBATCH --job-name=fh-n30
#SBATCH --mail-user=dalfaver@msu.edu
#SBATCH --mail-type=ALL
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

module unload Python
module load Miniforge3
conda activate encoded

ns=()
ms=()
for n in {4..30..2}; do
	for m in {1..10}; do
		ns+=($n)
		ms+=($m)
	done
done

python ~/encoded-private-repo/experiments/sat/extension_timing/fh_individual.py ${ns[$SLURM_ARRAY_TASK_ID]} ${ms[$SLURM_ARRAY_TASK_ID]}
# echo ${ns[$SLURM_ARRAY_TASK_ID]} ${ms[$SLURM_ARRAY_TASK_ID]}
