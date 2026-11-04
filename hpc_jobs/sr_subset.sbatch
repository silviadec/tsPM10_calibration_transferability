#!/usr/bin/env bash
#SBATCH --job-name=sr_subset
#SBATCH --account=dssc
#SBATCH --partition=EPYC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=1
#SBATCH --output=/u/dssc/sdecle00/Tesi_DeCleva_subsets/hpc_jobs/logs/subset_%A_%a.out
#SBATCH --error=/u/dssc/sdecle00/Tesi_DeCleva_subsets/hpc_jobs/logs/subset_%A_%a.err

set -euo pipefail

SUBSET="${SUBSET:-warm_months}"
TRAIN_SITE="${TRAIN_SITE:-volontari}"
ITERATIONS="${ITERATIONS:-300}"
export PROJECT_DIR="$HOME/Tesi_DeCleva_subsets"

bash "$PROJECT_DIR/hpc_jobs/run_subset_sr.sh" \
  "$SUBSET" "$TRAIN_SITE" "$ITERATIONS" "$SLURM_ARRAY_TASK_ID"
