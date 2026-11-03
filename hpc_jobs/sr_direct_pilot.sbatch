#!/bin/bash
#SBATCH --job-name=sr_direct_pilot
#SBATCH --account=dssc
#SBATCH --partition=EPYC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=1
#SBATCH --output=/u/dssc/sdecle00/Tesi_DeCleva_experiments/hpc_jobs/logs/sr_direct_%A_%a.out
#SBATCH --error=/u/dssc/sdecle00/Tesi_DeCleva_experiments/hpc_jobs/logs/sr_direct_%A_%a.err

set -euo pipefail
export PROJECT_DIR="$HOME/Tesi_DeCleva_experiments"
bash "$PROJECT_DIR/hpc_jobs/run_sr.sh" 300 "$SLURM_ARRAY_TASK_ID" direct
