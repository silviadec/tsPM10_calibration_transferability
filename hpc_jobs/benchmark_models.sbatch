#!/bin/bash
#SBATCH --job-name=cocal_bench
#SBATCH --account=dssc
#SBATCH --partition=EPYC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/u/dssc/sdecle00/Tesi_DeCleva_experiments/hpc_jobs/logs/bench_%A_%a.out
#SBATCH --error=/u/dssc/sdecle00/Tesi_DeCleva_experiments/hpc_jobs/logs/bench_%A_%a.err
set -euo pipefail
export PROJECT_DIR="$HOME/Tesi_DeCleva_experiments"
bash "$PROJECT_DIR/hpc_jobs/run_benchmarks.sh" "$1" "$2" "$3" "$4" "$SLURM_ARRAY_TASK_ID"
