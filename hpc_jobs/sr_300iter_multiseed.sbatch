#!/bin/bash
#SBATCH --job-name=sr_300iter_multi
#SBATCH --account=dssc
#SBATCH --partition=EPYC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=2-10%2
#SBATCH --output=/u/dssc/sdecle00/Tesi_DeCleva/hpc_jobs/logs/sr_300_%A_%a.out
#SBATCH --error=/u/dssc/sdecle00/Tesi_DeCleva/hpc_jobs/logs/sr_300_%A_%a.err

set -euo pipefail
bash "$HOME/Tesi_DeCleva/hpc_jobs/run_sr.sh" 300 "$SLURM_ARRAY_TASK_ID"
