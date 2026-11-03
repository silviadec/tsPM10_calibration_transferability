#!/bin/bash
#SBATCH --job-name=sr_1000iter
#SBATCH --account=dssc
#SBATCH --partition=EPYC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/u/dssc/sdecle00/Tesi_DeCleva/hpc_jobs/logs/sr_1000iter_%j.out
#SBATCH --error=/u/dssc/sdecle00/Tesi_DeCleva/hpc_jobs/logs/sr_1000iter_%j.err

set -euo pipefail
bash "$HOME/Tesi_DeCleva/hpc_jobs/run_sr.sh" 1000
