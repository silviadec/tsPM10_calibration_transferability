#!/bin/bash
set -euo pipefail

ITERATIONS="$1"
SEED_INDEX="${2:-1}"

PROJECT="$HOME/Tesi_DeCleva"
RUN_ID="test_sr_${ITERATIONS}iter_orfeo_seed${SEED_INDEX}"
WORK="$PROJECT/hpc_runs/${RUN_ID}_${SLURM_JOB_ID}"

# Vlaidate parameters
if ! [[ "$SEED_INDEX" =~ ^[1-9][0-9]*$ ]]; then
	echo "ERROR: Invalid seed index: $SEED_INDEX" >&2
	exit 1
fi
SEED_COUNT=$(awk 'END {print NR}' "$PROJECT/random_seeds.txt")

if (( SEED_INDEX > SEED_COUNT )); then
	echo "ERROR:Seed index exceeds available seeds" >&2
	exit 1
fi

# Activate the Conda environment
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate tsairenv

# Use the system C++ library required by Julia
export LD_PRELOAD=/usr/lib64/libstdc++.so.6

# Create an isolated workspace for this job
mkdir -p "$WORK"
cp -a "$PROJECT/main.py" "$WORK/"
cp -a "$PROJECT/tsairpoll" "$WORK/"
cp "$PROJECT/random_seeds.txt" "$WORK/"
ln -s "$PROJECT/data" "$WORK/data"

cd "$WORK"

# Change PySR iterations in this job's private code copy
python - "$ITERATIONS" <<'PY'
import sys
import re
from pathlib import Path

iterations = int(sys.argv[1])
path = Path("tsairpoll/model_training.py")
text = path.read_text()

pattern = r"niterations\s*=\s*\d+\s*,"
new_text, count = re.subn(
    pattern,
    f"niterations={iterations},",
    text
)

if count != 1:
    raise RuntimeError(
        f"Expected 1 niterations setting, found {count}"
    )

path.write_text(new_text)
print(f"PySR niterations = {iterations}")
PY

# Record the environment and job configuration
python --version > software_versions.txt
python -m pip show pysr >> software_versions.txt
sha256sum main.py tsairpoll/model_training.py \
    random_seeds.txt > file_checksums.txt

echo "===================================="
echo "Run ID: $RUN_ID"
echo "Seed index: $SEED_INDEX"
echo "Seed value: $(sed -n "${SEED_INDEX}p" "$PROJECT/random_seeds.txt")"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Working directory: $WORK"
echo "Start: $(date)"
echo "===================================="

# Reproduce the previous local experiment
time python main.py \
  --data data/formatted/volontari.csv \
  --features "season,time_of_day,dew_point,NUM_MEASUREMENTS,BM_P_MEAN,GPS_KMH_MEAN,GPS_DIR_MEAN,GPS_ALT_MEAN,PM10_MEAN" \
  --encoding onehot \
  --scaling robust \
  --augmentation none \
  --model symbolic_regression \
  --test_size 0.3 \
  --n_iter 40 \
  --cv 4 \
  --linear_scaling 0 \
  --log_scale_target 0 \
  --n_train_records 0 \
  --seed_index "$SEED_INDEX" \
  --run_id "$RUN_ID" \
  --verbose

echo "===================================="
echo "Completed: $(date)"
echo "Results saved in: $WORK/results"
echo "===================================="
