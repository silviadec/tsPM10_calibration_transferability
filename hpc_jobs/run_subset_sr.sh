#!/usr/bin/env bash
set -euo pipefail

# Usage: run_subset_sr.sh SUBSET TRAIN_SITE ITERATIONS SEED_INDEX
SUBSET="${1:?Missing subset name}"
TRAIN_SITE="${2:?Missing training site}"
ITERATIONS="${3:?Missing PySR iteration count}"
SEED_INDEX="${4:?Missing seed index}"
PROJECT="${PROJECT_DIR:-$HOME/Tesi_DeCleva_subsets}"

[[ "$SUBSET" =~ ^[a-z][a-z0-9_]*$ ]] || { echo 'Invalid subset identifier' >&2; exit 2; }
case "$TRAIN_SITE" in volontari|carpineto|sincrotrone) ;; *) echo 'Invalid training site' >&2; exit 2 ;; esac
[[ "$ITERATIONS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid iteration count' >&2; exit 2; }
[[ "$SEED_INDEX" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid seed index' >&2; exit 2; }

for source_file in main.py random_seeds.txt tsairpoll/subset_sampling.py tsairpoll/data_loader.py tsairpoll/model_training.py; do
    [[ -f "$PROJECT/$source_file" ]] || { echo "Missing: $PROJECT/$source_file" >&2; exit 2; }
done
for site in volontari carpineto sincrotrone; do
    for suffix in "" _timestamps; do
        [[ -f "$PROJECT/data/formatted/${site}${suffix}.csv" ]] || {
            echo "Missing site data: $site$suffix" >&2; exit 2;
        }
    done
done
SEED_COUNT="$(wc -l < "$PROJECT/random_seeds.txt")"
(( SEED_INDEX <= SEED_COUNT )) || { echo "Seed index $SEED_INDEX exceeds $SEED_COUNT" >&2; exit 2; }

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate tsairenv
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1

JOB_TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-$SEED_INDEX}"
RUN_ID="sr_${SUBSET}_${TRAIN_SITE}_${ITERATIONS}iter_seed${SEED_INDEX}_${JOB_TAG}"
WORK="$PROJECT/hpc_runs/$RUN_ID"
mkdir -p "$PROJECT/hpc_runs"
if [[ -e "$WORK" ]]; then
    echo "Refusing to overwrite existing run: $WORK" >&2
    exit 2
fi
mkdir "$WORK"
cp "$PROJECT/main.py" "$WORK/"
cp -a "$PROJECT/tsairpoll" "$WORK/"
cp "$PROJECT/random_seeds.txt" "$WORK/"
ln -s "$PROJECT/data" "$WORK/data"
cd "$WORK"

python --version > software_versions.txt
python -m pip show pysr >> software_versions.txt
sha256sum main.py tsairpoll/*.py random_seeds.txt > file_checksums.txt
printf 'Run ID: %s\nSubset: %s\nTraining site: %s\nIterations: %s\nSeed index: %s\nSeed value: %s\nWork: %s\nStart: %s\n' \
    "$RUN_ID" "$SUBSET" "$TRAIN_SITE" "$ITERATIONS" "$SEED_INDEX" \
    "$(sed -n "${SEED_INDEX}p" random_seeds.txt)" "$WORK" "$(date -Is)"

python main.py \
  --data data/formatted/volontari.csv \
  --subset "$SUBSET" \
  --train_site "$TRAIN_SITE" \
  --features 'season,time_of_day,dew_point,NUM_MEASUREMENTS,BM_P_MEAN,GPS_KMH_MEAN,GPS_DIR_MEAN,GPS_ALT_MEAN,PM10_MEAN' \
  --encoding onehot \
  --scaling robust \
  --augmentation none \
  --model symbolic_regression \
  --test_size 0.3 \
  --n_iter 40 \
  --cv 4 \
  --training_mode direct \
  --pysr_iterations "$ITERATIONS" \
  --linear_scaling 0 \
  --log_scale_target 0 \
  --n_train_records 0 \
  --seed_index "$SEED_INDEX" \
  --run_id "$RUN_ID"

RESULT="$WORK/results/subset_experiments/$SUBSET/$TRAIN_SITE/symbolic_regression_${ITERATIONS}iter/$RUN_ID/result${SEED_INDEX}.json"
[[ -s "$RESULT" ]] || { echo "Expected result JSON was not created: $RESULT" >&2; exit 1; }
python - "$RESULT" "$SUBSET" "$TRAIN_SITE" "$SEED_INDEX" <<'PY'
import json, sys
path, subset, site, seed_idx = sys.argv[1:]
with open(path, encoding='utf-8') as f:
    result = json.load(f)
assert result['subset'] == subset
assert result['train_site'] == site
assert int(result['seed_index']) == int(seed_idx)
assert 'evaluations' in result
print('Validated:', path)
PY
printf 'Finished successfully: %s\n' "$(date -Is)"
