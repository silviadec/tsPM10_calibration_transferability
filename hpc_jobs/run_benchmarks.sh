#!/bin/bash
set -euo pipefail
# Usage: run_benchmarks.sh MODE TRAIN_SITE SUBSET MODEL SEED_INDEX
# MODE: full / subset; SUBSET: none for full; MODEL: all or one model name.
MODE="${1:?full or subset}"
SITE="${2:?train site}"
SUBSET="${3:?subset name or none}"
MODEL_CHOICE="${4:?all or model name}"
SEED_INDEX="${5:?seed index}"
PROJECT="${PROJECT_DIR:-$HOME/Tesi_DeCleva_experiments}"

case "$MODE" in full|subset) ;; *) echo "Invalid MODE" >&2; exit 2;; esac
case "$SITE" in volontari|carpineto) ;; *) echo "Invalid SITE" >&2; exit 2;; esac
if [[ "$MODE" == full && "$SUBSET" != none ]]; then echo "Use SUBSET=none for full" >&2; exit 2; fi
if [[ "$MODE" == subset && "$SUBSET" == none ]]; then echo "Subset name required" >&2; exit 2; fi
if ! [[ "$SEED_INDEX" =~ ^[1-9][0-9]*$ ]]; then echo "Invalid seed index" >&2; exit 2; fi
if (( SEED_INDEX > $(awk 'END {print NR}' "$PROJECT/random_seeds.txt") )); then echo "Seed not available" >&2; exit 2; fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate tsairenv
export LD_PRELOAD=/usr/lib64/libstdc++.so.6

if [[ "$MODEL_CHOICE" == all ]]; then
    MODELS=(cocal_only basic_median_delta elasticnet)
else
    case "$MODEL_CHOICE" in cocal_only|basic_median_delta|elasticnet) MODELS=("$MODEL_CHOICE");;
        *) echo "Invalid model" >&2; exit 2;; esac
fi

for MODEL in "${MODELS[@]}"; do
    TRAINING_MODE=direct
    if [[ "$MODEL" == elasticnet ]]; then TRAINING_MODE=cv; fi
    RUN_ID="bench_${MODEL}_${MODE}_${SUBSET}_${SITE}_seed${SEED_INDEX}"
    WORK="$PROJECT/hpc_runs/${RUN_ID}_${SLURM_JOB_ID:-manual}"
    if [[ -e "$WORK" ]]; then echo "Workspace already exists: $WORK" >&2; exit 1; fi
    mkdir -p "$WORK"
    cp -a "$PROJECT/main.py" "$WORK/"
    cp -a "$PROJECT/tsairpoll" "$WORK/"
    cp "$PROJECT/random_seeds.txt" "$WORK/"
    ln -s "$PROJECT/data" "$WORK/data"
    ( cd "$WORK"
      python --version > software_versions.txt
      python -m pip show scikit-learn pysr >> software_versions.txt
      sha256sum main.py tsairpoll/model_training.py random_seeds.txt > file_checksums.txt
      EXTRA=()
      if [[ "$MODE" == subset ]]; then EXTRA=(--subset "$SUBSET" --train_site "$SITE"); fi
      python main.py \
        --data "data/formatted/${SITE}.csv" \
        --features 'season,time_of_day,dew_point,NUM_MEASUREMENTS,BM_P_MEAN,GPS_KMH_MEAN,GPS_DIR_MEAN,GPS_ALT_MEAN,PM10_MEAN' \
        --encoding onehot --scaling robust --augmentation none \
        --model "$MODEL" --test_size 0.3 --n_iter 40 --cv 4 \
        --training_mode "$TRAINING_MODE" --pysr_iterations 1000 \
        --linear_scaling 0 --log_scale_target 0 --n_train_records 0 \
        --seed_index "$SEED_INDEX" --run_id "$RUN_ID" \
        "${EXTRA[@]}"
      # Legacy full baseline logs exceptions without nonzero exit status.
      if find run_with_exceptions -type f -name 'error_*.txt' -print -quit | grep -q .; then
          echo "Experiment failed; inspect $WORK/run_with_exceptions" >&2
          exit 1
      fi
      if ! find results -type f -name "result${SEED_INDEX}.json" -print -quit | grep -q .; then
          echo "Missing output JSON" >&2
          exit 1
      fi
      echo "PASS: $RUN_ID / $WORK"
    )
done
