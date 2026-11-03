# Phase 1 - direct PySR fit (experimental branch)

Files in this package replace their namesakes in your Git branch `experiment/subset_training`. Do not overwrite the historical baseline on ORFEO.

- `main.py`: adds `--training_mode` and `--pysr_iterations`, records both in results, supports extracting PySR equations from direct or CV fits.
- `tsairpoll/model_training.py`: preserves CV as an option; direct mode makes one fit on the existing 70% training split.
- `hpc_jobs/run_sr.sh`: uses a separate `PROJECT_DIR`, passes iterations as a command-line option instead of rewriting Python source.
- `hpc_jobs/sr_direct_pilot.sbatch`: pilot only, seed index 1, 300 iterations, 3-hour limit; requires the experiment directory to exist with `hpc_jobs/logs/` before submission.

The sampling logic is NOT changed in this phase. Existing seed file and feature definitions are retained.

Run `python3 -m py_compile main.py tsairpoll/model_training.py` locally before synchronizing.

The older `--n_iter 40` parameter remains for `RandomizedSearchCV` only, never the PySR evolutionary budget.
