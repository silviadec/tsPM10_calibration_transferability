import cProfile
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import threading
import zlib
import time
import traceback
import json
import hashlib
from dataclasses import asdict
import argparse
import warnings

from tsairpoll.model_evaluation import evaluate_model
from tsairpoll.model_training import preprocess_and_train

from sklearn.exceptions import ConvergenceWarning
from tsairpoll.data_loader import load_data, create_dir_path_results, dataframe_filtered_to_numpy, build_experiment_datasets, experiment_xy

from tsairpoll.utils import is_valid_filename, save_pkl

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


completed_csv_lock = threading.Lock()


# Subset-specific workflow. Legacy behavior is unchanged unless --subset is set.
def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _score_partition(model, frame, features):
    """Score one disjoint evaluation group without refitting preprocessing."""
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    import numpy as np

    count = len(frame)
    if count == 0:
        return {'n': 0, 'r2': None, 'mae': None, 'mse': None, 'rmse': None}
    X, y = experiment_xy(frame, features)
    pred = np.asarray(model.predict(X)).reshape(-1)
    if pred.shape != y.shape or not np.all(np.isfinite(pred)):
        raise ValueError('Invalid predictions for an evaluation group.')
    mse = float(mean_squared_error(y, pred))
    return {
        'n': int(count),
        'r2': float(r2_score(y, pred)) if count >= 2 else None,
        'mae': float(mean_absolute_error(y, pred)),
        'mse': mse,
        'rmse': float(np.sqrt(mse)),
    }


def run_subset_experiment(args, seed):
    """Fit on a selected subset and score internal/excluded/external groups."""
    from tsairpoll.subset_sampling import EXPERIMENTS

    if args.subset not in EXPERIMENTS:
        raise ValueError(
            f'Unknown subset {args.subset!r}; available: {sorted(EXPERIMENTS)}'
        )
    if args.train_site not in ('volontari', 'carpineto', 'sincrotrone'):
        raise ValueError('train_site must be volontari, carpineto or sincrotrone.')
    if not args.features.strip():
        raise ValueError('An explicit comma-separated feature list is required.')
    if args.n_train_records != 0:
        raise ValueError('Subset experiments require --n_train_records 0.')
    if args.training_mode != 'direct' and args.model == 'symbolic_regression':
        raise ValueError('Subset PySR experiments must use --training_mode direct.')

    features = [item.strip() for item in args.features.split(',') if item.strip()]
    if len(features) != len(set(features)):
        raise ValueError('Duplicate feature names are not allowed.')

    # All sites share the same observational schema but have separate references.
    base_dir = os.path.dirname(args.data)
    data_paths = {
        site: os.path.join(base_dir, f'{site}.csv')
        for site in ('volontari', 'carpineto', 'sincrotrone')
    }
    time_paths = {
        site: os.path.join(base_dir, f'{site}_timestamps.csv')
        for site in data_paths
    }
    data_by_site = {site: load_data(path) for site, path in data_paths.items()}
    timestamps_by_site = {site: load_data(path) for site, path in time_paths.items()}

    prepared = build_experiment_datasets(
        data_by_site, timestamps_by_site,
        train_site=args.train_site,
        spec=EXPERIMENTS[args.subset],
        seed=seed,
        test_size=args.test_size,
    )

    # Keep target in the last position for the original training implementation.
    train_df = data_by_site[args.train_site]
    train_timestamps = timestamps_by_site[args.train_site]
    start = time.time()
    model, X_train, X_test, y_train, y_test, _, _ = preprocess_and_train(
        df=train_df,
        timestamps=train_timestamps,
        selected_features=features,
        encoding_type=args.encoding,
        scaling_strategy=args.scaling,
        augmentation_mode=args.augmentation,
        model_name=args.model,
        test_size=args.test_size,
        n_iter=args.n_iter,
        cv=args.cv,
        seed=seed,
        linear_scaling=bool(args.linear_scaling),
        log_scale_target=bool(args.log_scale_target),
        n_train_records=args.n_train_records,
        verbose=int(args.verbose),
        training_mode=args.training_mode,
        pysr_iterations=args.pysr_iterations,
        experiment_data=prepared,
    )
    elapsed_min = (time.time() - start) / 60.0

    evaluations = {
        'train': _score_partition(model, prepared['train'], features),
        'internal_test': _score_partition(model, prepared['internal_test'], features),
        'same_site_excluded': _score_partition(model, prepared['same_site_excluded'], features),
        'external': {}
    }
    for site, partitions in prepared['external'].items():
        evaluations['external'][site] = {
            group: _score_partition(model, frame, features)
            for group, frame in partitions.items()
        }

    # Export predictions in original physical units, alongside stable row identifiers.
    import pandas as pd
    import numpy as np

    prediction_frames = []

    def collect_predictions(frame, site, partition):
        if frame.empty:
            return
        X, y = experiment_xy(frame, features)
        pred = np.asarray(model.predict(X)).reshape(-1)
        if pred.shape != y.shape or not np.all(np.isfinite(pred)):
            raise ValueError(f'Invalid predictions for {site}/{partition}')
        prediction_frames.append(pd.DataFrame({
            'site': site,
            'partition': partition,
            'source_row_id': frame['source_row_id'].to_numpy(dtype=int),
            'timestamp': frame['timestamp'].astype(str).to_numpy(),
            'y_true': y,
            'y_pred': pred,
            'residual': y - pred,
        }))

    for group in ('train', 'internal_test', 'same_site_excluded'):
        collect_predictions(prepared[group], args.train_site, group)
    for site, partitions in prepared['external'].items():
        for group, frame in partitions.items():
            collect_predictions(frame, site, group)

    fitted = model.best_estimator_ if hasattr(model, 'best_estimator_') else model
    transformed_features = fitted.pipeline['preprocessor'].get_feature_names_out().tolist()

    file_hashes = {
        site: {
            'data': _file_sha256(data_paths[site]),
            'timestamps': _file_sha256(time_paths[site]),
        }
        for site in data_paths
    }
    result = {
        'schema_version': 2,
        'experiment_id': prepared['experiment_id'],
        'subset': prepared['experiment_id'],
        'selection_rule': asdict(EXPERIMENTS[args.subset]),
        'train_site': args.train_site,
        'seed_index': args.seed_index,
        'seed': seed,
        'run_id': args.run_id,
        'training_mode': args.training_mode,
        'model': args.model,
        'pysr_iterations': args.pysr_iterations,
        'iterations': args.pysr_iterations,
        'test_size': args.test_size,
        'selected_features': features,
        'transformed_feature_names': transformed_features,
        'encoding': args.encoding,
        'scaling': args.scaling,
        'augmentation': args.augmentation,
        'n_iter': args.n_iter,
        'cv_folds': args.cv if args.training_mode == 'cv' else None,
        'linear_scaling': bool(args.linear_scaling),
        'log_scale_target': bool(args.log_scale_target),
        'execution_time_in_minutes': elapsed_min,
        'counts': {
            'selected': prepared['selected_count'],
            'train': len(prepared['train']),
            'internal_test': len(prepared['internal_test']),
            'same_site_excluded': len(prepared['same_site_excluded']),
            'external': {
                site: {key: len(frame) for key, frame in groups.items()}
                for site, groups in prepared['external'].items()
            },
        },
        'source_row_ids': {
            **{
                key: prepared[key]['source_row_id'].astype(int).tolist()
                for key in ('train', 'internal_test', 'same_site_excluded')
            },
            'external': {
                site: {group: frame['source_row_id'].astype(int).tolist()
                       for group, frame in groups.items()}
                for site, groups in prepared['external'].items()
            },
        },
        'data_sha256': file_hashes,
        'evaluations': evaluations,
    }
    if args.model == 'symbolic_regression':
        fitted = model.best_estimator_ if hasattr(model, 'best_estimator_') else model
        symbolic = fitted.pipeline['regressor']
        result['latex'] = str(symbolic.latex())
        result['sympy'] = str(symbolic.sympy())
        result['latex_table'] = str(symbolic.latex_table())

    # Keep experiment output physically separate from the baseline result tree.
    path = os.path.join(
        'results', 'subset_experiments',
        args.subset, args.train_site,
        f'{args.model}_{args.pysr_iterations}iter',
        args.run_id,
    )
    os.makedirs(path, exist_ok=True)
    json_path = os.path.join(path, f'result{args.seed_index}.json')
    with open(json_path, 'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    predictions_path = os.path.join(path, f'predictions{args.seed_index}.csv')
    pd.concat(prediction_frames, ignore_index=True).to_csv(predictions_path, index=False)
    save_pkl(model, os.path.join(path, f'search{args.seed_index}.pkl'))
    print(f'Completed subset experiment: {args.subset}, train_site={args.train_site}, seed_index={args.seed_index}')
    print(f'Selected={prepared["selected_count"]}, train={len(prepared["train"])}, internal_test={len(prepared["internal_test"])}')
    print(f'Result saved at: {json_path}')
    print(f'Predictions saved at: {predictions_path}')
    return result


def main():
    run_with_exceptions_path: str = 'run_with_exceptions/'

    if not os.path.isdir(run_with_exceptions_path):
        os.makedirs(run_with_exceptions_path, exist_ok=True)

    parser = argparse.ArgumentParser(description="Train a model on air pollution data.")

    # Command-line arguments
    parser.add_argument("--data", type=str, required=True, help="Path to the CSV file containing the dataset.")
    parser.add_argument('--subset', default=None, help='Subset experiment identifier (omitted: legacy baseline).')
    parser.add_argument('--train_site', default='volontari', choices=['volontari', 'carpineto', 'sincrotrone'], help='Training site for subset experiments.')
    parser.add_argument("--features", type=str, required=True, help="List of selected feature names separated by comma.")
    parser.add_argument("--encoding", type=str, required=True, help="Encoding type for categorical features.")
    parser.add_argument("--scaling", type=str, required=True, help="Scaling strategy for numerical features.")
    parser.add_argument("--augmentation", type=str, required=True, help="Data augmentation strategy for training with imbalanced target.")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g., 'random_forest', 'linear_regression').")
    parser.add_argument("--test_size", type=float, required=True, help="Proportion of the dataset to use for testing.")
    parser.add_argument("--n_iter", type=int, required=True, help="Number of iterations for hyperparameter search.")
    parser.add_argument("--cv", type=int, required=True, help="Number of cross-validation folds (used only in CV mode).")
    parser.add_argument("--training_mode", choices=["cv", "direct"], default="cv", help="CV plus refit or single direct fit.")
    parser.add_argument("--pysr_iterations", type=int, default=100, help="Evolutionary iterations per PySR fit.")
    parser.add_argument("--linear_scaling", type=int, required=True, help="Whether or not performing linear scaling.")
    parser.add_argument("--log_scale_target", type=int, required=True, help="Whether or not log-scaling target for regularization.")
    parser.add_argument("--n_train_records", type=int, required=True, help="Number of training records.")
    parser.add_argument("--seed_index", type=int, required=True, help="Random seed_index for reproducibility.")
    parser.add_argument("--run_id", type=str, default='default', help="The run id, used for logging purposes of successful runs.")
    parser.add_argument("--verbose", required=False, action="store_true", help="Verbose flag.")
    parser.add_argument("--profile", required=False, action="store_true", help="Whether to run and log profiling of code or not.")

    args = parser.parse_args()

    data = args.data
    features = args.features
    encoding = args.encoding
    scaling = args.scaling
    augmentation = args.augmentation
    model = args.model
    test_size = float(args.test_size)
    n_iter = int(args.n_iter)
    cv = int(args.cv)
    training_mode = args.training_mode
    pysr_iterations = args.pysr_iterations
    if pysr_iterations < 1:
        parser.error("--pysr_iterations must be positive")
    linear_scaling = int(args.linear_scaling)
    log_scale_target = int(args.log_scale_target)
    n_train_records = int(args.n_train_records)
    seed_index = int(args.seed_index)
    run_id: str = args.run_id

    verbose: int = int(args.verbose)
    profiling: int = int(args.profile)

    args_string = ";".join(f"{key};{vars(args)[key]}" for key in sorted(list(vars(args).keys())) if key not in ('profile', 'verbose'))
    all_items_string = ";".join(f"{key}={value}" for key, value in vars(args).items())

    pr = None
    if profiling != 0:
        pr = cProfile.Profile()
        pr.enable()

    try:
        if not is_valid_filename(run_id):
            raise ValueError(f'run_id {run_id} is not a valid filename.')

        if seed_index < 1:
            raise AttributeError(f'seed_index does not start from 1, it is {seed_index}.')

        timestamps = data.replace('.csv', '_timestamps.csv')
        name_without_ext = os.path.splitext(os.path.basename(data))[0]
        features_for_the_results_file = f'features{zlib.adler32(bytes(features, "utf-8"))}'

        with open('random_seeds.txt', 'r') as f:
            # THE ACTUAL SEED TO BE USED IS LOCATED AT POSITION seed_index - 1 SINCE seed_index IS AN INDEX THAT STARTS FROM 1
            all_actual_seeds = [int(curr_actual_seed_as_str) for curr_actual_seed_as_str in f.readlines()]
        seed = all_actual_seeds[seed_index - 1]
        if args.subset is not None:
            run_subset_experiment(args, seed)
            return


        # Load datasets
        df = load_data(data)
        df_timestamps = load_data(timestamps)

        carpineto = load_data("data/formatted/carpineto.csv")
        carpineto_timestamps = load_data("data/formatted/carpineto_timestamps.csv")
        sincrotrone = load_data("data/formatted/sincrotrone.csv")
        sincrotrone_timestamps = load_data("data/formatted/sincrotrone_timestamps.csv")

        selected_features = features.split(',')

        X_carpineto, y_carpineto = dataframe_filtered_to_numpy(carpineto, carpineto_timestamps, selected_features)
        X_sincrotrone, y_sincrotrone = dataframe_filtered_to_numpy(sincrotrone, sincrotrone_timestamps, selected_features)

        # Call training function
        start_time = time.time()
        search, X_train, X_test, y_train, y_test, train_timestamp, test_timestamp = preprocess_and_train(
            df=df,
            timestamps=df_timestamps,
            selected_features=selected_features,
            encoding_type=encoding,
            scaling_strategy=scaling,
            augmentation_mode=augmentation,
            model_name=model,
            test_size=test_size,
            n_iter=n_iter,
            cv=cv,
            seed=seed,
            linear_scaling=linear_scaling != 0,
            log_scale_target=log_scale_target != 0,
            n_train_records=n_train_records,
            verbose=verbose,
            training_mode=training_mode,
            pysr_iterations=pysr_iterations
        )
        end_time = time.time()
        execution_time_in_minutes = (end_time - start_time) * (1 / 60)

        metrics = ['r2', 'mae', 'mse', 'rmse']
        score_dict = {k: evaluate_model(search, X_train, X_test, y_train, y_test, k) for k in metrics}
        score_dict_carpineto = {k: evaluate_model(search, X_train, X_carpineto, y_train, y_carpineto, k) for k in metrics}
        score_dict_sincrotrone = {k: evaluate_model(search, X_train, X_sincrotrone, y_train, y_sincrotrone, k) for k in metrics}

        final_path = create_dir_path_results(
            os.path.join('results', f'{training_mode}_pysr{pysr_iterations}'),
            dataset=name_without_ext,
            features=features_for_the_results_file,
            encoding=encoding,
            scaling=scaling,
            model=model,
            augmentation=augmentation,
            test_size=test_size,
            n_iter=n_iter,
            cv=cv,
            linear_scaling=linear_scaling,
            log_scale_target=log_scale_target,
            n_train_records=n_train_records,
        )
        if not os.path.isdir(final_path):
            os.makedirs(final_path, exist_ok=True)

        result_dict = {'seed': seed, 'seed_index': seed_index,
                       'training_mode': training_mode, 'pysr_iterations': pysr_iterations,
                       'cv_folds': cv if training_mode == 'cv' else None,
                       'selected_features': selected_features,
                       'data': data, 'timestamps': timestamps, 'run_id': run_id,
                       'execution_time_in_minutes': execution_time_in_minutes,
                       name_without_ext: {}, 'carpineto': {}, 'sincrotrone': {}}

        for k in metrics:
            # Main dataset
            train_score, test_score = score_dict[k]['train_score'], score_dict[k]['test_score']
            train_score_sum_cocal, test_score_sum_cocal = score_dict[k]["train_score_sum_cocal"], score_dict[k]["test_score_sum_cocal"]

            result_dict[name_without_ext][k] = {'train_score': train_score, 'test_score': test_score,
                                                'train_score_sum_cocal': train_score_sum_cocal, 'test_score_sum_cocal': test_score_sum_cocal}
            # Carpineto
            train_score, test_score = score_dict_carpineto[k]['train_score'], score_dict_carpineto[k]['test_score']
            train_score_sum_cocal, test_score_sum_cocal = score_dict_carpineto[k]["train_score_sum_cocal"], score_dict_carpineto[k]["test_score_sum_cocal"]

            result_dict['carpineto'][k] = {'train_score': train_score, 'test_score': test_score,
                                                'train_score_sum_cocal': train_score_sum_cocal,
                                                'test_score_sum_cocal': test_score_sum_cocal}
            # Sincrotrone
            train_score, test_score = score_dict_sincrotrone[k]['train_score'], score_dict_sincrotrone[k]['test_score']
            train_score_sum_cocal, test_score_sum_cocal = score_dict_sincrotrone[k]["train_score_sum_cocal"], score_dict_sincrotrone[k]["test_score_sum_cocal"]

            result_dict['sincrotrone'][k] = {'train_score': train_score, 'test_score': test_score,
                                                'train_score_sum_cocal': train_score_sum_cocal,
                                                'test_score_sum_cocal': test_score_sum_cocal}

        if model == 'symbolic_regression':
            fitted = search.best_estimator_ if hasattr(search, 'best_estimator_') else search
            pysr_model = fitted.pipeline['regressor']
            result_dict['latex'] = str(pysr_model.latex())
            result_dict['sympy'] = str(pysr_model.sympy())
            result_dict['latex_table'] = str(pysr_model.latex_table())

        if model == 'GP-GOMEA':
            result_dict['sympy'] = str(search.best_estimator_.pipeline['regressor'].get_model().replace("p/", "/").replace("plog", "log"))
            #result_dict['sympy'] = str(search.best_estimator_.pipeline['regressor'].model)

        with open(os.path.join(final_path, f'result{seed_index}.json'), 'w') as f:
            json.dump(result_dict, f, indent=4)

        save_pkl(search, os.path.join(final_path, f'search{seed_index}.pkl'))

        with completed_csv_lock:
            with open(os.path.join('results/', f'completed_{run_id}.txt'), 'a+') as terminal_std_out:
                terminal_std_out.write(args_string)
                terminal_std_out.write('\n')
            print(f'Completed run: {all_items_string}.')
    except Exception as e:
        try:
            error_string = str(traceback.format_exc())
            with open(os.path.join(run_with_exceptions_path, f'error_{zlib.adler32(bytes(args_string, "utf-8"))}.txt'), 'w') as f:
                f.write(args_string + '\n\n' + all_items_string + '\n\n' + error_string)
            print(f'\nException in run: {all_items_string}.\n\n{str(e)}\n\n')
        except Exception as ee:
            with open(os.path.join(run_with_exceptions_path, 'error_in_error.txt'), 'w') as f:
                f.write(str(traceback.format_exc()) + '\n\n')
            print(str(ee))
        if args.subset is not None:
            raise  # Subset jobs must report failure to SLURM.

    if profiling != 0:
        pr.disable()
        pr.print_stats(sort='tottime')


if __name__ == '__main__':
    main()
