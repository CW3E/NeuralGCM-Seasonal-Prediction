"""Score saved seasonal circulation or monthly precipitation anomalies.

Monthly inputs must first be generated with calculate_anomalies.sh. Evaluation
only reads saved model/GPCP anomalies and writes scores under project/metrics.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
from training_exclusion_utils import (
    add_training_exclusion_option, evaluation_years, validate_evaluation_years,
    exclusion_suffix, exclusion_directory, exclusion_metadata, write_metric,
)
import argparse
import gc
from pathlib import Path

from enso_evaluation_utils import (add_enso_options, validate_enso_options,
    load_enso_predictors, preprocess_evaluation, enso_metadata)

from seasonal_evaluation_utils import (load_era5_anomalies, load_forecast_series,
    write_tcc_rmse, DEG, member_limit, metric_output_root, detrend_time,
    DATA_ROOT, METRICS_ROOT, FORCINGS, add_member_options)
from monthly_precipitation_utils import (monthly_anomaly_root, load_monthly_gpcp_series,
                                         load_monthly_forecast_series)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('season', choices=['JJA', 'DJF'])
    parser.add_argument('--aggregation', choices=['seasonal', 'monthly'], default='seasonal',
                        help='seasonal: circulation (launcher also evaluates tp); monthly: tp for each of three months.')
    parser.add_argument('--year-start', type=int, default=1981,
                        help='First season year; DJF uses the December/initialization year (default: 1981).')
    parser.add_argument('--year-end', type=int, default=2024)
    parser.add_argument('--models', nargs='+', choices=FORCINGS + ['ECMWF'],
                        default=['ECMWFAnom', 'PersistAnom', 'ECMWF'])
    add_member_options(parser)
    add_training_exclusion_option(parser)
    parser.add_argument('--detrend', action='store_true',
                        help='Detrend across evaluation years, separately for each month in monthly mode.')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--metrics-root', type=Path, default=METRICS_ROOT,
                        help=f'Score output root (default: {METRICS_ROOT}; adds members25 or all_members).')
    parser.add_argument('--anomalies-root', type=Path,
                        help='Saved monthly anomaly root (default: sibling forecasts/monthly_anomalies_tp of data-root).')
    parser.set_defaults(extra_metrics=False)
    add_enso_options(parser)
    args = parser.parse_args(argv)
    if args.year_end <= args.year_start:
        parser.error('TCC requires at least two target years')
    if args.aggregation == 'monthly' and args.extra_metrics:
        parser.error('--extra-metrics is only supported with --aggregation seasonal')
    if args.aggregation == 'seasonal' and args.anomalies_root is not None:
        parser.error('--anomalies-root applies only to --aggregation monthly')
    validate_evaluation_years(args, parser, minimum=2)
    validate_enso_options(args, parser)
    if args.exclude_ngcm_training and args.remove_enso:
        validate_evaluation_years(args, parser, minimum=4 if args.detrend else 3)
    return args


def evaluate_monthly_tp(args):
    """Score months independently; save all three in each metric NetCDF."""
    years = evaluation_years(args)
    predictors = load_enso_predictors(args, years)
    metadata = enso_metadata(args, predictors)
    input_root = args.anomalies_root or monthly_anomaly_root(args.data_root)
    directory = exclusion_directory(metric_output_root(args) / 'tp', args)
    observation = load_monthly_gpcp_series(input_root, years, args.season)
    observation = preprocess_evaluation(observation, args, predictors.observation if predictors else None)
    for model in args.models:
        forecast = load_monthly_forecast_series(input_root, model, years, args.season,
                                               member_count=member_limit(args))
        forecast = preprocess_evaluation(forecast, args, predictors.forecast if predictors else None)
        label = 'ECMWF' if model == 'ECMWF' else f'NGCM_{model}_{DEG}'
        # The writer reduces time or space only, retaining independent month values.
        write_tcc_rmse(observation, forecast, directory,
                       label, f'{args.season}_monthly', args.year_start, args.year_end,
                       precipitation=True, member_count=member_limit(args), detrended=args.detrend, enso_metadata=metadata,
                       exclude_ngcm_training=args.exclude_ngcm_training)
        print(f'Saved monthly {model} scores: {directory}', flush=True)
        del forecast
        gc.collect()


def main():
    args = parse_arguments()
    if args.aggregation == 'monthly':
        evaluate_monthly_tp(args)
        return
    years = evaluation_years(args)
    predictors = load_enso_predictors(args, years)
    metadata = enso_metadata(args, predictors)
    dir_metrics = metric_output_root(args)
    observation = load_era5_anomalies(args.data_root, years, args.season)
    observation = preprocess_evaluation(observation, args, predictors.observation if predictors else None)

    # Process one model at a time; select members within each year before averaging.
    for model in args.models:
        members_or_mean, member_dim = load_forecast_series(
            args.data_root, model, years, args.season, member_count=member_limit(args),
            ensemble_mean=not args.extra_metrics)
        forecast = members_or_mean.mean(member_dim) if args.extra_metrics else members_or_mean
        forecast = preprocess_evaluation(forecast, args, predictors.forecast if predictors else None)
        directory = exclusion_directory(dir_metrics / 'circ', args)
        label = 'ECMWF' if model == 'ECMWF' else f'NGCM_{model}_{DEG}'
        write_tcc_rmse(observation, forecast, directory, label, args.season,
                       args.year_start, args.year_end, member_count=member_limit(args), detrended=args.detrend, enso_metadata=metadata,
                       exclude_ngcm_training=args.exclude_ngcm_training)
        del forecast, members_or_mean
        gc.collect()


if __name__ == '__main__':
    main()
