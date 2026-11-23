"""Score saved seasonal or monthly precipitation anomalies (mm/day)."""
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
import gc

from enso_evaluation_utils import (load_enso_predictors, preprocess_evaluation,
                                   enso_metadata)

from seasonal_evaluation_utils import (evaluation_arguments, load_gpcp_anomalies,
                                       load_forecast_series, write_tcc_rmse, DEG,
                                       member_limit, metric_output_root, detrend_time)


def main():
    args = evaluation_arguments(__doc__, monthly=True, enso=True)
    if args.aggregation == 'monthly':
        from evaluate_multiyears_tcc_rmse import evaluate_monthly_tp
        evaluate_monthly_tp(args)
        return
    years = evaluation_years(args)
    predictors = load_enso_predictors(args, years)
    metadata = enso_metadata(args, predictors)
    dir_metrics = metric_output_root(args)
    observation = load_gpcp_anomalies(args.data_root, years, args.season)
    observation = preprocess_evaluation(observation, args, predictors.observation if predictors else None)

    for model in args.models:
        members_or_mean, member_dim = load_forecast_series(
            args.data_root, model, years, args.season, precipitation=True,
            member_count=member_limit(args), ensemble_mean=not args.extra_metrics)
        forecast = members_or_mean['tp'].mean(member_dim) if args.extra_metrics else members_or_mean['tp']
        forecast = preprocess_evaluation(forecast, args, predictors.forecast if predictors else None)
        directory = exclusion_directory(dir_metrics / 'tp', args)
        label = 'ECMWF' if model == 'ECMWF' else f'NGCM_{model}_{DEG}'
        write_tcc_rmse(observation, forecast, directory, label, args.season,
                       args.year_start, args.year_end, precipitation=True,
                       member_count=member_limit(args), detrended=args.detrend, enso_metadata=metadata,
                       exclude_ngcm_training=args.exclude_ngcm_training)
        if args.extra_metrics:
            from seasonal_extra_metrics import regional_precipitation_metrics
            members = detrend_time(members_or_mean['tp']) if args.detrend else members_or_mean['tp']
            for year in years:
                annual_members = members.sel(time=[year]).dropna(member_dim, how='all')
                regional_precipitation_metrics(observation.sel(time=[year]), annual_members, directory,
                                               label, args.season, f'mean_members_{year}',
                                               exclude_ngcm_training=args.exclude_ngcm_training)
            regional_precipitation_metrics(observation, forecast, directory, label, args.season,
                                           f'mean_{args.year_start}-{args.year_end}',
                                           exclude_ngcm_training=args.exclude_ngcm_training)
            del members, annual_members
        del forecast, members_or_mean
        gc.collect()


if __name__ == '__main__':
    main()
