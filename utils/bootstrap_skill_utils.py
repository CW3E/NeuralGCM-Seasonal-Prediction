"""Shared inputs and settings for paired temporal skill comparisons of anomalies."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
from training_exclusion_utils import add_training_exclusion_option, evaluation_years, validate_evaluation_years, exclusion_suffix, exclusion_directory, exclusion_metadata, write_metric
import argparse
import json
from pathlib import Path
import numpy as np
import xarray as xr
from seasonal_evaluation_utils import DATA_ROOT, METRICS_ROOT, DEG, FORCINGS, add_member_options, anomaly_directory, detrend_time, get_info, load_era5_anomalies, load_gpcp_anomalies, load_forecast_series, member_limit, metric_attributes, metric_output_root, forecast_product_name, select_members, LEVELS, VARNAMES
MODELS = FORCINGS + ['ECMWF']

def model_name(value):
    """Accept explicit NGCM system names and the existing SEAS5/FF/PF aliases."""
    aliases = {'SEAS5': 'ECMWF', 'NGCM_FF': 'ECMWFAnom', 'NGCM_PF': 'PersistAnom'}
    model = aliases.get(value, value.removeprefix('NGCM_'))
    if model not in MODELS:
        raise argparse.ArgumentTypeError(f'Unknown forecast system: {value}; choose {MODELS}')
    return model

def system_label(model):
    return 'ECMWF' if model == 'ECMWF' else f'NGCM_{model}'

def comparison_arguments(description, precipitation_only=False, enso=False):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('season', choices=['JJA', 'DJF'])
    if not precipitation_only:
        parser.add_argument('--field', choices=['circ', 'tp', 'both'], default='both')
        parser.add_argument('--aggregation', choices=['seasonal', 'monthly'], default='seasonal', help='Monthly keeps all three months separate within one comparison file.')
        parser.add_argument('--monthly-precipitation-root', type=Path, help='Saved monthly model/GPCP anomaly root; default forecasts/monthly_anomalies_tp.')
        parser.add_argument('--monthly-circulation-root', type=Path, help='Saved monthly model/ERA5 anomaly root; default forecasts/monthly_anomalies_circ.')
    parser.add_argument('--baseline', type=model_name, default='ECMWFAnom', help='Baseline system; NGCM_ECMWFAnom and SEAS5 aliases are accepted.')
    parser.add_argument('--comparators', nargs='+', type=model_name, help='Systems to compare with the baseline; default: other systems from ECMWFAnom, PersistAnom, ECMWF.')
    parser.add_argument('--precip-observations', choices=['GPCP'], default='GPCP')
    parser.add_argument('--year-start', type=int, default=1981)
    parser.add_argument('--year-end', type=int, default=2024)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--metrics-root', type=Path, default=METRICS_ROOT)
    parser.add_argument('--output-dir', type=Path, help='Override the final bootstrap output directory; filenames retain comparison settings.')
    add_member_options(parser)
    add_training_exclusion_option(parser)
    parser.add_argument('--detrend', action='store_true', help='Detrend forecasts and observations across the evaluation years before resampling.')
    parser.add_argument('--n-bootstrap', type=int, default=1000)
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--block-length', type=int, default=1, help='1 samples independent years; larger values use circular moving blocks.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--chunk-size', type=int, default=500)
    parser.add_argument('--overwrite', action='store_true')
    if enso:
        from enso_evaluation_utils import add_enso_options, validate_enso_options
        add_enso_options(parser)
    args = parser.parse_args()
    if precipitation_only:
        args.field = 'tp'
        args.aggregation = 'seasonal'
    elif args.aggregation == 'monthly':
        pass
    elif args.monthly_precipitation_root is not None or args.monthly_circulation_root is not None:
        parser.error('Monthly anomaly root overrides require --aggregation monthly')
    minimum = 4 if precipitation_only else 3
    if args.year_end - args.year_start + 1 < minimum:
        parser.error(f'At least {minimum} consecutive evaluation years are required')
    selected_years = validate_evaluation_years(args, parser, minimum=minimum)
    if args.n_bootstrap < 1 or args.chunk_size < 1:
        parser.error('n-bootstrap and chunk-size must be positive')
    if not 0 < args.confidence < 1:
        parser.error('confidence must be between 0 and 1')
    if not 1 <= args.block_length <= len(selected_years):
        parser.error('block-length must be between 1 and the number of evaluation years')
    if args.comparators is None:
        args.comparators = [m for m in ['ECMWFAnom', 'PersistAnom', 'ECMWF'] if m != args.baseline]
    args.comparators = list(dict.fromkeys(args.comparators))
    if args.baseline in args.comparators:
        parser.error('The baseline must not also appear in comparators')
    if enso:
        validate_enso_options(args, parser)
    return args

def comparison_fields(args):
    fields = ['circ', 'tp'] if args.field == 'both' else [args.field]
    sources = [args.precip_observations]
    for field in fields:
        for source in ['ERA5'] if field == 'circ' else sources:
            yield (field, source)

def detrend_for_source(data, source):
    detrend = detrend_time
    return detrend(data)

def retained_years(args, observations, minimum):
    years = np.asarray(observations.time.values, dtype=int)
    if len(years) < minimum:
        raise ValueError(f'At least {minimum} accepted evaluation years are required; got {len(years)}')
    if args.block_length > len(years):
        raise ValueError('--block-length exceeds the number of accepted evaluation years')
    return years

def monthly_input_root(args, field):
    override = getattr(args, 'monthly_circulation_root' if field == 'circ' else 'monthly_precipitation_root', None)
    return override or args.data_root.parent / 'forecasts' / f'monthly_anomalies_{field}'

def monthly_observation_paths(args, field, source, years=None):
    years = evaluation_years(args) if years is None else years
    label = 'ERA5_circulation' if field == 'circ' else 'GPCP_tp'
    return [str(monthly_input_root(args, field) / source / f'{label}_ano_{year}_{args.season}_monthly.nc') for year in years]

def load_monthly_circulation(args, years, model=None):
    """Read saved monthly circulation only; missing ERA5 inputs require generation."""
    from monthly_precipitation_utils import ordered_months, season_dates
    paths = monthly_observation_paths(args, 'circ', 'ERA5', years) if model is None else source_paths(args, model, 'circ', 'ERA5', years)
    pieces = []
    for year, filename in zip(years, paths):
        path = Path(filename)
        if not path.is_file():
            kind = 'ERA5 observation' if model is None else f'{model} forecast'
            raise FileNotFoundError(f'Missing saved monthly circulation {kind} anomalies: {path}; generate the monthly anomaly inputs before bootstrapping')
        with xr.open_dataset(path) as ds:
            for key, expected in [('aggregation', 'monthly'), ('season', args.season), ('season_year', year), ('detrended', 0)]:
                if ds.attrs.get(key) != expected:
                    raise ValueError(f'{path}: expected {key}={expected!r}')
            if model is None and ds.attrs.get('observation_source') != 'ERA5':
                raise ValueError(f'{path}: expected observation_source=ERA5')
            if ds.z.attrs.get('units') != 'm':
                raise ValueError(f'{path}: expected geopotential-height anomalies in metres')
            data = ordered_months(ds[VARNAMES].sel(level=LEVELS), get_info(year, args.season)[2])
            if not np.array_equal(data.time.dt.year, season_dates(year, args.season).year):
                raise ValueError(f'{path}: monthly dates do not match season year {year}')
            if model is not None:
                dim = 'number' if model == 'ECMWF' else 'member'
                data = select_members(data, dim, member_limit(args))
            data = data.load()
            if model is not None:
                for variable in VARNAMES:
                    if not bool(np.isfinite(data[variable]).any(dim=['latitude', 'longitude']).all()):
                        raise ValueError(f'{path}: missing monthly circulation for {variable}')
                data = data.mean(dim, keep_attrs=True)
        data = data.rename(time='month').assign_coords(month=get_info(year, args.season)[2])
        pieces.append(data.expand_dims(time=[year]))
    result = xr.concat(pieces, dim='time', join='exact')
    result.attrs.pop('season_year', None)
    return result

def load_observations(args, field, source, apply_detrend=True):
    years = evaluation_years(args)
    if getattr(args, 'aggregation', 'seasonal') == 'monthly':
        if field == 'circ':
            observations = load_monthly_circulation(args, years)
        else:
            from monthly_precipitation_utils import load_monthly_gpcp_series
            observations = load_monthly_gpcp_series(monthly_input_root(args, field), years, args.season)
    elif field == 'circ':
        observations = load_era5_anomalies(args.data_root, years, args.season)
    else:
        observations = load_gpcp_anomalies(args.data_root, years, args.season)
    if args.detrend and apply_detrend:
        observations = detrend_for_source(observations, source)
    return observations

def load_mean_forecast(args, model, field, source, years=None, apply_detrend=True):
    """Select numeric members within each year before taking ensemble means."""
    if getattr(args, 'aggregation', 'seasonal') == 'monthly':
        years = evaluation_years(args) if years is None else list(years)
        if field == 'circ':
            forecast = load_monthly_circulation(args, years, model)
        else:
            from monthly_precipitation_utils import load_monthly_forecast_series
            forecast = load_monthly_forecast_series(monthly_input_root(args, field), model, years, args.season, member_count=member_limit(args))
        return detrend_for_source(forecast, source) if args.detrend and apply_detrend else forecast
    loader = load_forecast_series
    years = evaluation_years(args) if years is None else list(years)
    mean, _ = loader(args.data_root, model, years, args.season, precipitation=field == 'tp', member_count=member_limit(args), ensemble_mean=True)
    forecast = mean if field == 'circ' else mean['tp']
    return detrend_for_source(forecast, source) if args.detrend and apply_detrend else forecast

def source_paths(args, model, field, source, years=None):
    if getattr(args, 'aggregation', 'seasonal') == 'monthly':
        label = 'ECMWF' if model == 'ECMWF' else f'NeuralGCM_{model}_{DEG}'
        suffix = '_tp' if field == 'tp' else ''
        years = evaluation_years(args) if years is None else years
        directory = monthly_input_root(args, field) / forecast_product_name(model)
        return [str(directory / f'{label}{suffix}_ensmembers_ano_init-{get_info(year, args.season)[0]}_{args.season}_monthly_interp{source}.nc') for year in years]
    directory = anomaly_directory
    label = 'ECMWF' if model == 'ECMWF' else f'NeuralGCM_{model}_{DEG}'
    suffix = '_tp' if field == 'tp' else ''
    years = evaluation_years(args) if years is None else years
    return [str(directory(args.data_root, model, precipitation=field == 'tp') / f'{label}{suffix}_ensmembers_ano_init-{get_info(year, args.season)[0]}_{args.season}_interp{source}.nc') for year in years]

def comparison_output_path(args, comparator, field, source, rpss=False):
    branch = field
    directory = metric_output_root(args) / branch
    if rpss:
        directory = directory / 'RPSS'
    directory = exclusion_directory(directory, args)
    member_tag = 'allmembers' if args.all_members else '25members'
    statistic = 'RPSS' if rpss else 'TCC_RMSE'
    aggregation_tag = '_monthly' if getattr(args, 'aggregation', 'seasonal') == 'monthly' else ''
    override = getattr(args, 'output_dir', None)
    output_directory = exclusion_directory(override, args) if override else directory / 'bootstrap'
    return output_directory / f'{statistic}_difference_{field}_{system_label(args.baseline)}-{system_label(comparator)}_{args.season}{aggregation_tag}_{args.year_start}-{args.year_end}_interp{source}_{member_tag}{exclusion_suffix(args)}.nc'

def comparison_attributes(args, comparator, field, source, observations=None):
    requested = list(range(args.year_start, args.year_end + 1))
    years = evaluation_years(args) if observations is None else np.asarray(observations.time.values, dtype=int).tolist()
    attributes = {**exclusion_metadata(args, years), **metric_attributes(member_limit(args), args.detrend), 'system1': system_label(args.baseline), 'system2': system_label(comparator), 'baseline': args.baseline, 'comparator': comparator, 'component': 'anomaly', 'observation_source': source, 'season': args.season, 'aggregation': getattr(args, 'aggregation', 'seasonal'), 'evaluation_years': f'{args.year_start}-{args.year_end}', 'number_of_years': len(years), 'requested_number_of_years': len(requested), 'evaluation_years_used': json.dumps(years), 'evaluation_years_excluded': json.dumps([year for year in requested if year not in years]), 'year_definition': 'initialization year; DJF uses December of that year and January-February of the following year', 'bootstrap_dimension': 'time', 'bootstrap_method': 'paired percentile bootstrap over years; same sampled years for both systems and observations', 'bootstrap_replicates': args.n_bootstrap, 'bootstrap_confidence': args.confidence, 'bootstrap_block_length_years': args.block_length, 'bootstrap_seed': args.seed, 'difference_definition': 'system1 (baseline) minus system2 (comparator)', 'interpretation': 'positive TCC/RPSS difference or negative RMSE difference favors the baseline', 'missing_data_policy': 'common finite years for both systems and observations at each grid cell', 'multiple_testing_correction': 'none', 'source_files': json.dumps(source_paths(args, args.baseline, field, source, years) + source_paths(args, comparator, field, source, years)), 'trend_fit_sample': 'common finite years of both forecasts and observations before fitting', 'bootstrap_block_sequence': 'retained calendar years; blocks do not cross excluded-year gaps'}
    if getattr(args, 'aggregation', 'seasonal') == 'monthly':
        attributes.update(calendar_months=json.dumps(get_info(args.year_start, args.season)[2]), observation_files=json.dumps(monthly_observation_paths(args, field, source, years)), monthly_evaluation='independent calendar months; paired resampling of season years', trend_fit_sample='common finite years within each month/grid cell before fitting')
    return attributes

def paired_bootstrap_indices(n_years, n_bootstrap, block_length, seed, years=None):
    """Sample accepted years; retain calendar-consecutive circular moving blocks."""
    if not 1 <= block_length <= n_years:
        raise ValueError('block-length must be between 1 and the number of accepted years')
    rng = np.random.default_rng(seed)
    if block_length == 1:
        return rng.integers(0, n_years, size=(n_bootstrap, n_years))
    n_blocks = int(np.ceil(n_years / block_length))
    if years is None or np.all(np.diff(years) == 1):
        starts = rng.integers(0, n_years, size=(n_bootstrap, n_blocks))
    else:
        years = np.asarray(years, dtype=int)
        if len(years) != n_years or np.any(np.diff(years) <= 0):
            raise ValueError('Bootstrap years must be unique, increasing, and match n_years')
        candidates = (np.arange(n_years)[:, None] + np.arange(block_length)) % n_years
        adjacent = (np.diff(years[candidates], axis=1) == 1) | (candidates[:, 1:] == 0)
        allowed = candidates[adjacent.all(axis=1)]
        if not len(allowed) or len(np.unique(allowed)) != n_years:
            raise ValueError('block-length cannot represent every retained year without crossing excluded-year gaps; reduce it')
        starts = rng.choice(allowed[:, 0], size=(n_bootstrap, n_blocks))
    indices = (starts[..., None] + np.arange(block_length)) % n_years
    return indices.reshape(n_bootstrap, -1)[:, :n_years]

def write_comparison(output, path, overwrite=False, exclude_ngcm_training=False):
    if path.exists() and (not overwrite):
        raise FileExistsError(f'Output exists; use --overwrite: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {name: {'zlib': True, 'complevel': 4} for name in output.data_vars}
    write_metric(output, path, exclude_ngcm_training, encoding=encoding)
    print(f'Wrote {path}', flush=True)
