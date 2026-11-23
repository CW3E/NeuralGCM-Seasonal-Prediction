"""Shared observation loading and CLI options from the original evaluation scripts."""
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
import calendar
import glob
import re
from pathlib import Path
import sys

import numpy as np
import xarray as xr
import xskillscore as xs
from scipy import signal


DATA_ROOT = Path(f'{PROJECT_ROOT}/data')
METRICS_ROOT = DATA_ROOT.parent / 'metrics'
DEG = '2.8deg'
LEVELS = [200, 500, 700, 850, 1000]
VARNAMES = ['z', 'q', 't', 'u', 'v']
YEARS_CLIM = list(range(1991, 2021))
FORCINGS = ['ECMWFAnom', 'ECMWFforcings', 'PersistAnom', 'ERA5']
# Explicit units of precipitation in the raw monthly forecast files.
RAW_PRECIP_UNITS = {
    'ECMWFAnom': 'm/6h',
    'PersistAnom': 'm/6h',
    'ECMWFforcings': 'mm/day',
    'ERA5': 'mm/day',
}
PRECIP_TO_MM_DAY = {'mm/day': 1, 'm/6h': 4000, 'm/day': 1000, 'm/s': 86400000}
G = 9.80665


def get_info(year, season):
    """Use the initialization/December year for DJF, and the calendar year for JJA."""
    if season == 'DJF':
        end_year = year + 1
        last_day = calendar.monthrange(end_year, 2)[1]
        return f'{year}-11-01', f'{end_year}-02-{last_day:02d}', [12, 1, 2], year, '11'
    if season == 'JJA':
        return f'{year}-05-01', f'{year}-08-31', [6, 7, 8], year, '05'
    raise ValueError('Season should be DJF or JJA')


def anomaly_arguments(description, neuralgcm=False, precipitation=False, aggregation=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('year_start', type=int, help='First season year (DJF uses the December/initialization year).')
    parser.add_argument('year_end', type=int)
    parser.add_argument('season', choices=['JJA', 'DJF'])
    if neuralgcm:
        parser.add_argument('forcing', choices=FORCINGS)
    if aggregation:
        parser.add_argument('--aggregation', choices=['seasonal', 'monthly'], default='seasonal')
        parser.add_argument('--anomalies-root', type=Path,
                            help='Root of monthly anomalies, including product-specific subdirectories.')
    add_member_options(parser)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--forecast-dir', type=Path, help='Override the raw forecast directory; no automatic _old fallback.')
    parser.add_argument('--climatology-dir', type=Path, help='Override this model-specific forecasts/climatology directory.')
    parser.add_argument('--output-dir', type=Path, help='Override this model-specific anomaly directory.')
    if neuralgcm and precipitation:
        parser.add_argument('--forecast-precip-units', choices=['mm/day', 'm/6h', 'm/day'],
                            help='Override RAW_PRECIP_UNITS for this system; outputs are always mm/day.')
        parser.add_argument('--climatology-precip-units', choices=['mm/day', 'm/day', 'm/6h'], default='mm/day',
                            help='Climatologies are mm/day; other units are explicit legacy-input overrides.')
    args = parser.parse_args()
    if args.year_start > args.year_end:
        parser.error('year_start must not exceed year_end')
    if neuralgcm and precipitation and args.forecast_precip_units is None:
        args.forecast_precip_units = RAW_PRECIP_UNITS[args.forcing]
    return args


def evaluation_arguments(description, monthly=False, enso=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('season', choices=['JJA', 'DJF'])
    if monthly:
        parser.add_argument('--aggregation', choices=['seasonal', 'monthly'], default='seasonal')
        parser.add_argument('--anomalies-root', type=Path, help='Root of saved monthly precipitation anomalies.')
    parser.add_argument('--year-start', type=int, help='Default: 1981 for either season.')
    parser.add_argument('--year-end', type=int, help='Default: 2024 for either season.')
    parser.add_argument('--models', nargs='+', choices=FORCINGS + ['ECMWF'],
                        default=['ECMWFAnom', 'PersistAnom', 'ECMWF'])
    add_member_options(parser)
    add_training_exclusion_option(parser)
    parser.add_argument('--detrend', action='store_true', help='Linearly detrend forecasts and observations across evaluation years before scoring.')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--metrics-root', type=Path, default=METRICS_ROOT,
                        help=f'Metric output root (default: {METRICS_ROOT}).')
    parser.add_argument('--extra-metrics', action='store_true',
                        help='Also reproduce legacy circulation indices or regional precipitation PCC/SSR.')
    if enso:
        from enso_evaluation_utils import add_enso_options, validate_enso_options
        add_enso_options(parser)
    args = parser.parse_args()
    if monthly and args.aggregation == 'monthly' and args.extra_metrics:
        parser.error('--extra-metrics is only supported with --aggregation seasonal')
    if monthly and args.aggregation == 'seasonal' and args.anomalies_root is not None:
        parser.error('--anomalies-root applies only to --aggregation monthly')
    if args.year_start is None:
        args.year_start = 1981
    if args.year_end is None:
        args.year_end = 2024
    if args.year_end <= args.year_start:
        parser.error('TCC requires at least two target years')
    validate_evaluation_years(args, parser, minimum=2)
    if enso:
        validate_enso_options(args, parser)
        if args.exclude_ngcm_training and args.remove_enso:
            validate_evaluation_years(args, parser, minimum=4 if args.detrend else 3)
    return args


def forecast_product_name(model):
    return 'ECMWF_seasonal_forecasts' if model == 'ECMWF' else f'NeuralGCM_forecasts_{model}_{DEG}_6h'


def climatology_directory(root, model):
    return Path(root).parent / 'forecasts' / 'climatology' / forecast_product_name(model)


def anomaly_directory(root, model, precipitation=False):
    field = 'tp' if precipitation else 'circ'
    return Path(root).parent / 'forecasts' / f'seasonal_anomalies_{field}' / forecast_product_name(model)


def precipitation_to_mm_day(tp, units):
    """Convert explicitly declared raw units; preserve missing values and metadata."""
    if units not in PRECIP_TO_MM_DAY:
        raise ValueError(f'Unsupported precipitation units: {units}')
    result = tp * PRECIP_TO_MM_DAY[units]
    result.attrs = dict(tp.attrs, units='mm/day', source_units=units)
    return result


def climatology_arguments(description, precipitation=False, neuralgcm=True):
    parser = argparse.ArgumentParser(description=description)
    if neuralgcm:
        parser.add_argument('forcing', choices=FORCINGS, help='Forecast system selected by the Bash launcher.')
    parser.add_argument('--year-start', type=int, required=True, help='First initialization year, inclusive.')
    parser.add_argument('--year-end', type=int, required=True, help='Last initialization year, inclusive.')
    add_member_options(parser)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, help='Override this model-specific climatology directory.')
    if precipitation:
        parser.add_argument('--forecast-precip-units', choices=['mm/day', 'm/6h', 'm/day'],
                            help='Override RAW_PRECIP_UNITS for the selected system.')
    args = parser.parse_args()
    if args.year_start > args.year_end:
        parser.error('year_start must not exceed year_end')
    return args


def calculate_ngcm_climatology(forcing, root, precipitation=False, member_count=25,
                               raw_units=None, years=None, output_dir=None):
    """Equal-member, equal-year monthly climatology, with precipitation in mm/day."""
    if years is None or len(years) == 0:
        raise ValueError("Climatology initialization years must be explicitly provided")
    directory = forecast_directory(root, forcing)
    output_dir = Path(output_dir) if output_dir is not None else climatology_directory(root, forcing)
    output_dir.mkdir(parents=True, exist_ok=True)
    units = raw_units or RAW_PRECIP_UNITS[forcing]
    if precipitation:
        print(f'Raw precipitation: {units}; output: mm/day; factor: {PRECIP_TO_MM_DAY[units]}', flush=True)
    for season in ['JJA', 'DJF']:
        annual = []
        for year in years:
            print(f'NeuralGCM {forcing} climatology: {season} {year}', flush=True)
            start, _, months, _, initial_month = get_info(year, season)
            pattern = directory / f'{year}{initial_month}/{DEG}/predictions_{start}_{DEG}_{forcing}_member*_{season}_monthly.nc'
            with open_ngcm_members(pattern) as raw:
                members = select_members(raw, 'member', member_count)
                if precipitation:
                    data = members[['precipitation']]
                    data['precipitation'] = precipitation_to_mm_day(data['precipitation'], units)
                    data = data.transpose('member', 'time', ..., 'latitude', 'longitude')
                else:
                    data = members.drop_vars(['precipitation', 'surface'], errors='ignore')
                    data = data.transpose('member', 'time', 'level', 'latitude', 'longitude')
                monthly = select_season(data, months).mean('member', keep_attrs=True).load()
            if annual:
                monthly = monthly.assign_coords(time=annual[0].time)
            annual.append(monthly)
        climatology = xr.concat(annual, dim='year', join='exact').mean('year', keep_attrs=True)
        climatology.attrs.update(forecast_system=forcing,
                                 climatology_period=f'{years[0]}-{years[-1]}',
                                 ensemble_selection='all' if member_count is None else f'first{member_count}')
        if precipitation:
            climatology['precipitation'].attrs.update(units='mm/day', source_units=units)
        initial_month = '05' if season == 'JJA' else '11'
        suffix = '_tp' if precipitation else ''
        path = output_dir / f'NeuralGCM_{forcing}{suffix}_climatology_initial-{initial_month}-01_{years[0]}-{years[-1]}_{season}_monthly.nc'
        climatology.to_netcdf(path)
        print(f'Saved {path}', flush=True)


def forecast_directory(root, model):
    if model == 'ECMWF':
        return root / 'ECMWF_seasonal_forecasts/monthly'
    return root / f'NeuralGCM_forecasts_{model}_{DEG}_6h'


def seasonal_precipitation_rate(tp):
    """Monthly mm/day -> monthly totals -> seasonal mean mm/day, including leap days."""
    if tp.sizes.get('time') != 3 or len(set(tp.time.dt.month.values)) != 3:
        raise ValueError('Expected exactly three distinct seasonal months')
    days_in_month = tp.time.dt.days_in_month
    return (tp * days_in_month).sum('time', keepdims=True) / days_in_month.sum('time')


def select_season(ds, months):
    ds = ds.sel(time=ds.time.dt.month.isin(months))
    if ds.sizes['time'] != len(months) or set(ds.time.dt.month.values) != set(months):
        raise ValueError(f'Expected one monthly value for each of {months}')
    return ds


def calculate_era5_anomalies(root, years, season):
    """Calculate circulation anomalies from monthly data and supplied climatologies."""
    directory = root / 'ERA5/monthly'
    clim = []
    for var in VARNAMES:
        with xr.open_dataset(directory / f'ERA5.{var}.clim.1991-2020.{season}.nc') as ds:
            clim.append(ds[[var]].sel(level=LEVELS).load())
    ds_era5_clim_mean = xr.merge(clim)
    ds_era5_clim_mean['z'] = ds_era5_clim_mean['z'] / G
    anomalies = []
    for year in years:
        _, _, months, _, _ = get_info(year, season)
        variables = []
        for var in VARNAMES:
            pieces = []
            for calendar_year in ([year, year + 1] if season == 'DJF' else [year]):
                with xr.open_dataset(directory / var / f'ERA5.{var}.{calendar_year}.mon.nc') as ds:
                    ds = ds.rename({old: new for old, new in
                                    [('valid_time', 'time'), ('pressure_level', 'level')] if old in ds})
                    ds = ds.drop_vars(['number', 'expver'], errors='ignore')
                    wanted = [12] if season == 'DJF' and calendar_year == year else months
                    if season == 'DJF' and calendar_year == year + 1:
                        wanted = [1, 2]
                    pieces.append(ds[[var]].sel(time=ds.time.dt.month.isin(wanted), level=LEVELS).load())
            variables.append(select_season(xr.concat(pieces, dim='time'), months))
        ds_era5 = xr.merge(variables)
        ds_era5['z'] = ds_era5['z'] / G
        anomaly = ds_era5.mean('time', keepdims=True) - ds_era5_clim_mean
        anomalies.append(anomaly.assign_coords(time=[year]))
    return xr.concat(anomalies, dim='time')


def era5_anomaly_path(root, year, season):
    """One undetrended seasonal observation file, with December-year DJF labels."""
    get_info(year, season)  # Validate the selected season.
    return Path(root) / 'ERA5/monthly/anomalies' / f'ERA5.circulation.anomalies.{year}.{season}.nc'


def load_saved_era5_anomaly(path, year, season):
    """Reject mismatched or detrended observations before reusing saved fields."""
    with xr.open_dataset(path) as ds:
        expected = {'observation_source': 'ERA5', 'season': season,
                    'climatology_period': '1991-2020', 'seasonal_weighting': 'equal monthly means',
                    'detrended': 0}
        for key, value in expected.items():
            if ds.attrs.get(key) != value:
                raise ValueError(f'{path}: {key} disagrees with the ERA5 anomaly definition; '
                                 'regenerate with calculate_anomalies_era5.py --overwrite')
        if ds.sizes.get('time') != 1 or 'time' not in ds.coords or ds.time.item() != year:
            raise ValueError(f'{path}: expected one time coordinate equal to season year {year}')
        result = ds[VARNAMES].sel(level=LEVELS).load()
        if result['z'].attrs.get('units') != 'm':
            raise ValueError(f'{path}: expected geopotential-height anomalies in metres')
    return result


def load_era5_anomalies(root, years, season):
    """Reuse saved seasonal observations; calculate absent years without writing.

    Cached fields are always undetrended. Existing metric-stage detrending is
    applied by the callers after loading, so original/detrended runs share inputs.
    """
    root = Path(root)
    years = [int(year) for year in years]
    if not years:
        raise ValueError('At least one ERA5 evaluation year is required')
    paths = {year: era5_anomaly_path(root, year, season) for year in years}
    missing = list(dict.fromkeys(year for year in years if not paths[year].is_file()))
    calculated = calculate_era5_anomalies(root, missing, season) if missing else None
    pieces = []
    for year in years:
        if paths[year].is_file():
            pieces.append(load_saved_era5_anomaly(paths[year], year, season))
        else:
            pieces.append(calculated.sel(time=[year]))
    result = xr.concat(pieces, dim='time', join='exact')
    if len(years) > 1:
        # Per-file dates and provenance do not describe a multi-year series.
        for key in ['season_year', 'season_start', 'season_end', 'monthly_source_files']:
            result.attrs.pop(key, None)
    return result


def load_gpcp_anomalies(root, years, season):
    """Preserve the existing physical GPCP baseline while relabeling DJF years."""
    # The original DJF baseline used Jan/Feb years 1991-2020. Those same winters
    # are December years 1990-2019; shifting the baseline would change old scores.
    years_clim = [year - 1 for year in YEARS_CLIM] if season == 'DJF' else YEARS_CLIM
    with xr.open_dataset(root / 'GPCP/precip.mon.mean.nc') as ds:
        tp_gpcp = ds['precip'].rename({'lat': 'latitude', 'lon': 'longitude'})
        seasonal_rates = []
        for year in sorted(set(years) | set(years_clim)):
            dates = ([f'{year}-12', f'{year+1}-01', f'{year+1}-02'] if season == 'DJF'
                     else [f'{year}-06', f'{year}-07', f'{year}-08'])
            monthly = xr.concat([tp_gpcp.sel(time=date) for date in dates], dim='time')
            seasonal_rates.append(seasonal_precipitation_rate(monthly).assign_coords(time=[year]).load())
    tp_gpcp_mean = xr.concat(seasonal_rates, dim='time')
    gpcp_clim_mean = tp_gpcp_mean.sel(time=years_clim).mean('time')
    anomaly = tp_gpcp_mean.sel(time=years) - gpcp_clim_mean
    anomaly.attrs['units'] = 'mm/day'
    return anomaly


def load_forecast_anomaly(root, model, year, season, precipitation=False, member_count=25):
    start_time, _, _, _, _ = get_info(year, season)
    label = 'ECMWF' if model == 'ECMWF' else f'NeuralGCM_{model}_{DEG}'
    suffix = '_tp' if precipitation else ''
    grid = 'GPCP' if precipitation else 'ERA5'
    path = (anomaly_directory(root, model, precipitation) /
            f'{label}{suffix}_ensmembers_ano_init-{start_time}_{season}_interp{grid}.nc')
    with xr.open_dataset(path) as ds:
        ds = ds[['tp'] if precipitation else VARNAMES]
        member_dim = 'number' if model == 'ECMWF' else 'member'
        if member_dim == 'member' and member_dim not in ds.coords and member_dim in ds.dims:
            # Historical open_mfdataset sorted member0_, member10_, ... member1_.
            # Recover that known file order before selecting numeric IDs 0-24.
            labels = sorted(range(ds.sizes[member_dim]), key=lambda value: f'member{value}_')
            ds = ds.assign_coords({member_dim: labels})
        ds = select_members(ds, member_dim, member_count).load()
    member_dim = 'number' if model == 'ECMWF' else 'member'
    if member_dim not in ds.dims or ds.sizes.get('time') != 1:
        raise ValueError(f'Expected {member_dim} and one seasonal time value in {path}')
    # The old keepdims mean leaves a dimension without a coordinate. Set target-year
    # coordinates before xarray aligns observations and forecasts.
    return ds.assign_coords(time=[year]), member_dim


def write_tcc_rmse(observation, forecast, directory, label, season, year_start, year_end, precipitation=False, member_count=25, detrended=False, enso_metadata=None, exclude_ngcm_training=False):
    from training_exclusion_utils import writer_exclusion_metadata, EXCLUSION_TAG
    observation, forecast = xr.align(observation, forecast, join='exact')
    tag = EXCLUSION_TAG if exclude_ngcm_training else ''
    metadata = writer_exclusion_metadata(exclude_ngcm_training, observation.time.values)
    weights = np.cos(np.deg2rad(observation.latitude))
    weights = weights.expand_dims({'longitude': observation.longitude})
    weights = (weights / weights.mean()).transpose('latitude', 'longitude')
    # Same temporal and cosine-latitude-weighted spatial metrics as the old scripts.
    rmse_mean_temporal = xs.rmse(observation, forecast, dim=['time'])
    corr_mean_temporal = xs.pearson_r(observation, forecast, dim=['time'])
    p_mean_temporal = xs.pearson_r_p_value(observation, forecast, dim=['time'])
    rmse_mean_spatial = xs.rmse(observation, forecast, dim=['latitude', 'longitude'], weights=weights, skipna=True)
    corr_mean_spatial = xs.pearson_r(observation, forecast, dim=['latitude', 'longitude'], weights=weights, skipna=True)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = '_tp' if precipitation else ''
    for name, value in [('RMSE_temporal', rmse_mean_temporal), ('Corr_temporal', corr_mean_temporal),
                        ('Pvalue_temporal', p_mean_temporal), ('RMSE_spatial', rmse_mean_spatial),
                        ('Corr_spatial', corr_mean_spatial)]:
        metric, axis = name.split('_')
        value.attrs.update(metric_attributes(member_count, detrended))
        if enso_metadata:
            value.attrs.update(enso_metadata)
            if isinstance(value, xr.DataArray):
                value = value.to_dataset(name=value.name or 'tp')
                value.attrs.update(metric_attributes(member_count, detrended))
                value.attrs.update(enso_metadata)
        value.attrs.update(metadata)
        write_metric(value, directory / f'{metric}{suffix}_{axis}_{label}_{season}_mean_{year_start}-{year_end}{tag}.nc', exclude_ngcm_training)


def add_member_options(parser):
    parser.add_argument('--all-members', action='store_true',
                        help='Use all available members; the default selects the first 25 numeric member IDs.')


def member_limit(args):
    return None if args.all_members else 25


def select_members(ds, member_dim, member_count=25):
    """Sort actual numeric member IDs before taking a fixed-size ensemble."""
    if member_dim not in ds.dims:
        raise ValueError(f'Missing ensemble dimension: {member_dim}')
    if member_dim not in ds.coords:
        ds = ds.assign_coords({member_dim: np.arange(ds.sizes[member_dim])})
    if len(np.unique(ds[member_dim])) != ds.sizes[member_dim]:
        raise ValueError('Duplicate ensemble member IDs')
    ds = ds.sortby(member_dim)
    if member_count is not None:
        if ds.sizes[member_dim] < member_count:
            raise ValueError(f'Need {member_count} members, found {ds.sizes[member_dim]}; use --all-members for a smaller ensemble.')
        ds = ds.isel({member_dim: slice(0, member_count)})
        if not np.array_equal(ds[member_dim].values, np.arange(member_count)):
            raise ValueError(f'Expected numeric member IDs 0-{member_count-1}; a required member is missing.')
    return ds


def open_ngcm_members(pattern):
    """Give raw member files their numeric IDs rather than lexical positions."""
    paths = glob.glob(str(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    pairs = []
    for path in paths:
        match = re.search(r'_member(\d+)_', Path(path).name)
        if not match:
            raise ValueError(f'Cannot identify ensemble member: {path}')
        pairs.append((int(match.group(1)), path))
    pairs.sort()
    if len({number for number, path in pairs}) != len(pairs):
        raise ValueError(f'Duplicate member files: {pattern}')
    return xr.open_mfdataset([path for number, path in pairs],
                             concat_dim=[xr.IndexVariable('member', [number for number, path in pairs])],
                             combine='nested')


def metric_output_root(args):
    """Keep each ensemble-size/detrending choice separate from existing results."""
    root = args.metrics_root or METRICS_ROOT
    root = root / ('all_members' if args.all_members else 'members25') / ('detrended' if args.detrend else 'original')
    return root / 'enso_residual' if getattr(args, 'remove_enso', False) else root


def metric_attributes(member_count, detrended):
    return {'ensemble_selection': 'all available members' if member_count is None else f'first {member_count} numeric member IDs',
            'detrended': int(detrended),
            'detrend_method': 'scipy.signal.detrend(type=linear)' if detrended else 'none'}


def load_forecast_series(root, model, years, season, precipitation=False, member_count=25, ensemble_mean=False):
    """Select within each year before averaging; preserve IDs across 25/51 years."""
    pieces = []
    for year in years:
        print(f'Loading {model}: {season} {year}', flush=True)
        ds, member_dim = load_forecast_anomaly(root, model, year, season, precipitation, member_count)
        pieces.append(ds.mean(member_dim) if ensemble_mean else ds)
    return xr.concat(pieces, dim='time', join='outer'), member_dim


def detrend_time(data):
    """Apply scipy.signal.detrend along season years, preserving missing cells.

    Missing values are filled with the least-squares line fitted only to observed
    years before the scipy call, then restored. Such filled points have zero
    residual, so they do not change the fit. This also handles late SEAS5 members
    in --all-members mode without treating absent members as observations.
    """
    if data.sizes.get('time', 0) < 2:
        raise ValueError('Detrending requires at least two evaluation years')
    # Excluded initialization years leave real calendar gaps. Expand only for
    # fitting, then restore the retained cohort; consecutive defaults are unchanged.
    if 'time' in data.coords and np.issubdtype(data.time.dtype, np.integer):
        years = np.asarray(data.time.values, dtype=int)
        if np.any(np.diff(years) > 1) and np.all(np.diff(years) > 0):
            expanded = data.reindex(time=np.arange(years.min(), years.max() + 1))
            result = detrend_time(expanded).sel(time=years)
            result.attrs['detrend_predictor'] = 'initialization year (calendar spacing preserved)'
            return result
    if isinstance(data, xr.Dataset):
        result = data.copy()
        for name in data.data_vars:
            if 'time' in data[name].dims:
                result[name] = detrend_time(data[name])
        return result
    ordered = data.transpose('time', ...)
    values = np.asarray(ordered.values, dtype=np.float64)
    matrix = values.reshape(values.shape[0], -1)
    result = np.full(matrix.shape, np.nan)
    # Bound temporary arrays when detrending global fields with many members.
    for start in range(0, matrix.shape[1], 32768):
        stop = min(start + 32768, matrix.shape[1])
        block = matrix[:, start:stop]
        output = result[:, start:stop]
        finite = np.isfinite(block)
        counts = finite.sum(axis=0)
        complete = counts == matrix.shape[0]
        if complete.any():
            output[:, complete] = signal.detrend(block[:, complete], axis=0, type='linear')
        partial = (counts >= 2) & ~complete
        if partial.any():
            y = block[:, partial]
            valid = finite[:, partial]
            t = np.arange(matrix.shape[0], dtype=float)[:, None]
            count = counts[partial]
            t_mean = (t * valid).sum(axis=0) / count
            y_mean = np.where(valid, y, 0).sum(axis=0) / count
            x = t - t_mean
            slope = (x * np.where(valid, y - y_mean, 0)).sum(axis=0) / (x * x * valid).sum(axis=0)
            fitted = y_mean + slope * x
            filled = np.where(valid, y, fitted)
            residual = signal.detrend(filled, axis=0, type='linear')
            output[:, partial] = np.where(valid, residual, np.nan)
    result = ordered.copy(data=result.reshape(values.shape)).transpose(*data.dims)
    result.attrs['detrended'] = 1
    result.attrs['detrend_method'] = 'scipy.signal.detrend(type=linear)'
    return result


