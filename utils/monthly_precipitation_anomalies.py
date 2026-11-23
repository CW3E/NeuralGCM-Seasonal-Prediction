"""Generate undetrended monthly precipitation anomalies; no metric calculation."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import gc

import numpy as np
import pandas as pd
import xarray as xr

from seasonal_evaluation_utils import (DEG, YEARS_CLIM, RAW_PRECIP_UNITS, get_info,
    forecast_directory, climatology_directory, open_ngcm_members, precipitation_to_mm_day,
    select_members, member_limit, forecast_product_name)
from monthly_precipitation_utils import (ordered_months, season_dates, monthly_anomaly_root,
                                         monthly_forecast_path)


def load_monthly_gpcp(root, years, season):
    """Month-specific mm/day anomalies using the existing physical GPCP baseline.

    For DJF, December's reference years are 1990–2019 and Jan/Feb's are
    1991–2020, matching the winters used by the seasonal evaluator.
    """
    months = get_info(years[0], season)[2]
    baseline_years = [year - 1 for year in YEARS_CLIM] if season == 'DJF' else YEARS_CLIM
    with xr.open_dataset(root / 'GPCP/precip.mon.mean.nc') as raw:
        tp = raw['precip'].rename({'lat': 'latitude', 'lon': 'longitude'})
        pieces = []
        for year in sorted(set(years) | set(baseline_years)):
            dates = season_dates(year, season)
            # Select by calendar month; dates need not be stamped on the first day.
            monthly = xr.concat([tp.sel(time=f'{date:%Y-%m}') for date in dates], dim='time')
            monthly = ordered_months(monthly, months)
            pieces.append(monthly.rename(time='month').assign_coords(month=months)
                          .expand_dims(time=[year]).load())
    rates = xr.concat(pieces, dim='time', join='exact')
    anomaly = rates.sel(time=years) - rates.sel(time=baseline_years).mean('time')
    anomaly = anomaly.rename('tp')
    anomaly.attrs.update(units='mm/day', observation_source='GPCP', aggregation='monthly',
                         climatology_period='1991-2020 (Jan/Feb years for DJF)', detrended=0)
    return anomaly


def load_monthly_model(root, model, year, season, forecast_dir=None, climatology_dir=None,
                       forecast_units=None, climatology_units='mm/day'):
    """Subtract each lead month's climatology on the native grid, before regridding."""
    start, _, months, _, initial_month = get_info(year, season)
    directory = forecast_dir or forecast_directory(root, model)
    clim_dir = climatology_dir or climatology_directory(root, model)
    if model == 'ECMWF':
        path = directory / f'ECMWF_{year}_{initial_month}_tp_monthly.grib'
        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'indexpath': ''}) as raw:
            # GRIB validity marks the end of each averaging month, as in seasonal tp.
            dates = pd.to_datetime(raw.valid_time.values) - pd.DateOffset(months=1)
            tp = raw['tprate'].drop_vars(['time', 'valid_time'], errors='ignore')
            tp = tp.assign_coords(step=dates.values).rename(step='time')
            tp = ordered_months(tp, months).load()
        tp = precipitation_to_mm_day(tp, 'm/s')
        path = clim_dir / f'ECMWF_tp_climatology_initial-{initial_month}-01_1991-2020_6months.nc'
        with xr.open_dataset(path) as ds:
            # Lead 0 is initialization month; leads 1,2,3 are the target season.
            clim = ds.tprate.isel(step=[1, 2, 3]).rename(step='time').load()
        member_dim = 'number'
    else:
        pattern = directory / f'{year}{initial_month}/{DEG}/predictions_{start}_{DEG}_{model}_member*_{season}_monthly.nc'
        with open_ngcm_members(pattern) as raw:
            tp = raw['precipitation']
            if 'surface' in tp.dims:
                tp = tp.squeeze('surface', drop=True)
            tp = ordered_months(tp, months).transpose('member', 'time', 'latitude', 'longitude').load()
        tp = precipitation_to_mm_day(tp, forecast_units or RAW_PRECIP_UNITS[model])
        path = clim_dir / f'NeuralGCM_{model}_tp_climatology_initial-{initial_month}-01_1991-2020_{season}_monthly.nc'
        with xr.open_dataset(path) as ds:
            clim = ds.precipitation
            if 'surface' in clim.dims:
                clim = clim.squeeze('surface', drop=True)
            clim = precipitation_to_mm_day(ordered_months(clim, months), climatology_units).load()
        member_dim = 'member'
    # The shared member loader aligns time axes with an outer join. A member
    # missing a whole month must not silently reduce that month's ensemble size.
    if not bool(np.isfinite(tp).any(dim=['latitude', 'longitude']).all()):
        raise ValueError(f'Missing monthly precipitation for at least one {member_dim} '
                         f'in {model} {season} {year}')
    # Both supplied climatologies are already mm/day. Align lead months rather
    # than their reference-year dates; otherwise xarray drops the target years.
    clim = clim.assign_coords(time=tp.time)
    tp, clim = xr.align(tp, clim, join='exact')
    anomaly = (tp - clim).rename('tp')
    anomaly.attrs.update(units='mm/day', source_units=tp.attrs['source_units'],
                         aggregation='monthly', climatology_period='1991-2020', detrended=0)
    return anomaly, member_dim


def calculate_monthly_tp(args, model):
    """Write monthly GPCP and model anomalies, preserving existing product names."""
    import xesmf as xe

    years = list(range(args.year_start, args.year_end + 1))
    output = args.anomalies_root or monthly_anomaly_root(args.data_root)
    product_dir = args.output_dir or output / forecast_product_name(model)
    product_dir.mkdir(parents=True, exist_ok=True)
    observation = load_monthly_gpcp(args.data_root, years, args.season)
    obs_dir = output / 'GPCP'
    obs_dir.mkdir(parents=True, exist_ok=True)
    for year in years:
        annual = observation.sel(time=year, drop=True).rename(month='time')
        annual = annual.assign_coords(time=season_dates(year, args.season)).to_dataset()
        annual.attrs.update(aggregation='monthly', season=args.season, season_year=year, detrended=0)
        annual.to_netcdf(obs_dir / f'GPCP_tp_ano_{year}_{args.season}_monthly.nc')
    target_grid = xr.Dataset(coords={'latitude': observation.latitude, 'longitude': observation.longitude})
    regridder = None
    for year in years:
        print(f'Monthly precipitation anomalies: {model} {args.season} {year}', flush=True)
        native, member_dim = load_monthly_model(args.data_root, model, year, args.season,
            forecast_dir=args.forecast_dir, climatology_dir=args.climatology_dir,
            forecast_units=getattr(args, 'forecast_precip_units', None),
            climatology_units=getattr(args, 'climatology_precip_units', 'mm/day'))
        select_members(native, member_dim, member_limit(args))
        if regridder is None:
            regridder = xe.Regridder(native, target_grid, method='conservative', periodic=True)
        members = regridder(native).rename('tp')
        members.attrs.update(native.attrs)
        mean = select_members(members, member_dim, member_limit(args)).mean(member_dim, keep_attrs=True)
        for kind, anomaly in [('ensmembers', members), ('ensmean', mean)]:
            ds = anomaly.to_dataset()
            ds.attrs.update(aggregation='monthly', season=args.season, season_year=year, detrended=0,
                            ensemble_mean_selection='all' if args.all_members else 'first25')
            # --output-dir keeps its established meaning: this model's directory.
            path = product_dir / monthly_forecast_path(output, model, year, args.season, kind).name
            ds.to_netcdf(path)
        del native, members, mean, ds
        gc.collect()
    print(f'Saved monthly {model} anomalies: {product_dir}', flush=True)
