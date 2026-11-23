"""SEAS5 seasonal or monthly circulation anomalies; based on scripts/evaluate_multiyears_ecmwf.py."""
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
import xesmf as xe

from seasonal_evaluation_utils import (anomaly_arguments, forecast_directory, climatology_directory,
                                       anomaly_directory, select_season,
                                       get_info, LEVELS, VARNAMES, G, forecast_product_name)

from monthly_precipitation_utils import ordered_months, season_dates


def main():
    from seasonal_evaluation_utils import select_members, member_limit

    args = anomaly_arguments(__doc__, aggregation=True)
    season = args.season
    dir_ec = args.forecast_dir or forecast_directory(args.data_root, 'ECMWF')
    dir_clim = args.climatology_dir or climatology_directory(args.data_root, 'ECMWF')
    monthly = args.aggregation == 'monthly'
    aggregation_suffix = '_monthly' if monthly else ''
    monthly_root = args.anomalies_root or args.data_root.parent / 'forecasts/monthly_anomalies_circ'
    default_output = (monthly_root / forecast_product_name('ECMWF') if monthly else
                      anomaly_directory(args.data_root, 'ECMWF', precipitation=False))
    output_dir = args.output_dir or default_output
    output_dir.mkdir(parents=True, exist_ok=True)
    month_initial = '11' if season == 'DJF' else '05'
    with xr.open_dataset(args.data_root / f'ERA5/monthly/ERA5.z.clim.1991-2020.{season}.nc') as ds:
        target_grid = ds[['latitude', 'longitude']].load()
    with xr.open_dataset(dir_clim / f'ECMWF_climatology_initial-{month_initial}-01_1991-2020_6months.nc') as ds:
        ds_ecmwf_clim = ds.rename({'step': 'time', 'isobaricInhPa': 'level'})
        ds_ecmwf_clim = ds_ecmwf_clim.sel(time=[1, 2, 3], level=LEVELS)[VARNAMES]
        ds_ecmwf_clim['z'] = ds_ecmwf_clim['z'] / G
        if monthly:
            ds_ecmwf_clim = ds_ecmwf_clim.load()
        else:
            ds_ecmwf_clim_mean = ds_ecmwf_clim.mean('time').load()

    for year in range(args.year_start, args.year_end + 1):
        print(f'ECMWF: {season} {year}', flush=True)
        start_time, _, months, initial_year, initial_month = get_info(year, season)
        path = dir_ec / f'ECMWF_{initial_year}_{initial_month}_pl_monthly.grib'
        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'indexpath': ''}) as raw:
            # SEAS5 valid_time is the following month's first day.
            time_prev = pd.to_datetime(raw['valid_time'].values) - pd.DateOffset(months=1)
            ds_ecmwf_members = raw.assign_coords(step=time_prev.values).drop_vars('time')
            ds_ecmwf_members = ds_ecmwf_members.rename({'step': 'time', 'isobaricInhPa': 'level'})
            selector = ordered_months if monthly else select_season
            ds_ecmwf_members = selector(ds_ecmwf_members, months).sel(level=LEVELS)[VARNAMES].load()
            if monthly:
                ds_ecmwf_members = ds_ecmwf_members.drop_vars('valid_time', errors='ignore')
        ds_ecmwf_members['z'] = ds_ecmwf_members['z'] / G
        ds_ecmwf = select_members(ds_ecmwf_members, 'number', member_limit(args)).mean('number')
        if monthly:
            if not np.array_equal(ds_ecmwf_members.time.dt.year, season_dates(year, season).year):
                raise ValueError(f'Expected valid months for season year {year} in {season}')
            # Align corresponding lead months, rather than their different reference years.
            climatology = ds_ecmwf_clim.assign_coords(time=ds_ecmwf_members.time)
            members, climatology = xr.align(ds_ecmwf_members, climatology, join='exact')
            ds_ecmwf_members_mean_ano = members - climatology
            # Outer alignment of raw member files must not conceal a missing month.
            for var in VARNAMES:
                valid = np.isfinite(ds_ecmwf_members_mean_ano[var]).any(dim=['latitude', 'longitude'])
                if not bool(valid.all()):
                    raise ValueError(f'Missing monthly circulation for {var} in {season} {year}')
            ds_ecmwf_mean_ano = select_members(ds_ecmwf_members_mean_ano, 'number',
                                               member_limit(args)).mean('number')
        else:
            ds_ecmwf_mean_ano = ds_ecmwf.mean('time', keepdims=True) - ds_ecmwf_clim_mean
            ds_ecmwf_members_mean_ano = ds_ecmwf_members.mean('time', keepdims=True) - ds_ecmwf_clim_mean
        regridder = xe.Regridder(ds_ecmwf_members_mean_ano, target_grid, method='bilinear', periodic=True)
        ds_ecmwf_members_mean_ano = regridder(ds_ecmwf_members_mean_ano)
        ds_ecmwf_mean_ano = regridder(ds_ecmwf_mean_ano)
        for kind, anomaly in [('ensmean', ds_ecmwf_mean_ano), ('ensmembers', ds_ecmwf_members_mean_ano)]:
            if monthly:
                anomaly.attrs.update(aggregation='monthly', season=season, season_year=year,
                                     climatology_period='1991-2020', detrended=0)
                units = {'z': 'm', 'q': 'kg kg-1', 't': 'K', 'u': 'm s-1', 'v': 'm s-1'}
                for var in VARNAMES:
                    anomaly[var].attrs = dict(ds_ecmwf_members[var].attrs)
                    anomaly[var].attrs.setdefault('units', units[var])
                anomaly['z'].attrs.update(units='m', standard_name='geopotential_height',
                                          long_name='Geopotential height anomaly')
            anomaly.attrs['ensemble_mean_selection'] = 'all' if args.all_members else 'first25'
            anomaly.to_netcdf(output_dir / f'ECMWF_{kind}_ano_init-{start_time}_{season}{aggregation_suffix}_interpERA5.nc')
        if monthly:
            del members, climatology, valid
        del ds_ecmwf, ds_ecmwf_members, ds_ecmwf_mean_ano, ds_ecmwf_members_mean_ano, regridder
        gc.collect()


if __name__ == '__main__':
    main()
