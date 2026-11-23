"""Seasonal or monthly circulation anomalies; based on scripts/evaluate_multiyears_ngcm_6h.py."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import gc

import numpy as np

import xarray as xr
import xesmf as xe

from seasonal_evaluation_utils import (anomaly_arguments, forecast_directory, climatology_directory,
                                       anomaly_directory, select_season,
                                       get_info, DEG, LEVELS, VARNAMES, G, forecast_product_name)
from rename import rename_vars

from monthly_precipitation_utils import ordered_months, season_dates


def main():
    from seasonal_evaluation_utils import open_ngcm_members, select_members, member_limit

    args = anomaly_arguments(__doc__, neuralgcm=True, aggregation=True)
    forcing, season, deg = args.forcing, args.season, DEG
    dir_ngcm = args.forecast_dir or forecast_directory(args.data_root, forcing)
    dir_clim = args.climatology_dir or climatology_directory(args.data_root, forcing)
    monthly = args.aggregation == 'monthly'
    aggregation_suffix = '_monthly' if monthly else ''
    monthly_root = args.anomalies_root or args.data_root.parent / 'forecasts/monthly_anomalies_circ'
    default_output = (monthly_root / forecast_product_name(forcing) if monthly else
                      anomaly_directory(args.data_root, forcing, precipitation=False))
    output_dir = args.output_dir or default_output
    output_dir.mkdir(parents=True, exist_ok=True)
    month_initial = '11' if season == 'DJF' else '05'

    # Only the ERA5 target grid is needed to calculate forecast anomalies.
    with xr.open_dataset(args.data_root / f'ERA5/monthly/ERA5.z.clim.1991-2020.{season}.nc') as ds:
        target_grid = ds[['latitude', 'longitude']].load()
    with xr.open_dataset(dir_clim / f'NeuralGCM_{forcing}_climatology_initial-{month_initial}-01_1991-2020_{season}_monthly.nc') as ds:
        ds_ngcm_clim = rename_vars(ds).sel(level=LEVELS)[VARNAMES]
        selector = ordered_months if monthly else select_season
        ds_ngcm_clim = selector(ds_ngcm_clim, get_info(args.year_start, season)[2])
        ds_ngcm_clim['z'] = ds_ngcm_clim['z'] / G
        if monthly:
            ds_ngcm_clim = ds_ngcm_clim.load()
        else:
            ds_ngcm_clim_mean = ds_ngcm_clim.mean('time').load()

    for year in range(args.year_start, args.year_end + 1):
        print(f'NeuralGCM {forcing}: {season} {year}', flush=True)
        start_time, _, months, initial_year, initial_month = get_info(year, season)
        pattern = dir_ngcm / f'{initial_year}{initial_month}/{deg}/predictions_{start_time}_{deg}_{forcing}_member*_{season}_monthly.nc'
        with open_ngcm_members(pattern) as raw:
            ds_ngcm_members = rename_vars(raw).sel(level=LEVELS)[VARNAMES]
            ds_ngcm_members = selector(ds_ngcm_members, months)
            ds_ngcm_members = ds_ngcm_members.transpose('member', 'time', 'level', 'latitude', 'longitude').compute()
        ds_ngcm_members['z'] = ds_ngcm_members['z'] / G
        ds_ngcm = select_members(ds_ngcm_members, 'member', member_limit(args)).mean('member')
        if monthly:
            if not np.array_equal(ds_ngcm_members.time.dt.year, season_dates(year, season).year):
                raise ValueError(f'Expected valid months for season year {year} in {season}')
            # Align corresponding lead months, rather than their different reference years.
            climatology = ds_ngcm_clim.assign_coords(time=ds_ngcm_members.time)
            members, climatology = xr.align(ds_ngcm_members, climatology, join='exact')
            ds_ngcm_members_mean_ano = members - climatology
            # Outer alignment of raw member files must not conceal a missing month.
            for var in VARNAMES:
                valid = np.isfinite(ds_ngcm_members_mean_ano[var]).any(dim=['latitude', 'longitude'])
                if not bool(valid.all()):
                    raise ValueError(f'Missing monthly circulation for {var} in {season} {year}')
            ds_ngcm_mean_ano = select_members(ds_ngcm_members_mean_ano, 'member',
                                               member_limit(args)).mean('member')
        else:
            ds_ngcm_mean_ano = ds_ngcm.mean('time', keepdims=True) - ds_ngcm_clim_mean
            ds_ngcm_members_mean_ano = ds_ngcm_members.mean('time', keepdims=True) - ds_ngcm_clim_mean
        regridder = xe.Regridder(ds_ngcm_members_mean_ano, target_grid, method='bilinear', periodic=True)
        ds_ngcm_members_mean_ano = regridder(ds_ngcm_members_mean_ano)
        ds_ngcm_mean_ano = regridder(ds_ngcm_mean_ano)
        for kind, anomaly in [('ensmean', ds_ngcm_mean_ano), ('ensmembers', ds_ngcm_members_mean_ano)]:
            if monthly:
                anomaly.attrs.update(aggregation='monthly', season=season, season_year=year,
                                     climatology_period='1991-2020', detrended=0)
                units = {'z': 'm', 'q': 'kg kg-1', 't': 'K', 'u': 'm s-1', 'v': 'm s-1'}
                for var in VARNAMES:
                    anomaly[var].attrs = dict(ds_ngcm_members[var].attrs)
                    anomaly[var].attrs.setdefault('units', units[var])
                anomaly['z'].attrs.update(units='m', standard_name='geopotential_height',
                                          long_name='Geopotential height anomaly')
            anomaly.attrs['ensemble_mean_selection'] = 'all' if args.all_members else 'first25'
            anomaly.to_netcdf(output_dir / f'NeuralGCM_{forcing}_{deg}_{kind}_ano_init-{start_time}_{season}{aggregation_suffix}_interpERA5.nc')
        if monthly:
            del members, climatology, valid
        del ds_ngcm, ds_ngcm_members, ds_ngcm_mean_ano, ds_ngcm_members_mean_ano, regridder
        gc.collect()


if __name__ == '__main__':
    main()
