"""SEAS5 precipitation anomalies; based on scripts/evaluate_multiyears_ecmwf_tp.py.

SEAS5 raw tprate is m/s; climatology and anomalies are mm/day (--aggregation seasonal|monthly).
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import gc

import pandas as pd
import xarray as xr
import xesmf as xe

from seasonal_evaluation_utils import (anomaly_arguments, forecast_directory, climatology_directory,
                                       anomaly_directory, select_season,
                                       seasonal_precipitation_rate, get_info)
from utils_tp import get_month_days


def main():
    from seasonal_evaluation_utils import select_members, member_limit

    args = anomaly_arguments(__doc__, aggregation=True)
    if args.aggregation == 'monthly':
        from monthly_precipitation_anomalies import calculate_monthly_tp
        calculate_monthly_tp(args, 'ECMWF')
        return
    season = args.season
    dir_ec = args.forecast_dir or forecast_directory(args.data_root, 'ECMWF')
    dir_clim = args.climatology_dir or climatology_directory(args.data_root, 'ECMWF')
    output_dir = args.output_dir or anomaly_directory(args.data_root, 'ECMWF', precipitation=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    month_initial = '11' if season == 'DJF' else '05'
    months = get_info(args.year_start, season)[2]
    with xr.open_dataset(args.data_root / 'GPCP/precip.mon.mean.nc') as ds:
        target_grid = ds.rename({'lat': 'latitude', 'lon': 'longitude'})[['latitude', 'longitude']].load()
    with xr.open_dataset(dir_clim / f'ECMWF_tp_climatology_initial-{month_initial}-01_1991-2020_6months.nc') as ds:
        ds_ecmwf_clim = ds.rename({'step': 'time'}).isel(time=[1, 2, 3])
        # Retain the legacy non-leap reference calendar for the lead-month climatology.
        days_in_month = xr.DataArray([get_month_days(1981, m) for m in months],
                                     dims=['time'], coords={'time': ds_ecmwf_clim.time})
        tp = ds_ecmwf_clim['tprate']  # Climatology is already mm/day.
        ds_ecmwf_clim_mean = ((tp * days_in_month).sum('time') / days_in_month.sum()).load()

    for year in range(args.year_start, args.year_end + 1):
        print(f'ECMWF precipitation: {season} {year}', flush=True)
        start_time, _, months, initial_year, initial_month = get_info(year, season)
        path = dir_ec / f'ECMWF_{initial_year}_{initial_month}_tp_monthly.grib'
        with xr.open_dataset(path, engine='cfgrib', backend_kwargs={'indexpath': ''}) as raw:
            time_prev = pd.to_datetime(raw['valid_time'].values) - pd.DateOffset(months=1)
            ds_ecmwf_members = raw.assign_coords(step=time_prev.values).drop_vars('time').rename({'step': 'time'})
            ds_ecmwf_members = select_season(ds_ecmwf_members, months)
            ds_ecmwf_members = (ds_ecmwf_members['tprate'] * 86400 * 1000).rename('tp').to_dataset().load()
        ds_ecmwf = select_members(ds_ecmwf_members, 'number', member_limit(args)).mean('number')
        ds_ecmwf_mean_ano = seasonal_precipitation_rate(ds_ecmwf) - ds_ecmwf_clim_mean
        ds_ecmwf_members_mean_ano = seasonal_precipitation_rate(ds_ecmwf_members) - ds_ecmwf_clim_mean
        regridder = xe.Regridder(ds_ecmwf_members_mean_ano, target_grid, method='conservative', periodic=True)
        ds_ecmwf_members_mean_ano = regridder(ds_ecmwf_members_mean_ano)
        ds_ecmwf_mean_ano = regridder(ds_ecmwf_mean_ano)
        for kind, anomaly in [('ensmean', ds_ecmwf_mean_ano), ('ensmembers', ds_ecmwf_members_mean_ano)]:
            anomaly['tp'].attrs['units'] = 'mm/day'
            anomaly.attrs['ensemble_mean_selection'] = 'all' if args.all_members else 'first25'
            anomaly.to_netcdf(output_dir / f'ECMWF_tp_{kind}_ano_init-{start_time}_{season}_interpGPCP.nc')
        del ds_ecmwf, ds_ecmwf_members, ds_ecmwf_mean_ano, ds_ecmwf_members_mean_ano, regridder
        gc.collect()


if __name__ == '__main__':
    main()
