"""Seasonal or monthly precipitation anomalies; based on scripts/evaluate_multiyears_ngcm_tp.py.

Raw units are selected by forecast system from RAW_PRECIP_UNITS. Climatology
and saved precipitation anomalies (--aggregation seasonal|monthly) are always in mm/day.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import gc

import xarray as xr
import xesmf as xe

from seasonal_evaluation_utils import (anomaly_arguments, forecast_directory, climatology_directory,
                                       anomaly_directory, select_season,
                                       seasonal_precipitation_rate, precipitation_to_mm_day, get_info, DEG)


def main():
    from seasonal_evaluation_utils import open_ngcm_members, select_members, member_limit

    args = anomaly_arguments(__doc__, neuralgcm=True, precipitation=True, aggregation=True)
    if args.aggregation == 'monthly':
        from monthly_precipitation_anomalies import calculate_monthly_tp
        calculate_monthly_tp(args, args.forcing)
        return
    forcing, season, deg = args.forcing, args.season, DEG
    dir_ngcm = args.forecast_dir or forecast_directory(args.data_root, forcing)
    dir_clim = args.climatology_dir or climatology_directory(args.data_root, forcing)
    output_dir = args.output_dir or anomaly_directory(args.data_root, forcing, precipitation=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    month_initial = '11' if season == 'DJF' else '05'
    with xr.open_dataset(args.data_root / 'GPCP/precip.mon.mean.nc') as ds:
        target_grid = ds.rename({'lat': 'latitude', 'lon': 'longitude'})[['latitude', 'longitude']].load()
    with xr.open_dataset(dir_clim / f'NeuralGCM_{forcing}_tp_climatology_initial-{month_initial}-01_1991-2020_{season}_monthly.nc') as ds:
        tp = ds['precipitation']
        if 'surface' in tp.dims:
            tp = tp.squeeze('surface', drop=True)
        tp = select_season(tp, get_info(args.year_start, season)[2])
        tp = precipitation_to_mm_day(tp, args.climatology_precip_units)
        # Use the same reference calendar for numerator and denominator; the old
        # DJF code used leap-year monthly totals divided by a fixed 90 days.
        ds_ngcm_clim_mean = seasonal_precipitation_rate(tp).mean('time').load()

    for year in range(args.year_start, args.year_end + 1):
        print(f'NeuralGCM {forcing} precipitation: {season} {year}', flush=True)
        start_time, _, months, initial_year, initial_month = get_info(year, season)
        pattern = dir_ngcm / f'{initial_year}{initial_month}/{deg}/predictions_{start_time}_{deg}_{forcing}_member*_{season}_monthly.nc'
        with open_ngcm_members(pattern) as raw:
            tp = raw['precipitation']
            if 'surface' in tp.dims:
                tp = tp.squeeze('surface', drop=True)
            tp = select_season(tp, months).transpose('member', 'time', 'latitude', 'longitude').compute()
        tp = precipitation_to_mm_day(tp, args.forecast_precip_units)
        ds_ngcm_members = tp.rename('tp').to_dataset()
        ds_ngcm = select_members(ds_ngcm_members, 'member', member_limit(args)).mean('member')
        ds_ngcm_mean_ano = seasonal_precipitation_rate(ds_ngcm) - ds_ngcm_clim_mean
        ds_ngcm_members_mean_ano = seasonal_precipitation_rate(ds_ngcm_members) - ds_ngcm_clim_mean
        regridder = xe.Regridder(ds_ngcm_members_mean_ano, target_grid, method='conservative', periodic=True)
        ds_ngcm_members_mean_ano = regridder(ds_ngcm_members_mean_ano)
        ds_ngcm_mean_ano = regridder(ds_ngcm_mean_ano)
        for kind, anomaly in [('ensmean', ds_ngcm_mean_ano), ('ensmembers', ds_ngcm_members_mean_ano)]:
            anomaly['tp'].attrs['units'] = 'mm/day'
            anomaly.attrs['ensemble_mean_selection'] = 'all' if args.all_members else 'first25'
            anomaly.to_netcdf(output_dir / f'NeuralGCM_{forcing}_{deg}_tp_{kind}_ano_init-{start_time}_{season}_interpGPCP.nc')
        del tp, ds_ngcm, ds_ngcm_members, ds_ngcm_mean_ano, ds_ngcm_members_mean_ano, regridder
        gc.collect()


if __name__ == '__main__':
    main()
