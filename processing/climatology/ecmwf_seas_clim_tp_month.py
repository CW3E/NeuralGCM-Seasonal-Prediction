# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import sys
import numpy as np
import xarray as xr
import gc
from utils_tp import get_month_days, precip_rate_to_monthly_total

from seasonal_evaluation_utils import climatology_arguments, member_limit, select_members, climatology_directory, precipitation_to_mm_day

# Select actual numeric IDs 0-24 by default; --all-members uses every member.
args = climatology_arguments('SEAS5 climatology for the specified initialization years.', neuralgcm=False)

dir_root = str(args.data_root) + "/"
dir_ecmwf = dir_root + "ECMWF_seasonal_forecasts/monthly/"

dir_clim = args.output_dir or climatology_directory(dir_root, 'ECMWF')
dir_clim.mkdir(parents=True, exist_ok=True)

months_initial = [5, 11]
years_initial = list(range(args.year_start, args.year_end + 1))

# def precip_to_intervals(precip_cumulative):

#     precip_cumulative_shifted = precip_cumulative.shift(step=1)  # the first is nan, the second is the original first, ...
#     precip_diff = (precip_cumulative - precip_cumulative_shifted).fillna(0)
#     precip_diff = precip_diff.astype(np.float32)
#     # precip_diff.name = 'tp'
#     return precip_diff


for month_initial in months_initial:
    ds_ecmwf_all = []
    for i, year_initial in enumerate(years_initial):
        print(year_initial)
        # year_target = year_initial + year_shift
        # print(year_target, month_target)

        # Load ECMWF seasonal forecast data
        ds_ecmwf = xr.open_dataset(f'{dir_ecmwf}ECMWF_{year_initial}_{str(month_initial).zfill(2)}_tp_monthly.grib', 
                                engine="cfgrib", backend_kwargs={"indexpath": ""})
        ds_ecmwf['tprate'] = precipitation_to_mm_day(ds_ecmwf['tprate'], 'm/s')
        ds_ecmwf = select_members(ds_ecmwf, 'number', member_limit(args))
        nmonth = len(ds_ecmwf.step)
        steps = list(range(nmonth))  
        ds_ecmwf = ds_ecmwf.assign_coords(step=('step', steps))  # this step is necessary for monthly data, because of the leap years
        ds_ecmwf_all.append(ds_ecmwf.mean('number').drop_vars(['valid_time']))

    ds_ecmwf_all = xr.concat(ds_ecmwf_all, dim='time')
    ds_ecmwf_mean = ds_ecmwf_all.mean('time')  
    ds_ecmwf_mean['tprate'].attrs['units'] = 'mm/day'
    ds_ecmwf_mean.attrs['climatology_period'] = f'{args.year_start}-{args.year_end}'
    ds_ecmwf_mean.attrs['ensemble_selection'] = 'all' if args.all_members else 'first25'
    ds_ecmwf_mean.to_netcdf(f'{dir_clim}/ECMWF_tp_climatology_initial-{str(month_initial).zfill(2)}-01_{years_initial[0]}-{years_initial[-1]}_{nmonth}months.nc')
    del ds_ecmwf_all, ds_ecmwf_mean
    gc.collect()
    
