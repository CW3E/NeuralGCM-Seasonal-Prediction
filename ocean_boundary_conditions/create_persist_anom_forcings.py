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
import os

dir_root = f"{PROJECT_ROOT}/data/"
dir_ecmwf = dir_root + "ECMWF_seasonal_forecasts/"
dir_era5 = dir_root + "ERA5/daily/"
# dir_output = dir_root + "persist_anom_forcings/"
# dir_output = dir_root + "persist_anom_forcings_9120/"
dir_output = dir_root + "persist_anom_forcings_month/"
os.makedirs(dir_output, exist_ok=True)

# Load ERA5 and ECMWF climatology

month_initial = int(sys.argv[1])  # Example values
assert month_initial in [5, 11]
year1 = 1991
year2 = 2020

# ds_clim_ecmwf = xr.open_dataset(dir_ecmwf+f'ECMWF_climatology_initial-{str(month_initial).zfill(2)}-01_1981-2010_160days.nc')
# ds_clim_ecmwf = ds_clim_ecmwf.drop_vars(['tp'])

# sst_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sst.clim.1981-2010.05deg.nc')[..., ::2, ::2]
# sic_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sic.clim.1981-2010.05deg.nc')[..., ::2, ::2]
sst_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sst.clim.{year1}-{year2}.05deg.nc')[..., ::2, ::2]  # 后面的所有1981都改了！
sic_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sic.clim.{year1}-{year2}.05deg.nc')[..., ::2, ::2]
# print(sst_clim_era5)

length = 161  # days
steps = np.arange(0, length).astype(int) * 24
time = np.datetime64(f"{year1}-{str(month_initial).zfill(2)}-01") + steps.astype("timedelta64[h]")
date1 = np.datetime64(f'{year1}-{str(month_initial).zfill(2)}-01') + np.timedelta64(1, 'D')
date_premonth1 = f'{year1}-{str(month_initial-1).zfill(2)}-01'
date_premonth2 = f'{year1}-{str(month_initial).zfill(2)}-01'

# sst_clim_era5_160d = ds_clim_ecmwf['sst'].copy()  # (step, latitude, longitude)
# sic_clim_era5_160d = ds_clim_ecmwf['siconc'].copy()
sst_clim_era5_161d = xr.DataArray(
    np.empty((length, sst_clim_era5.shape[-2], sst_clim_era5.shape[-1])),
    dims=["time", "latitude", "longitude"],
    coords={
        "time": time,
        "latitude": sst_clim_era5.latitude,
        "longitude": sst_clim_era5.longitude,
    },
)
# print(sst_clim_era5_160d)
sic_clim_era5_161d = xr.DataArray(
    np.empty((length, sic_clim_era5.shape[-2], sic_clim_era5.shape[-1])),
    dims=["time", "latitude", "longitude"],
    coords={
        "time": time,
        "latitude": sic_clim_era5.latitude,
        "longitude": sic_clim_era5.longitude,
    },
)

if month_initial == 5:
    date2 = np.datetime64(f'{year1}-{str(month_initial).zfill(2)}-01') + np.timedelta64(length, 'D')
    sst_clim_era5_161d[:] = sst_clim_era5.sel(time=slice(date1, date2)).values
    sic_clim_era5_161d[:] = sic_clim_era5.sel(time=slice(date1, date2)).values
else:
    n_days_nov_dec = 30 + 31
    n_remaining_days = length - n_days_nov_dec
    date2 = np.datetime64(f'{year1}-01-01') + np.timedelta64(n_remaining_days, 'D')
    
    sst_clim_era5_nov_dec = sst_clim_era5.sel(time=slice(date1, f'{year1}-12-31'))
    sst_clim_era5_remaining = sst_clim_era5.sel(time=slice(f'{year1}-01-01', date2))
    sst_clim_era5_161d[:] = np.concatenate([sst_clim_era5_nov_dec.values, sst_clim_era5_remaining.values], axis=0)

    sic_clim_era5_nov_dec = sic_clim_era5.sel(time=slice(date1, f'{year1}-12-31'))
    sic_clim_era5_remaining = sic_clim_era5.sel(time=slice(f'{year1}-01-01', date2))
    sic_clim_era5_161d[:] = np.concatenate([sic_clim_era5_nov_dec.values, sic_clim_era5_remaining.values], axis=0)

sst_era5 = xr.open_dataarray(dir_era5+"ERA5.sst.daily.05deg.1979-2024.nc")[..., ::2, ::2]
sic_era5 = xr.open_dataarray(dir_era5+"ERA5.sic.daily.05deg.1979-2024.nc")[..., ::2, ::2]
# print(sst_era5)

# print(sst_clim_era5_160d)
years_initial = list(range(1981, 2025))
for year_initial in years_initial: 
    sst_time_161d = np.datetime64(f"{year_initial}-{str(month_initial).zfill(2)}-01") + steps.astype("timedelta64[h]")
    sst_clim_era5_161d['time'] = sst_time_161d  # reset time coordinate
    sic_clim_era5_161d['time'] = sst_time_161d
    
    ## generate SST anomaly 
    ##---- 1-day anomaly at the initial time (month_initial-01)
    # sst_raw = sst_era5.sel(time=f'{year_initial}-{str(month_initial).zfill(2)}-01')
    # sst_anom_initial = sst_raw - sst_clim_era5_161d[0].values  # 1-day anomaly
    ##---- monthly anomaly of the previous month
    sst_raw_prev_month = sst_era5.sel(time=slice(f'{year_initial}-{str(month_initial-1).zfill(2)}-01', f'{year_initial}-{str(month_initial).zfill(2)}-01'))
    sst_clim_era5_prev_month = sst_clim_era5.sel(time=slice(date_premonth1, date_premonth2))
    sst_anom_initial = sst_raw_prev_month.mean(dim='time') - sst_clim_era5_prev_month.mean(dim='time')  # monthly anomaly of the previous month

    # SST climatology + anomaly
    sst_new_161d = sst_clim_era5_161d + sst_anom_initial  # 3D + 2D
    
    
    ## generate SIC anomaly 
    ##---- 1-day anomaly at the initial time (month_initial-01)
    # sic_raw = sic_era5.sel(time=f'{year_initial}-{str(month_initial).zfill(2)}-01')
    # sic_anom_initial = sic_raw - sic_clim_era5_161d[0].values
    ##---- monthly anomaly of the previous month
    sic_raw_prev_month = sic_era5.sel(time=slice(f'{year_initial}-{str(month_initial-1).zfill(2)}-01', f'{year_initial}-{str(month_initial).zfill(2)}-01'))
    sic_clim_era5_prev_month = sic_clim_era5.sel(time=slice(date_premonth1, date_premonth2))
    sic_anom_initial = sic_raw_prev_month.mean(dim='time') - sic_clim_era5_prev_month.mean(dim='time')  # monthly anomaly of the previous month

    # SIC climatology + anomaly
    sic_new_161d = sic_clim_era5_161d + sic_anom_initial

    sic_new_161d = sic_new_161d.clip(min=0.0, max=1.0)
    sst_new_161d = sst_new_161d.clip(min=271.35)  # -1.8C

    ds_new = xr.Dataset(
        {
            "sst": sst_new_161d,
            "siconc": sic_new_161d,
        }
    )

    comp = dict(zlib=True, complevel=5)
    encoding = {var: comp for var in ds_new.data_vars}
    ds_new.to_netcdf(dir_output+f"PersistAnom_{year_initial}-{str(month_initial).zfill(2)}_sst_sic_daily.nc", encoding=encoding)
    del ds_new, sic_new_161d, sst_new_161d
    gc.collect()
