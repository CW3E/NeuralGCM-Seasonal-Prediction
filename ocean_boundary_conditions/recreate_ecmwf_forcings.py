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
dir_output = dir_root + "ECMWFAnom_9120/" #"ECMWF_forcings/"
os.makedirs(dir_output, exist_ok=True)

# Load ERA5 and ECMWF climatology

month_initial = int(sys.argv[1])  # Example values
assert month_initial in [5, 11]
year1= 1991
year2 = 2020

ds_clim_ecmwf = xr.open_dataset(dir_ecmwf+f'ECMWF_climatology_initial-{str(month_initial).zfill(2)}-01_{year1}-{year2}_160days.nc')
ds_clim_ecmwf = ds_clim_ecmwf.drop_vars(['tp'])

sst_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sst.clim.{year1}-{year2}.05deg.nc').sel(latitude=ds_clim_ecmwf.latitude, longitude=ds_clim_ecmwf.longitude)
sic_clim_era5 = xr.open_dataarray(dir_era5+f'ERA5.sic.clim.{year1}-{year2}.05deg.nc').sel(latitude=ds_clim_ecmwf.latitude, longitude=ds_clim_ecmwf.longitude)

length = 160  # days
date1 = np.datetime64(f'{year1}-{str(month_initial).zfill(2)}-01') + np.timedelta64(1, 'D')  # time starts from 1981-05-02 or 1981-11-02

sst_clim_era5_160d = ds_clim_ecmwf['sst'].copy()  # (step, latitude, longitude)
sic_clim_era5_160d = ds_clim_ecmwf['siconc'].copy()

if month_initial == 5:
    date2 = np.datetime64(f'{year1}-{str(month_initial).zfill(2)}-01') + np.timedelta64(length, 'D')
    sst_clim_era5_160d[:] = sst_clim_era5.sel(time=slice(date1, date2)).values 
    sic_clim_era5_160d[:] = sic_clim_era5.sel(time=slice(date1, date2)).values
else:
    n_days_nov_dec = 30 + 31
    n_remaining_days = length - n_days_nov_dec
    date2 = np.datetime64(f'{year1}-01-01') + np.timedelta64(n_remaining_days, 'D')
    
    sst_clim_era5_nov_dec = sst_clim_era5.sel(time=slice(date1, f'{year1}-12-31'))
    sst_clim_era5_remaining = sst_clim_era5.sel(time=slice(f'{year1}-01-01', date2))
    sst_clim_era5_160d[:] = np.concatenate([sst_clim_era5_nov_dec.values, sst_clim_era5_remaining.values], axis=0)

    sic_clim_era5_nov_dec = sic_clim_era5.sel(time=slice(date1, f'{year1}-12-31'))
    sic_clim_era5_remaining = sic_clim_era5.sel(time=slice(f'{year1}-01-01', date2))
    sic_clim_era5_160d[:] = np.concatenate([sic_clim_era5_nov_dec.values, sic_clim_era5_remaining.values], axis=0)



years_initial = list(range(1981, 2025))
for year_initial in years_initial:
    ds_ecmwf = xr.open_dataset(f'{dir_ecmwf}ECMWF_{year_initial}_{str(month_initial).zfill(2)}_sl_daily.grib', 
                                engine="cfgrib", backend_kwargs={"indexpath": ""}, decode_timedelta=True)
    ds_ecmwf = ds_ecmwf.drop_vars(['tp'])

    ds_ecmwf_anom = ds_ecmwf - ds_clim_ecmwf # (number, step, latitude, longitude)
    ds_ecmwf_new = ds_ecmwf_anom.copy()  # recreated forcings
    ds_ecmwf_new['sst'] = ds_ecmwf_anom['sst'] + sst_clim_era5_160d  # 4D + 3D
    ds_ecmwf_new['siconc'] = ds_ecmwf_anom['siconc'] + sic_clim_era5_160d
    ds_ecmwf_new['siconc'] = ds_ecmwf_new['siconc'].clip(min=0.0, max=1.0)
    ds_ecmwf_new['sst'] = ds_ecmwf_new['sst'].clip(min=271.35)  # -1.8C 

    comp = dict(zlib=True, complevel=5)
    encoding = {var: comp for var in ds_ecmwf_new.data_vars}
    ds_ecmwf_new.to_netcdf(dir_output+f"ECMWF_{year_initial}-{str(month_initial).zfill(2)}_sst_sic_daily.nc", encoding=encoding)
    # del ds_ecmwf, ds_ecmwf_anom, ds_ecmwf_new
    # gc.collect()
