"""Run one seasonal ensemble member; use the Bash launcher for parallel jobs."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('year', type=int, help='Initialization year; DJF starts November of this year')
parser.add_argument('season', choices=['DJF', 'JJA'])
parser.add_argument('member', type=int, help='Zero-based member: 0..24 before 2017, otherwise 0..50')
parser.add_argument('--dry-run', action='store_true', help='Show selection without imports, downloads, or output writes')
args = parser.parse_args()
year, season, imem = args.year, args.season, args.member
if not 1981 <= year <= 9998:
    parser.error('year must be in 1981..9998')
n_member = 51 if year >= 2017 else 25
if not 0 <= imem < n_member:
    parser.error(f'member must be in 0..{n_member - 1} for {year}')
if args.dry_run:
    month = '11' if season == 'DJF' else '05'
    print(f'year={year} season={season} member={imem} members={n_member} start={year}-{month}-01')
    sys.exit(0)

import gcsfs
import jax
import numpy as np
import pickle
import xarray as xr

from dinosaur import horizontal_interpolation
from dinosaur import spherical_harmonic
from dinosaur import xarray_utils
import neuralgcm
import gc

import os
# import time

# forcing = "ECMWFforcings"
forcing = "ECMWFAnom"

if season == 'DJF':
    start_time = f'{year}-11-01'
    end_time = f'{year+1}-03-02'  # Retain the original setting: four calendar months plus one extra day.
    months = [12, 1, 2]
elif season == 'JJA':
    start_time = f'{year}-05-01'
    end_time = f'{year}-09-02'  # Retain the original setting: four calendar months plus one extra day.
    months = [6, 7, 8]


start_year = start_time[:4]
start_month = start_time[5:7]
data_inner_steps = 6  # process every 6th hour

dt = np.timedelta64(data_inner_steps, 'h')  # save outputs 4 times per day
t0 = np.datetime64(start_time)
t0_4months = np.datetime64(end_time)
steps = int((t0_4months - t0) // dt)  # total steps for 4 months

## Regrid to NeuralGCM's native resolution:
def regrid(x_native_grid):
    # x_native_grid: 0.25 deg grid
    x_grid = spherical_harmonic.Grid(
        latitude_nodes=x_native_grid.sizes['latitude'],
        longitude_nodes=x_native_grid.sizes['longitude'],
        latitude_spacing=xarray_utils.infer_latitude_spacing(x_native_grid.latitude),
        longitude_offset=xarray_utils.infer_longitude_offset(x_native_grid.longitude),
    )
    regridder = horizontal_interpolation.ConservativeRegridder(
        x_grid, model.data_coords.horizontal, skipna=True
    )
    x_interp = xarray_utils.regrid(x_native_grid, regridder)
    x_interp = xarray_utils.fill_nan_with_nearest(x_interp)
    return x_interp


def precip_to_intervals(precip_cumulative, initial_cumulative):
    precip_cumulative_shifted = precip_cumulative.shift(time=1)
    # Fix: the first output is at t0+6h; subtract the decoded t0 cumulative value to preserve the first interval.
    # precip_cumulative_shifted[{'time': 0}] = initial_cumulative
    # Fix: the decoder below returns cumulative precipitation in metres; multiply the differences by 1000 to obtain mm.
    # Preserve missing values instead of replacing missing precipitation with zero using fillna(0).
    precip_diff = ((precip_cumulative - precip_cumulative_shifted) * 1000).astype(np.float32)
    precip_diff.name = 'precipitation'
    precip_diff.attrs['units'] = 'mm'
    precip_diff.attrs['long_name'] = 'Precipitation amount over the preceding 6 hours'
    return precip_diff

# time_start = time.time()

## Load a pre-trained NeuralGCM model

model_name = 'v1_precip/stochastic_precip_2_8_deg.pkl'  #@param ['v1/deterministic_0_7_deg.pkl', 'v1/deterministic_1_4_deg.pkl', 'v1/deterministic_2_8_deg.pkl', 'v1/stochastic_1_4_deg.pkl', 'v1_precip/stochastic_precip_2_8_deg.pkl', 'v1_precip/stochastic_evap_2_8_deg'] {type: "string"}
dir_output = f'{PROJECT_ROOT}/data/NeuralGCM_forecasts_{forcing}_2.8deg_6h/{start_year}{start_month}/2.8deg/'
os.makedirs(dir_output, exist_ok=True)

gcs = gcsfs.GCSFileSystem(token='anon')
with gcs.open(f'gs://neuralgcm/models/{model_name}', 'rb') as f:
  ckpt = pickle.load(f)


## https://neuralgcm.readthedocs.io/en/latest/checkpoint_modifications.html
new_inputs_to_units_mapping = {
    'u': 'meter / second',
    'v': 'meter / second',
    't': 'kelvin',
    'z': 'm**2 s**-2',
    'sim_time': 'dimensionless',
    'tracers': {
        'specific_humidity': 'dimensionless',
        'specific_cloud_liquid_water_content': 'dimensionless',
        'specific_cloud_ice_water_content': 'dimensionless',
    },
    'diagnostics': {'evaporation': 'kg  meter**-2  s**-1',
                     'precipitation_cumulative_mean': 'meter',
                     'surface_pressure': 'kg / (meter s**2)',},
}

new_model_config_str = '\n'.join([
    ckpt['model_config_str'],
    (
        'DimensionalLearnedPrimitiveToWeatherbenchDecoder.inputs_to_units_mapping'
        f' = {new_inputs_to_units_mapping}'
    ),
    (
        'DimensionalLearnedPrimitiveToWeatherbenchDecoder.diagnostics_module ='
        ' @NodalModelDiagnosticsDecoder'
    ),
    # # Adding a diagnostic of surface pressure. If there are other diagnostics modules
    # # (e.g., PrecipitationMinusEvaporationDiagnostics) they will be removed.
    # (
    #     'StochasticPhysicsParameterizationStep.diagnostics_module ='
    #     ' @SurfacePressureDiagnostics'
    # ),
    # Adding FixGlobalMeanFilter which fixes global mean log surface pressure.
    (
        'dycore/SequentialStepFilter.filter_modules ='
        ' (@dycore/ExponentialFilter,@stability/ExponentialFilter,@surface_pressure/FixGlobalMeanFilter)'
    ),
])
ckpt['model_config_str'] = new_model_config_str

## Or locally
# model_name = 'v1/models_v1_deterministic_2_8_deg.pkl'  #@param ['v1/deterministic_0_7_deg.pkl', 'v1/deterministic_1_4_deg.pkl', 'v1/deterministic_2_8_deg.pkl', 'v1/stochastic_1_4_deg.pkl', 'v1_precip/stochastic_precip_2_8_deg.pkl', 'v1_precip/stochastic_evap_2_8_deg'] {type: "string"}
# with open(f'./model/{model_name}', 'rb') as f:
#   ckpt = pickle.load(f)

model = neuralgcm.PressureLevelModel.from_checkpoint(ckpt)


## Load ERA5 data from GCP/Zarr

era5_path = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
full_era5 = xr.open_zarr(
    era5_path, chunks=None, storage_options=dict(token='anon')
)  # token='anon': anonymous access
# token='anon': anonymous access

"""
In the NeuralGCM paper, we used one other data preparation trick for forcing variables:
we shifted them backwards in time (by one day), so we could not be accused of leaking `data
from the future into our weather forecasts. (???)
This can be reproduced with the selective_temporal_shift() utility, which acts lazily
even on datasets that do not fit into memory.
"""

## initial condition
# Retain the original experiment: initial SST/SIC use ERA5 values at t0-24h; atmospheric fields remain at t0.
# selective_temporal_shift does not correct output times; the external forcings below do not receive this shift.
initial_condition_era5 = (
    full_era5
    [model.input_variables + model.forcing_variables]
    .pipe(
        xarray_utils.selective_temporal_shift,
        variables=model.forcing_variables,
        time_shift='24 hours',
    )
    .sel(time=slice(start_time, start_time, data_inner_steps))
    .compute()
)  # n_time==1


# ds_forcings = xr.open_dataset(f"./data/{forcing}/ECMWF_{start_year}_{start_month}_sl_daily.grib",
#                               engine="cfgrib", backend_kwargs={"indexpath": ""})
ds_forcings = xr.open_dataset(f"{PROJECT_ROOT}/data/{forcing}_9120/ECMWF_{start_year}-{start_month}_sst_sic_daily.nc")

# t0_forcing = ds_forcings['time'].values
# dt_forcing = np.timedelta64(6, 'h')
valid_time = ds_forcings['valid_time'] # t0_forcing + ds_forcings['step']
ds_forcings = ds_forcings.drop_vars(['time', 'valid_time', 'surface'])
ds_forcings['step'] = valid_time.values
ds_forcings = ds_forcings.rename({'step':'time', 'sst':'sea_surface_temperature', "siconc":"sea_ice_cover"})

initial_condition_era5 = regrid(initial_condition_era5)

# This process runs only the requested member (one Slurm array element).
print(f"Forecasting from {start_time}, ensemble member {imem}, 2.8deg+precip.")  # Try 1

## To be replaced by ECMWF's seasonal forecasts
forcings_forecasts = (
    ds_forcings
    [model.forcing_variables]
    # .pipe(
    #     xarray_utils.selective_temporal_shift,
    #     variables=model.forcing_variables,
    #     time_shift='24 hours',
    # )  # not necessary for seasonal forecasting!
    .sel(time=slice(start_time, end_time), number=imem)
    # .compute()
)

forcings_forecasts = regrid(forcings_forecasts)
# eval_era5_mean = regrid(eval_era5_mean)
# print(initial_condition_era5)

inputs, forcings_init = model.data_from_xarray(initial_condition_era5.sel(time=t0))
state = model.encode(inputs, forcings_init, jax.random.key(imem))
# Decode cumulative precipitation at initialization to calculate the first 6-hour interval.
initial_decoded = model.data_to_xarray(model.decode(state, forcings_init), times=None)
initial_cumulative = initial_decoded['precipitation_cumulative_mean']
print("Initial state:")
# print(state)
print(state.state.vorticity.shape)
# times = np.arange(t0, t0_4months, np.timedelta64(1, "D"))  # t_7d is not included
# Fix: start_with_input=False returns outputs at t0+6h, t0+12h, ..., through the integration endpoint.
# Starting the labels at t0 would incorrectly label every output 6 hours earlier than its valid time.
times = np.arange(t0 + dt, t0_4months + dt, dt)
forcings = forcings_forecasts.sel(time=slice(t0, t0_4months))#.mean('time', keepdims=True).assign_coords(time=[t])
if imem == 0:
    print(times)
    # print(forcings.time)
# forcings_all.append(forcings)
forcings = model.forcings_from_xarray(forcings)
# print("Forcings are ready.")
state, predictions = model.unroll(state, forcings, steps=steps, timedelta=dt, start_with_input=False)  # state is the final state, which is the input for the next step
print("Final state:")
print(state.state.vorticity.shape)
# print("Prediction of week", w+1, "completed.")
# save outputs to disk
# predictions = data_to_xarray(predictions, times=times)  # level=[200,500,700,850]
predictions = model.data_to_xarray(predictions, times=times)
predictions = predictions.sel(level=[30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550,
                                     600, 650, 700, 750, 800, 850, 900, 925, 950, 975, 1000])

# print("Format conversion completed.")
# predictions = predictions[model.input_variables[:-2]]
predictions = predictions.drop_vars(['specific_cloud_liquid_water_content', 'specific_cloud_ice_water_content'])  # exclude specific_cloud_liquid_water_content and specific_cloud_ice_water_content
tp_intervals = precip_to_intervals(predictions['precipitation_cumulative_mean'], initial_cumulative)
predictions['precipitation_cumulative_mean'].attrs['units'] = 'm'
predictions['precipitation'] = tp_intervals  # mm accumulated over the 6 hours preceding each timestamp

predictions_month = predictions.sel(time=predictions['time'].dt.month.isin(months)).drop_vars(['evaporation', 'precipitation_cumulative_mean'])
predictions_month = predictions_month.resample(time="MS").mean()
# Assign precipitation to months using time-dt because its timestamp marks the interval end.
# For example, rainfall at March/September 1 00 UTC belongs to the final 6 hours of February/August.
# Atmospheric variables retain the monthly averages computed above using their actual valid times.
precip_month = predictions['precipitation'].assign_coords(time=predictions.time.values - dt)
precip_month = precip_month.sel(time=precip_month.time.dt.month.isin(months))
# Mean 6-hour precipitation times the number of intervals per day (4) gives the monthly mean rate in mm/day.
predictions_month['precipitation'] = precip_month.resample(time="MS").mean() * (24 / data_inner_steps)
predictions_month['precipitation'].attrs['units'] = 'mm/day'
predictions_month['precipitation'].attrs['long_name'] = 'Monthly mean daily precipitation rate'
# print("Outputs averaged to monthly means.")

comp = dict(zlib=True, complevel=5)
encoding1 = {var: comp for var in predictions.data_vars}
encoding2 = {var: comp for var in predictions_month.data_vars}

predictions_month.to_netcdf(dir_output+f'predictions_{start_time}_2.8deg_{forcing}_member{imem}_{season}_monthly.nc', encoding=encoding2)
predictions.to_netcdf(dir_output+f'predictions_{start_time}_4months_2.8deg_{forcing}_member{imem}.nc', encoding=encoding1)
# forcings_all.to_netcdf(dir_output+f'forcings_{start_time}_{weeks}weeks_1.4deg_ECMWF_member{imem}.nc')

del predictions, predictions_month, state, forcings, initial_decoded, initial_cumulative
gc.collect()

# time_end = time.time()
# print("Time taken:", time_end - time_start)

# In this dataset, precipitation_cumulative_mean indicates cumulative precipitation (in meters) from the start of the simulation (i.e., from prediction_timedelta=0).
