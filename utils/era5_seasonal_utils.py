"""Calendar, forcing validation, and precipitation handling for ERA5 hindcasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from project_config import PROJECT_ROOT
ERA5_ZARR = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
FORCING_DIR = PROJECT_ROOT / 'data/ERA5/forcings'
FORCING_VARIABLES = ('sea_surface_temperature', 'sea_ice_cover')
STEP = np.timedelta64(6, 'h')
FORCING_STEP = np.timedelta64(1, 'D')


def season_window(year, season):
    """Year denotes the initialization year, including for November/DJF."""
    if season not in ('DJF', 'JJA'):
        raise ValueError('season must be DJF or JJA')
    start = pd.Timestamp(year=int(year), month=11 if season == 'DJF' else 5, day=1)
    end = start + pd.DateOffset(months=4)
    return np.datetime64(start, 'ns'), np.datetime64(end, 'ns')


def forcing_times(year, season):
    """Include t0 and the exact four-month endpoint for advance/decode forcing."""
    start, end = season_window(year, season)
    return np.arange(start, end + FORCING_STEP, FORCING_STEP)


def forcing_filename(year, season):
    start, _ = season_window(year, season)
    return f'ERA5_{str(start)[:10]}_sst_sic_daily_1deg_4months.nc'


def validate_forcings(ds, expected_times):
    """Reject member-dependent, incomplete, or incorrectly sampled forcing files."""
    for name in FORCING_VARIABLES:
        if name not in ds:
            raise ValueError(f'Missing forcing variable: {name}')
        if set(ds[name].dims) != {'time', 'latitude', 'longitude'}:
            raise ValueError(f'{name} must have only time/latitude/longitude dimensions')
    actual = ds.time.values.astype('datetime64[ns]')
    if not np.array_equal(actual, np.asarray(expected_times, dtype='datetime64[ns]')):
        raise ValueError('Forcing time must exactly cover t0 through t0+4 months at daily 00 UTC')
    for name in ('latitude', 'longitude'):
        values = ds[name].values
        delta = np.diff(values)
        if values.ndim != 1 or len(values) < 2 or not (
            np.all(delta > 0) or np.all(delta < 0)
        ):
            raise ValueError(f'{name} must be a strictly monotonic 1D coordinate')
    if ds.sea_surface_temperature.attrs.get('units', '').lower() not in ('k', 'kelvin'):
        raise ValueError('sea_surface_temperature must have units K')
    if ds.sea_ice_cover.attrs.get('units', '').lower() not in ('1', '(0 - 1)', 'dimensionless'):
        raise ValueError('sea_ice_cover must be a fraction with units 1')


def select_one_degree_grid(ds):
    """Sample exact integer-degree nodes from ARCO's 0.25-degree grid.

    This is spatial subsampling, not cell-area averaging or interpolation.
    Exact labels ensure the result is independent of source coordinate order.
    """
    return ds.sel(latitude=np.arange(90.0, -91.0, -1.0), longitude=np.arange(360.0))


def validate_one_degree_grid(ds):
    for name, expected in (('latitude', np.arange(-90.0, 91.0)),
                           ('longitude', np.arange(360.0))):
        if not np.array_equal(np.sort(ds[name].values), expected):
            raise ValueError(f'{name} must cover the global integer-degree 1-degree grid')


def expand_daily_forcings(ds, timestep):
    """Hold today's 00 UTC value at every internal model step until midnight.

    NeuralGCM selects nearest times. Providing only daily samples would switch
    to tomorrow's value near noon. Expansion on the small model grid avoids
    that switch without reading additional ERA5 times from disk or the cloud.
    """
    timestep = np.timedelta64(timestep, 'ns')
    if timestep <= np.timedelta64(0, 'ns') or FORCING_STEP % timestep != np.timedelta64(0, 'ns'):
        raise ValueError('Internal model timestep must be positive and divide one day exactly')
    times = np.arange(ds.time.values[0], ds.time.values[-1] + timestep, timestep)
    return ds.reindex(time=times, method='ffill')


def precipitation_intervals(cumulative, initial_cumulative):
    """Convert cumulative metres at interval endpoints to 6-hour amounts in mm.

    Subtract the decoded initial diagnostic for the first interval. Missing
    values remain missing, rather than silently being replaced by zero.
    """
    if cumulative.sizes['time'] < 1:
        raise ValueError('At least one cumulative precipitation sample is required')
    if cumulative.sizes['time'] > 1 and not np.all(np.diff(cumulative.time.values) == STEP):
        raise ValueError('Precipitation samples must be spaced by 6 hours')
    previous = cumulative.shift(time=1)
    # Assign by position so the scalar baseline cannot introduce a time alignment.
    previous[{'time': 0}] = initial_cumulative
    amount = ((cumulative - previous) * 1000.0).astype(np.float32)
    amount.name = 'precipitation'
    amount.attrs = {
        'long_name': 'Precipitation amount over the preceding 6 hours',
        'units': 'mm',
        'cell_methods': 'time: sum',
        'interval_hours': 6,
    }
    return amount


def monthly_and_seasonal(predictions, year, season):
    """Target DJF/JJA means; allocate rainfall using interval start times.

    Atmospheric fields use their valid timestamps. Rainfall at March/September
    1 00Z belongs to the final 6-hour interval of February/August.
    """
    start, end = season_window(year, season)
    target_start = np.datetime64(pd.Timestamp(start) + pd.DateOffset(months=1), 'ns')
    last = end - np.timedelta64(1, 'ns')
    fields = predictions.drop_vars(
        ['precipitation', 'precipitation_cumulative_mean', 'evaporation', 'time_bounds'],
        errors='ignore',
    )
    monthly = fields.sel(time=slice(target_start, last)).resample(time='MS').mean(
        keep_attrs=True, skipna=False,
    )
    rainfall = predictions.precipitation.assign_coords(time=predictions.time.values - STEP)
    rainfall = rainfall.sel(time=slice(target_start, last))
    monthly_rain = rainfall.resample(time='MS').mean(keep_attrs=True, skipna=False) * 4.0
    monthly_rain.attrs = {
        'long_name': 'Monthly mean daily precipitation rate',
        'units': 'mm/day',
        'cell_methods': 'time: mean',
        'conversion': 'cumulative m -> 6-hour difference * 1000 -> mean * 4',
    }
    monthly['precipitation'] = monthly_rain
    monthly.time.attrs = {'long_name': 'Month start', 'bounds': 'time_bounds'}
    bounds = np.array([
        [t.to_datetime64(), (t + pd.DateOffset(months=1)).to_datetime64()]
        for t in pd.DatetimeIndex(monthly.time.values)
    ], dtype='datetime64[ns]')
    monthly['time_bounds'] = (('time', 'bounds'), bounds)
    weights = monthly.time.dt.days_in_month.astype(float)
    seasonal = monthly.drop_vars('time_bounds').weighted(weights).mean(
        'time', keep_attrs=True, skipna=False,
    )
    seasonal.precipitation.attrs['long_name'] = 'Seasonal mean daily precipitation rate'
    seasonal.attrs.update(season=season, initialization_time=str(start)[:10],
                          averaging_start=str(target_start), averaging_end_exclusive=str(end),
                          weighting='monthly means weighted by calendar days')
    return monthly, seasonal
