#!/usr/bin/env python
"""Extract shared ERA5 SST/sea ice at daily 00 UTC on a 1-degree grid.

Default: initialization years 1981--2025, both November/DJF and May/JJA.
Integer-degree nodes are sampled from the native 0.25-degree grid and streamed
in small blocks; no member dimension, temporal averaging, or shift is applied.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY

import argparse
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from era5_seasonal_utils import (
    ERA5_ZARR, FORCING_DIR, FORCING_VARIABLES, forcing_filename,
    forcing_times, season_window, select_one_degree_grid, validate_forcings,
    validate_one_degree_grid,
)


def check_source_coverage(source, times):
    # ARCO can preallocate time coordinates beyond the last populated data.
    stop = source.attrs.get('valid_time_stop')
    if stop:
        # A date-only stop denotes the last valid calendar day.
        limit = np.datetime64(stop, 'ns')
        if len(str(stop)) == 10:
            limit += np.timedelta64(1, 'D') - np.timedelta64(1, 'ns')
        if times[-1] > limit:
            raise ValueError(f'Request ends at {times[-1]}, after ERA5 valid_time_stop={stop}')
    available = source.indexes['time']
    if np.any(available.get_indexer(times) < 0):
        raise ValueError(f'Source does not contain every requested daily 00 UTC time: {times[0]}..{times[-1]}')


def extract_one(source, year, season, output_dir, block_steps=4, overwrite=False,
                output_file=None):
    if block_steps < 1:
        raise ValueError('block_steps must be positive')
    times = forcing_times(year, season)
    target = Path(output_file) if output_file is not None else Path(output_dir) / forcing_filename(year, season)
    if target.exists() and not overwrite:
        with xr.open_dataset(target) as existing:
            validate_forcings(existing, times)
            validate_one_degree_grid(existing)
        print(f'Skip complete existing file: {target}', flush=True)
        return target
    check_source_coverage(source, times)
    # Exact timestamp selection, not a positional stride that could hide gaps.
    selected = select_one_degree_grid(source[list(FORCING_VARIABLES)].sel(time=times))
    validate_forcings(selected, times)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.nc.partial')
    start, end = season_window(year, season)
    try:
        with netCDF4.Dataset(temporary, 'w', format='NETCDF4') as output:
            output.setncatts({
                'Conventions': 'CF-1.10',
                'title': 'Shared ERA5 daily 00 UTC 1-degree SST and sea-ice forcing for NeuralGCM',
                'source': str(source.encoding.get('source', ERA5_ZARR)),
                'initialization_time': str(start)[:10], 'target_season': season,
                'integration_end': str(end), 'forcing_interval_hours': 24,
                'forcing_sampling_utc': '00:00', 'grid_resolution_degrees': 1.0,
                'spatial_sampling': 'integer-degree source nodes; no area averaging',
                'ensemble_forcing': 'identical for all members; no member dimension',
                'temporal_shift_hours': 0,
                'history': f'{datetime.now(timezone.utc).isoformat()} sampled daily at 00 UTC on a 1-degree grid',
            })
            for dim in ('time', 'latitude', 'longitude'):
                output.createDimension(dim, selected.sizes[dim])
                coord = output.createVariable(dim, 'f8', (dim,))
                if dim == 'time':
                    coord.units = 'hours since 1970-01-01 00:00:00'
                    coord.calendar = 'proleptic_gregorian'
                    coord.standard_name = 'time'
                    coord[:] = (times - np.datetime64('1970-01-01')) / np.timedelta64(1, 'h')
                else:
                    coord[:] = selected[dim].values
                    coord.units = 'degrees_north' if dim == 'latitude' else 'degrees_east'
                    coord.standard_name = dim
            variables = {}
            for name in FORCING_VARIABLES:
                variable = output.createVariable(
                    name, 'f4', ('time', 'latitude', 'longitude'),
                    fill_value=np.float32(np.nan), zlib=True, complevel=4,
                    chunksizes=(1, min(180, selected.sizes['latitude']),
                                min(360, selected.sizes['longitude'])),
                )
                variable.setncatts({k: v for k, v in selected[name].attrs.items()
                                   if k not in ('_FillValue', 'missing_value')})
                # Normalize the equivalent ARCO fraction unit for downstream checks.
                variable.units = 'K' if name == 'sea_surface_temperature' else '1'
                variables[name] = variable
            for offset in range(0, len(times), block_steps):
                block = selected.isel(time=slice(offset, offset + block_steps)).load()
                for name, variable in variables.items():
                    values = block[name].transpose('time', 'latitude', 'longitude').values
                    if np.isinf(values).any() or not np.isfinite(values).any(axis=(1, 2)).all():
                        raise ValueError(f'{name}: empty or invalid source frame near {times[offset]}')
                    if name == 'sea_ice_cover':
                        finite = values[np.isfinite(values)]
                        if finite.min() < -1e-6 or finite.max() > 1 + 1e-6:
                            raise ValueError('sea_ice_cover is outside the fractional range [0, 1]')
                    variable[offset:offset + len(block.time)] = values.astype('float32')
                if offset == 0 or (offset // block_steps) % 20 == 0:
                    print(f'{year} {season}: {min(offset + block_steps, len(times))}/{len(times)} frames', flush=True)
            output.sync()
        with xr.open_dataset(temporary) as completed:
            validate_forcings(completed, times)
            validate_one_degree_grid(completed)
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f'Wrote {target}', flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-year', type=int, default=1981)
    parser.add_argument('--end-year', type=int, default=2025)
    parser.add_argument('--seasons', nargs='+', choices=('DJF', 'JJA'), default=['DJF', 'JJA'])
    parser.add_argument('--zarr', default=ERA5_ZARR)
    parser.add_argument('--output-dir', type=Path, default=FORCING_DIR)
    parser.add_argument('--block-steps', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.end_year < args.start_year or args.block_steps < 1:
        parser.error('end-year must be >= start-year and block-steps must be positive')
    options = {'storage_options': {'token': 'anon'}} if args.zarr.startswith('gs://') else {}
    with xr.open_zarr(args.zarr, chunks=None, **options) as source:
        for year in range(args.start_year, args.end_year + 1):
            for season in args.seasons:
                extract_one(source, year, season, args.output_dir, args.block_steps, args.overwrite)


if __name__ == '__main__':
    main()
