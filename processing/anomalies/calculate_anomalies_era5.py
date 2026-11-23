#!/usr/bin/env python3
"""Save reusable ERA5 circulation anomalies from monthly fields.

The supplied 1991-2020 seasonal climatologies and equal-month seasonal average
are unchanged. DJF uses December of the labeled year and the next January/February.
Outputs are undetrended, so the same files support both metric configurations.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import argparse
import gc
import json
from pathlib import Path
import tempfile

from seasonal_evaluation_utils import (
    DATA_ROOT, VARNAMES, calculate_era5_anomalies, era5_anomaly_path, get_info,
)

UNITS = {'z': 'm', 'q': 'kg kg-1', 't': 'K', 'u': 'm s-1', 'v': 'm s-1'}


def save_era5_anomalies(data_root, years, season, output_dir=None, overwrite=False):
    """Write one complete season at a time to bound memory and support restarts."""
    data_root = Path(data_root)
    output_dir = Path(output_dir) if output_dir is not None else data_root/'ERA5/monthly/anomalies'
    output_dir.mkdir(parents=True, exist_ok=True)
    for year in years:
        path = output_dir / era5_anomaly_path(data_root, year, season).name
        if path.is_file() and not overwrite:
            print(f'Skipping existing {path}', flush=True)
            continue
        print(f'Calculating ERA5 circulation anomalies: {season} {year}', flush=True)
        # Always use the raw calculation, including when replacing a cached file.
        anomalies = calculate_era5_anomalies(data_root, [year], season)
        _, end, _, _, _ = get_info(year, season)
        directory = data_root/'ERA5/monthly'
        calendar_years = [year, year+1] if season == 'DJF' else [year]
        anomalies.attrs.update(
            observation_source='ERA5', season=season, season_year=int(year),
            year_definition='DJF uses December/initialization year; JJA uses calendar year',
            climatology_period='1991-2020',
            climatology_source='existing ERA5 seasonal climatology files; not recomputed',
            seasonal_weighting='equal monthly means',
            anomaly_definition='three-month mean minus the supplied seasonal climatology',
            detrended=0, geopotential_conversion='z divided by 9.80665 in fields and climatology',
            season_start=f'{year}-12-01' if season == 'DJF' else f'{year}-06-01', season_end=end,
            climatology_files=json.dumps([str(directory/f'ERA5.{var}.clim.1991-2020.{season}.nc') for var in VARNAMES]),
            monthly_source_files=json.dumps([str(directory/var/f'ERA5.{var}.{y}.mon.nc')
                                             for var in VARNAMES for y in calendar_years]),
        )
        for var in VARNAMES:
            anomalies[var].attrs.update(units=UNITS[var],
                                       long_name=f'ERA5 {var} seasonal anomaly')
        anomalies['z'].attrs['standard_name'] = 'geopotential_height'
        anomalies.time.attrs.update(long_name='season year',
                                    description='DJF: December year; JJA: June-August calendar year')
        # Publish only a complete NetCDF file, so readers cannot see a partial write.
        with tempfile.NamedTemporaryFile(prefix=f'.{path.stem}.', suffix='.nc',
                                         dir=output_dir, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            encoding = {var: {'zlib': True, 'complevel': 4} for var in VARNAMES}
            anomalies.to_netcdf(temporary_path, encoding=encoding)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f'Saved {path}', flush=True)
        del anomalies
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('season', nargs='?', choices=['both', 'JJA', 'DJF'], default='both')
    parser.add_argument('--year-start', type=int, default=1981)
    parser.add_argument('--year-end', type=int, default=2024)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        help='Default: DATA_ROOT/ERA5/monthly/anomalies')
    parser.add_argument('--overwrite', action='store_true', help='Recalculate and replace existing outputs.')
    args = parser.parse_args()
    if args.year_start > args.year_end:
        parser.error('year-start must not exceed year-end')
    seasons = ['JJA', 'DJF'] if args.season == 'both' else [args.season]
    for season in seasons:
        save_era5_anomalies(args.data_root, range(args.year_start, args.year_end+1),
                            season, args.output_dir, args.overwrite)


if __name__ == '__main__':
    main()
