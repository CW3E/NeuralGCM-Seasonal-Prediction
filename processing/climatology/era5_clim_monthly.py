"""Seasonal ERA5 climatology from monthly means; converted from era5_clim_monthly.ipynb.

Months are equally weighted, as in the notebook. DJF year Y means December Y
through February Y+1. Input units and pressure levels are retained.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import argparse
from pathlib import Path

import numpy as np
import xarray as xr

DATA_ROOT = Path(f'{PROJECT_ROOT}/data')
SEASON_MONTHS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5),
                 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


def calculate_climatology(data_root, year_start, year_end, variables, seasons, output_dir=None, aggregation="seasonal"):
    """Read one calendar-year file at a time and average the requested monthly samples."""
    if year_start > year_end:
        raise ValueError('year_start must not exceed year_end')
    if aggregation not in ('seasonal', 'monthly', 'both'):
        raise ValueError(f'Unknown aggregation: {aggregation}')
    requested = {}
    for season in seasons:
        requested[season] = {
            (year + (1 if season == 'DJF' and month in (1, 2) else 0), month)
            for year in range(year_start, year_end + 1) for month in SEASON_MONTHS[season]
        }
    calendar_years = sorted({year for dates in requested.values() for year, month in dates})
    directory = Path(data_root) / 'ERA5/monthly'
    output_dir = Path(output_dir) if output_dir is not None else directory
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    for variable in variables:
        sums, counts = {}, {}
        source_files = []
        for year in calendar_years:
            path = directory / variable / f'ERA5.{variable}.{year}.mon.nc'
            if not path.is_file():
                raise FileNotFoundError(f'Required monthly ERA5 file is missing: {path}')
            source_files.append(str(path))
            print(f'Loading {variable}: {year}', flush=True)
            with xr.open_dataset(path) as raw:
                ds = raw.drop_vars(['number', 'expver', 'surface'], errors='ignore')
                ds = ds.rename({old: new for old, new in
                                [('valid_time', 'time'), ('pressure_level', 'level')] if old in ds})
                data = ds[variable]
                attrs = dict(data.attrs)
                dtype = data.dtype
                dates = list(zip(data.time.dt.year.values.tolist(), data.time.dt.month.values.tolist()))
                for season, wanted_dates in requested.items():
                    wanted = {date for date in wanted_dates if date[0] == year}
                    if not wanted:
                        continue
                    indices = [index for index, date in enumerate(dates) if date in wanted]
                    actual = [dates[index] for index in indices]
                    if sorted(actual) != sorted(wanted):
                        raise ValueError(f'{path}: expected one monthly value for each of '
                                         f'{sorted(wanted)}, found {sorted(actual)}')
                    # Sum/count preserves the notebook's mean(time, skipna=True),
                    # including cells with missing values in only some months.
                    monthly = data.isel(time=indices).load()
                    groups = []
                    if aggregation in ('seasonal', 'both'):
                        groups.append(((season, None), monthly))
                    if aggregation in ('monthly', 'both'):
                        for month in SEASON_MONTHS[season]:
                            month_indices = [i for i, date in enumerate(actual) if date[1] == month]
                            if month_indices:
                                groups.append(((season, month), monthly.isel(time=month_indices)))
                    for key, group in groups:
                        partial_sum = group.astype(np.float64).sum('time', skipna=True)
                        partial_count = group.count('time')
                        if key in sums:
                            previous, partial_sum = xr.align(sums[key], partial_sum, join='exact', copy=False)
                            sums[key] = previous + partial_sum
                            counts[key] = counts[key] + partial_count
                        else:
                            sums[key], counts[key] = partial_sum, partial_count

        for season, wanted in requested.items():
            def mean_for(key):
                result = sums[key] / counts[key].where(counts[key] > 0)
                if np.issubdtype(dtype, np.floating):
                    result = result.astype(dtype)
                result.attrs = attrs
                return result

            for kind in (['seasonal', 'monthly'] if aggregation == 'both' else [aggregation]):
                if kind == 'seasonal':
                    climatology = mean_for((season, None))
                    suffix = ''
                else:
                    month_coord = xr.IndexVariable('month', list(SEASON_MONTHS[season]),
                                                   attrs={'long_name': 'calendar month'})
                    climatology = xr.concat([mean_for((season, month)) for month in SEASON_MONTHS[season]],
                                            dim=month_coord, join='exact')
                    climatology.attrs = attrs
                    suffix = '.monthly'
                result = climatology.to_dataset(name=variable)
                first, last = min(wanted), max(wanted)
                result.attrs.update(
                    climatology_period=f'{year_start}-{year_end}', season=season,
                    aggregation=kind, sample_count=len(wanted),
                    seasonal_weighting='equal monthly means' if kind == 'seasonal' else 'equal years per calendar month',
                    season_year_convention='DJF uses the December year; other seasons use calendar years',
                    first_sample_month=f'{first[0]}-{first[1]:02d}',
                    last_sample_month=f'{last[0]}-{last[1]:02d}',
                    source_files='\n'.join(source_files),
                )
                if kind == 'monthly':
                    result.attrs['sample_count_per_month'] = year_end - year_start + 1
                path = output_dir / f'ERA5.{variable}.clim.{year_start}-{year_end}.{season}{suffix}.nc'
                result.to_netcdf(path)
                outputs.append(path)
                print(f'Saved {path}', flush=True)
    return outputs


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year-start', type=int, required=True, help='First season year, inclusive.')
    parser.add_argument('--year-end', type=int, required=True, help='Last season year, inclusive.')
    parser.add_argument('--variables', nargs='+', default=['z', 'q', 't', 'u', 'v'])
    parser.add_argument('--seasons', nargs='+', choices=list(SEASON_MONTHS), default=['DJF', 'JJA'])
    parser.add_argument('--aggregation', choices=['seasonal', 'monthly', 'both'], default='seasonal',
                        help='Save a seasonal mean, three monthly climatologies, or both.')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-dir', type=Path, help='Default: DATA_ROOT/ERA5/monthly.')
    args = parser.parse_args(argv)
    if args.year_start > args.year_end:
        parser.error('year_start must not exceed year_end')
    return parser, args


def main():
    parser, args = parse_arguments()
    try:
        calculate_climatology(args.data_root, args.year_start, args.year_end,
                               args.variables, args.seasons, args.output_dir, args.aggregation)
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
