"""Paths, calendars and strict readers for saved monthly precipitation anomalies.

Readers never calculate anomalies or access raw forecasts/climatologies.
"""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from seasonal_evaluation_utils import (DEG, get_info, select_season, forecast_product_name,
                                       select_members)


def ordered_months(data, months):
    """Validate three distinct months and put them in season order (including DJF)."""
    data = select_season(data, months)
    return data.isel(time=[int(np.flatnonzero(data.time.dt.month.values == month)[0])
                           for month in months])


def season_dates(year, season):
    return pd.date_range(f'{year}-12-01' if season == 'DJF' else f'{year}-06-01',
                         periods=3, freq='MS')


def monthly_anomaly_root(data_root):
    return Path(data_root).parent / 'forecasts/monthly_anomalies_tp'


def monthly_forecast_path(root, model, year, season, kind='ensmembers'):
    label = 'ECMWF' if model == 'ECMWF' else f'NeuralGCM_{model}_{DEG}'
    start = get_info(year, season)[0]
    return (Path(root) / forecast_product_name(model) /
            f'{label}_tp_{kind}_ano_init-{start}_{season}_monthly_interpGPCP.nc')


def read_monthly_anomaly(path, year, season, member_dim=None, member_count=25):
    """Validate saved units, undetrended provenance and all three valid months."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing saved monthly anomaly: {path}; '
                                'run calculate_anomalies.sh with aggregation="monthly" first')
    months = get_info(year, season)[2]
    with xr.open_dataset(path) as ds:
        for key, expected in [('aggregation', 'monthly'), ('season', season),
                              ('season_year', year), ('detrended', 0)]:
            if ds.attrs.get(key) != expected:
                raise ValueError(f'{path}: expected {key}={expected!r}')
        if ds.tp.attrs.get('units') != 'mm/day':
            raise ValueError(f'{path}: expected monthly anomalies in mm/day')
        tp = ordered_months(ds.tp, months)
        dates = season_dates(year, season)
        if not np.array_equal(tp.time.dt.year, dates.year):
            raise ValueError(f'{path}: valid months do not match season year {year}')
        if member_dim is not None:
            tp = select_members(tp, member_dim, member_count)
        tp = tp.load()
        if not bool(np.isfinite(tp).any(dim=['latitude', 'longitude']).all()):
            raise ValueError(f'{path}: Missing monthly precipitation for at least one member/month')
    # Month numbers carry the lead/calendar identity; time indexes evaluation years.
    return tp.rename(time='month').assign_coords(month=months).expand_dims(time=[year])


def load_monthly_gpcp_series(root, years, season):
    return xr.concat([read_monthly_anomaly(Path(root) / 'GPCP' /
                     f'GPCP_tp_ano_{year}_{season}_monthly.nc', year, season)
                     for year in years], dim='time', join='exact')


def load_monthly_forecast_series(root, model, years, season, member_count=25):
    member_dim = 'number' if model == 'ECMWF' else 'member'
    pieces = []
    for year in years:
        path = monthly_forecast_path(root, model, year, season)
        print(f'Loading saved monthly anomalies: {model} {season} {year}', flush=True)
        members = read_monthly_anomaly(path, year, season, member_dim, member_count)
        pieces.append(members.mean(member_dim, keep_attrs=True))
    return xr.concat(pieces, dim='time', join='exact')
