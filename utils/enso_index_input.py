"""ENSO index input validation used by optional residual evaluation."""
import json
import numpy as np
import xarray as xr

def select_member_ids(data, dim='member', count=25, legacy_ngcm=False):
    """Select numeric IDs, recovering documented legacy NGCM lexical order only."""
    if dim not in data.coords:
        labels = (sorted(range(data.sizes[dim]), key=lambda v: f'member{v}_')
                  if legacy_ngcm else np.arange(data.sizes[dim]))
        data = data.assign_coords({dim: labels})
    ids = np.asarray(data[dim])
    if len(np.unique(ids)) != len(ids) or not set(range(count)).issubset(set(ids.tolist())):
        raise ValueError(f'Required unique numeric member IDs 0--{count - 1} are missing')
    return data.sel({dim: np.arange(count)})

def load_index(path, years, season, year_offset=0, member_count=25, djf_year_label='january'):
    """Map supplied SST labels onto circulation years, without dropping years.

    Supplied project DJF indices label January/February (December year + 1).
    year_offset refers to the SST December/calendar year relative to circulation.
    """
    years = np.asarray(years, dtype=int)
    with xr.open_dataset(path) as ds:
        name = 'sst' if 'sst' in ds else next(iter(ds.data_vars)) if len(ds.data_vars) == 1 else None
        if name is None:
            raise ValueError(f'{path}: expected one SST index variable')
        data = ds[name].reset_coords(drop=True)
        if 'time' in data.dims:
            data = data.rename(time='year')
        if 'year' not in data.coords:
            raise ValueError(f'{path}: index requires explicit years')
        raw = np.asarray(data.year)
        labels = data.year.dt.year.values if np.issubdtype(raw.dtype, np.datetime64) else raw
        if not np.isfinite(labels).all() or not np.equal(labels, np.asarray(labels, dtype=int)).all():
            raise ValueError(f'{path}: invalid SST year labels')
        labels = np.asarray(labels, dtype=int)
        if len(np.unique(labels)) != len(labels):
            raise ValueError(f'{path}: duplicate SST years')
        data = data.assign_coords(year=labels)
        requested = years + year_offset + int(season == 'DJF' and djf_year_label == 'january')
        missing = requested[~np.isin(requested, labels)]
        if missing.size:
            raise ValueError(f'Missing SST years in {path}: {missing.tolist()}')
        data = data.sel(year=requested).assign_coords(year=years)
        if 'number' in data.dims:
            data = data.rename(number='member')
        if 'member' in data.dims:
            data = select_member_ids(data, count=member_count)
        if set(data.dims) not in ({'year'}, {'year', 'member'}):
            raise ValueError(f'{path}: expected annual or year/member indices, found {data.dims}')
        data = data.transpose('year', ...).load()
    if not np.isfinite(data).all():
        raise ValueError(f'{path}: a selected SST index value is missing or non-finite')
    data.attrs.update(source_file=str(path), source_year_labels=json.dumps(requested.tolist()),
                      index_pairing='member-matched' if 'member' in data.dims else 'one annual SST value shared by all members')
    return data
