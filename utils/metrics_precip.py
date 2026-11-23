# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import numpy as np
import xskillscore as xs

def regional_precip_pcc(obs, fcst, domain=None):
    
    if domain is not None:
        lon_min, lon_max, lat_min, lat_max = domain
        assert len(domain) == 4, "Domain should be a list of [lon_min, lon_max, lat_min, lat_max]"
        obs = obs.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))
        fcst = fcst.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))
        # fcst = fcst.loc[lat_min:lat_max, lon_min:lon_max]
        # obs = obs.loc[lat_min:lat_max, lon_min:lon_max]

    weights = np.cos(np.deg2rad(obs.latitude))
    weights = weights.expand_dims({'longitude': obs.longitude})
    weights = weights / weights.mean() 
    weights = weights.transpose('latitude', 'longitude')

    pcc = xs.pearson_r(obs, fcst, dim=['latitude', 'longitude'], weights=weights, skipna=True)
    
    return pcc


def same_sign_ratio(obs_ano, fcst_ano, domain=None):
    
    if domain is not None:
        lon_min, lon_max, lat_min, lat_max = domain
        assert len(domain) == 4, "Domain should be a list of [lon_min, lon_max, lat_min, lat_max]"
        obs_ano = obs_ano.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))
        fcst_ano = fcst_ano.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))

    same_sign = (obs_ano * fcst_ano) > 0
    ratio = same_sign.sum(dim=['latitude', 'longitude']) / np.prod(obs_ano.shape[-2:])
    
    return ratio
