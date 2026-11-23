"""Regional precipitation metrics, evaluated from anomalies."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import sys

import xarray as xr
from types import SimpleNamespace
from training_exclusion_utils import exclusion_suffix, exclusion_metadata, write_metric



def write_extra_metric(value, path, anomaly, exclude_ngcm_training=False):
    """Use the same naming, provenance, and protection as the main skill maps."""
    options = SimpleNamespace(exclude_ngcm_training=exclude_ngcm_training)
    path = path.with_name(path.stem + exclusion_suffix(options) + path.suffix)
    value.attrs.update(exclusion_metadata(options, anomaly.time.values))
    write_metric(value, path, exclude_ngcm_training)




def regional_precipitation_metrics(observation, forecast, directory, label, season, suffix,
                                   exclude_ngcm_training=False):
    import array_func as af
    from metrics_precip import regional_precip_pcc, same_sign_ratio

    observation, forecast = xr.align(observation, forecast, join='exact')
    domains = [('EU', [-9, 24, 36, 59])]
    domains += [('WUS', [233, 252, 31, 49])] if season == 'DJF' else [('EA', [106, 122, 21, 44])]
    for region, domain in domains:
        obs = af.sellonlat(observation, domain)
        fcst = af.sellonlat(forecast, domain)
        target = directory / f'precip_{region}'
        target.mkdir(parents=True, exist_ok=True)
        for name, value in [('PCC', regional_precip_pcc(obs, fcst)), ('SSR', same_sign_ratio(obs, fcst))]:
            write_extra_metric(value, target / f'precip_{name}_{region}_{label}_{season}_{suffix}.nc',
                               observation, exclude_ngcm_training)
