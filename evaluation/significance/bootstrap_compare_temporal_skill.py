#!/usr/bin/env python3
"""Paired temporal bootstrap of anomaly TCC and RMSE differences.

Based on scripts/bootstrap_compare_temporal_skill.py. The same sampled years
are used for both systems and verification. Anomalies only; default baseline
is NGCM_ECMWFAnom, with 25 members, 1000 resamples, and 90% confidence.

--aggregation monthly reads saved monthly anomalies and compares each month
independently; all three months share one output file. No saved metric maps
are required. --remove-enso fits the seasonal-mean Niño3.4 signal on paired
valid years before resampling; optional detrending precedes ENSO removal.
"""
from __future__ import annotations
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY

import gc
import json
import warnings

import numpy as np
import xarray as xr

from enso_evaluation_utils import load_enso_predictors, remove_enso_signal, enso_metadata

from bootstrap_skill_utils import (
    comparison_arguments, comparison_attributes, comparison_fields,
    comparison_output_path, load_mean_forecast, load_observations, write_comparison,
    detrend_for_source, retained_years, paired_bootstrap_indices,
)


def correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    n = valid.sum(axis=0)
    safe_n = np.maximum(n, 1)
    am = np.where(valid, a, 0.0).sum(axis=0) / safe_n
    bm = np.where(valid, b, 0.0).sum(axis=0) / safe_n
    aa = np.where(valid, a - am, 0.0)
    bb = np.where(valid, b - bm, 0.0)
    numerator = (aa * bb).sum(axis=0)
    denominator = np.sqrt((aa * aa).sum(axis=0) * (bb * bb).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    # Repeated-year samples can have only one or two distinct values. Constant
    # series are undefined; exact +/-1 correlations must not acquire roundoff
    # signs in the bootstrap difference and alter the zero-tail probability.
    varying_a = np.max(np.where(valid, a, -np.inf), axis=0) > np.min(np.where(valid, a, np.inf), axis=0)
    varying_b = np.max(np.where(valid, b, -np.inf), axis=0) > np.min(np.where(valid, b, np.inf), axis=0)
    result = np.clip(result, -1.0, 1.0)
    near_one = np.abs(np.abs(result) - 1.0) <= 8 * np.finfo(float).eps
    result = np.where(near_one, np.sign(result), result)
    return np.where((n >= 3) & (denominator > 0) & varying_a & varying_b, result, np.nan)


def rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    valid = np.isfinite(a) & np.isfinite(b)
    n = valid.sum(axis=0)
    mse = np.where(valid, (a - b) ** 2, 0.0).sum(axis=0) / np.maximum(n, 1)
    return np.where(n >= 1, np.sqrt(mse), np.nan)


def make_bootstrap_indices(n_years: int, n_bootstrap: int, block_length: int,
                           seed: int, years=None) -> np.ndarray:
    return paired_bootstrap_indices(n_years, n_bootstrap, block_length, seed, years)


def to_spatial(values: np.ndarray, space: xr.DataArray) -> xr.DataArray:
    return xr.DataArray(values, dims="space", coords={"space": space}).unstack("space")


def bootstrap_pvalue(samples: np.ndarray) -> np.ndarray:
    valid = np.isfinite(samples)
    n = valid.sum(axis=0)
    below = ((samples <= 0) & valid).sum(axis=0)
    above = ((samples >= 0) & valid).sum(axis=0)
    pvalue = 2 * np.minimum((below + 1) / (n + 1), (above + 1) / (n + 1))
    return np.where(n > 0, np.minimum(pvalue, 1.0), np.nan)


def compare_component(f1, f2, obs, indices, confidence, chunk_size, prefix) -> xr.Dataset:
    # Month, like level and location, is an independent column; only years are sampled.
    spatial_dims = [dim for dim in obs.dims if dim != "output_year"]
    f1s = f1.transpose("output_year", *spatial_dims).stack(space=spatial_dims)
    f2s = f2.transpose("output_year", *spatial_dims).stack(space=spatial_dims)
    obs_s = obs.transpose("output_year", *spatial_dims).stack(space=spatial_dims)
    a1, a2, ao = np.asarray(f1s), np.asarray(f2s), np.asarray(obs_s)
    n_space = a1.shape[1]

    corr1, corr2 = correlation(a1, ao), correlation(a2, ao)
    rmse1, rmse2 = rmse(a1, ao), rmse(a2, ao)
    arrays = {key: np.full(n_space, np.nan) for key in (
        "corr_lo", "corr_hi", "corr_p", "rmse_lo", "rmse_hi", "rmse_p"
    )}
    qlo, qhi = (1 - confidence) / 2, 1 - (1 - confidence) / 2

    for start in range(0, n_space, chunk_size):
        stop = min(start + chunk_size, n_space)
        corr_boot = np.empty((len(indices), stop - start), dtype=np.float32)
        rmse_boot = np.empty_like(corr_boot)
        c1, c2, co = a1[:, start:stop], a2[:, start:stop], ao[:, start:stop]
        for b, sample in enumerate(indices):
            corr_boot[b] = correlation(c1[sample], co[sample]) - correlation(c2[sample], co[sample])
            rmse_boot[b] = rmse(c1[sample], co[sample]) - rmse(c2[sample], co[sample])
        arrays["corr_lo"][start:stop] = np.nanquantile(corr_boot, qlo, axis=0)
        arrays["corr_hi"][start:stop] = np.nanquantile(corr_boot, qhi, axis=0)
        arrays["corr_p"][start:stop] = bootstrap_pvalue(corr_boot)
        arrays["rmse_lo"][start:stop] = np.nanquantile(rmse_boot, qlo, axis=0)
        arrays["rmse_hi"][start:stop] = np.nanquantile(rmse_boot, qhi, axis=0)
        arrays["rmse_p"][start:stop] = bootstrap_pvalue(rmse_boot)

    space = f1s["space"]
    out = xr.Dataset({
        f"{prefix}_correlation_system1": to_spatial(corr1, space),
        f"{prefix}_correlation_system2": to_spatial(corr2, space),
        f"{prefix}_correlation_difference": to_spatial(corr1 - corr2, space),
        f"{prefix}_correlation_ci_lower": to_spatial(arrays["corr_lo"], space),
        f"{prefix}_correlation_ci_upper": to_spatial(arrays["corr_hi"], space),
        f"{prefix}_correlation_pvalue": to_spatial(arrays["corr_p"], space),
        f"{prefix}_rmse_system1": to_spatial(rmse1, space),
        f"{prefix}_rmse_system2": to_spatial(rmse2, space),
        f"{prefix}_rmse_difference": to_spatial(rmse1 - rmse2, space),
        f"{prefix}_rmse_ci_lower": to_spatial(arrays["rmse_lo"], space),
        f"{prefix}_rmse_ci_upper": to_spatial(arrays["rmse_hi"], space),
        f"{prefix}_rmse_pvalue": to_spatial(arrays["rmse_p"], space),
    })
    out[f"{prefix}_correlation_significant"] = (
        (out[f"{prefix}_correlation_ci_lower"] > 0) | (out[f"{prefix}_correlation_ci_upper"] < 0)
    ).astype("int8")
    out[f"{prefix}_rmse_significant"] = (
        (out[f"{prefix}_rmse_ci_lower"] > 0) | (out[f"{prefix}_rmse_ci_upper"] < 0)
    ).astype("int8")
    return out


def compare_anomalies(forecast1, forecast2, observations, indices, confidence, chunk_size,
                       detrend=False, source=None, enso_predictors=None):
    """Compare each circulation variable/level or precipitation on common years."""
    forecast1, forecast2, observations = xr.align(forecast1, forecast2, observations, join='exact')
    if isinstance(observations, xr.DataArray):
        forecast1 = forecast1.to_dataset(name='tp')
        forecast2 = forecast2.to_dataset(name='tp')
        observations = observations.to_dataset(name='tp')
    pieces = []
    for variable in observations.data_vars:
        f1, f2, obs = forecast1[variable], forecast2[variable], observations[variable]
        # All three series must use identical valid years for paired skill differences.
        valid = np.isfinite(f1) & np.isfinite(f2) & np.isfinite(obs)
        f1, f2, obs = f1.where(valid), f2.where(valid), obs.where(valid)
        if enso_predictors is not None:
            # Fit once on the paired valid years before resampling. Both forecast
            # systems use the shared ECMWF seasonal-mean ensemble-mean index.
            f1 = remove_enso_signal(f1, enso_predictors.forecast, detrend=detrend)
            f2 = remove_enso_signal(f2, enso_predictors.forecast, detrend=detrend)
            obs = remove_enso_signal(obs, enso_predictors.observation, detrend=detrend)
            valid = np.isfinite(f1) & np.isfinite(f2) & np.isfinite(obs)
        elif detrend:
            f1, f2, obs = (detrend_for_source(data, source) for data in (f1, f2, obs))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            result = compare_component(
                f1.rename({'time': 'output_year'}),
                f2.rename({'time': 'output_year'}),
                obs.rename({'time': 'output_year'}),
                indices, confidence, chunk_size, variable,
            )
        result[f'{variable}_valid_year_count'] = valid.sum('time').astype('int16')
        for name in result.data_vars:
            if '_correlation_' in name and not name.endswith(('significant', 'pvalue')):
                result[name].attrs['units'] = '1'
            elif '_rmse_' in name and not name.endswith(('significant', 'pvalue')):
                if 'units' in obs.attrs:
                    result[name].attrs['units'] = obs.attrs['units']
            if name.endswith('_significant'):
                result[name].attrs.update(
                    confidence=confidence, flag_values=np.asarray([0, 1], dtype='int8'),
                    flag_meanings='not_significant significant',
                )
        pieces.append(result)
    return xr.merge(pieces, join='exact')


def main():
    args = comparison_arguments(__doc__, enso=True)
    for field, source in comparison_fields(args):
        destinations = [comparison_output_path(args, model, field, source) for model in args.comparators]
        for destination in destinations:
            if destination.exists() and not args.overwrite:
                raise FileExistsError(f'Output exists; use --overwrite: {destination}')
        observations = load_observations(args, field, source, apply_detrend=False)
        minimum = 4 if getattr(args, 'remove_enso', False) and args.detrend else 3
        years = retained_years(args, observations, minimum=minimum)
        predictors = load_enso_predictors(args, years)
        indices = make_bootstrap_indices(len(years), args.n_bootstrap,
                                        args.block_length, args.seed, years)
        baseline = load_mean_forecast(args, args.baseline, field, source,
                                      years=years, apply_detrend=False)
        for model, destination in zip(args.comparators, destinations):
            print(f'Comparing TCC/RMSE: {args.baseline} minus {model}, {field}/{source} {args.season}', flush=True)
            comparator = load_mean_forecast(args, model, field, source,
                                            years=years, apply_detrend=False)
            result = compare_anomalies(baseline, comparator, observations, indices,
                                       args.confidence, args.chunk_size,
                                       detrend=args.detrend, source=source, enso_predictors=predictors)
            result.attrs.update(comparison_attributes(args, model, field, source, observations))
            if predictors is not None:
                metadata = enso_metadata(args, predictors)
                # These are bootstrap p-values, rather than Pearson p-values.
                metadata.pop('temporal_pvalue_note', None)
                result.attrs.update(metadata)
                result.attrs.update(
                    component='enso_residual',
                    enso_fit_years=json.dumps(years.tolist()),
                    enso_fit_sample='common finite years of both forecasts and observations at each cell/month',
                    enso_bootstrap_fit='ENSO/trend fits fixed before resampling; bootstrap uncertainty is conditional on those fits',
                )
            write_comparison(result, destination, args.overwrite, args.exclude_ngcm_training)
            del comparator, result
            gc.collect()
        del observations, baseline
        gc.collect()


if __name__ == '__main__':
    main()
