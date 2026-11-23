"""Paired temporal bootstrap of seasonal precipitation anomaly RPSS differences.

Based on scripts/bootstrap_compare_tp_rpss.py. Annual LOYO RPS is calculated
from the new GPCP-grid anomalies; no saved RPSS files are required.
The default baseline is NGCM_ECMWFAnom, with 1000 resamples and 90% confidence.
"""
from __future__ import annotations
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import argparse
import gc
import json
import warnings
import numpy as np
import xarray as xr
from bootstrap_skill_utils import comparison_arguments, comparison_attributes, comparison_fields, comparison_output_path, load_observations, write_comparison, detrend_for_source, retained_years, paired_bootstrap_indices

def evaluation_module(source):
    import evaluate_multiyears_tp_rpss as evaluation
    return evaluation

def load_member_forecasts(args, model, source, years):
    model_args = argparse.Namespace(**vars(args))
    model_args.model = model
    return evaluation_module(source).load_forecasts(model_args, np.asarray(years, dtype=int))

def annual_scores(args, model, source, observations, member_inputs=None, valid_mask=None):
    """Fit trends and LOYO categories on the accepted, paired observation seasons."""
    years = np.asarray(observations.time.values, dtype=int)
    if member_inputs is None:
        member_inputs = load_member_forecasts(args, model, source, years)
    forecasts, member_count, paths = member_inputs
    obs = observations.rename({'time': 'initialization_year'})
    forecasts, obs = xr.align(forecasts, obs, join='exact')
    valid = np.isfinite(obs) & np.isfinite(forecasts).any('member')
    if valid_mask is not None:
        valid, valid_mask = xr.align(valid, valid_mask, join='exact')
        valid = valid & valid_mask
    forecasts, obs = (forecasts.where(valid), obs.where(valid))
    if args.detrend:
        forecasts, obs = (detrend_for_source(data.rename({'initialization_year': 'time'}), source).rename({'time': 'initialization_year'}) for data in (forecasts, obs))
    forecast_rps, climatology_rps = evaluation_module(source).leave_one_year_out_scores(forecasts, obs, member_count)
    return xr.Dataset({'rps_forecast_yearly': forecast_rps.reset_coords(drop=True), 'rps_climatology_yearly': climatology_rps.reset_coords(drop=True), 'member_count': member_count}, attrs={**observations.attrs, 'source_files': json.dumps(paths)})

def make_bootstrap_indices(n_years: int, n_bootstrap: int, block_length: int, seed: int, years=None) -> np.ndarray:
    return paired_bootstrap_indices(n_years, n_bootstrap, block_length, seed, years)

def rpss_from_annual(forecast: np.ndarray, climatology: np.ndarray) -> np.ndarray:
    valid = np.isfinite(forecast) & np.isfinite(climatology)
    count = valid.sum(axis=0)
    safe_count = np.maximum(count, 1)
    forecast_mean = np.where(valid, forecast, 0.0).sum(axis=0) / safe_count
    climatology_mean = np.where(valid, climatology, 0.0).sum(axis=0) / safe_count
    with np.errstate(divide='ignore', invalid='ignore'):
        result = 1.0 - forecast_mean / climatology_mean
    return np.where((count >= 3) & (climatology_mean > 0), result, np.nan)

def bootstrap_pvalue(samples: np.ndarray) -> np.ndarray:
    valid = np.isfinite(samples)
    count = valid.sum(axis=0)
    below = ((samples <= 0) & valid).sum(axis=0)
    above = ((samples >= 0) & valid).sum(axis=0)
    pvalue = 2.0 * np.minimum((below + 1) / (count + 1), (above + 1) / (count + 1))
    return np.where(count > 0, np.minimum(pvalue, 1.0), np.nan)

def to_spatial(values: np.ndarray, space: xr.DataArray) -> xr.DataArray:
    return xr.DataArray(values, dims='space', coords={'space': space}).unstack('space')

def compare(args: argparse.Namespace, system1: xr.Dataset, system2: xr.Dataset) -> xr.Dataset:
    if args.n_bootstrap < 1:
        raise ValueError('--n-bootstrap must be positive')
    if not 0 < args.confidence < 1:
        raise ValueError('--confidence must be between 0 and 1')
    if args.chunk_size < 1:
        raise ValueError('--chunk-size must be positive')
    system1, system2 = xr.align(system1, system2, join='exact')
    time_dim = 'initialization_year'
    if time_dim not in system1['rps_forecast_yearly'].dims:
        raise ValueError(f'{time_dim!r} dimension not found')
    spatial_dims = [dim for dim in system1['rps_forecast_yearly'].dims if dim != time_dim]

    def stacked(dataset: xr.Dataset, variable: str) -> xr.DataArray:
        return dataset[variable].transpose(time_dim, *spatial_dims).stack(space=spatial_dims)
    f1 = stacked(system1, 'rps_forecast_yearly')
    c1 = stacked(system1, 'rps_climatology_yearly')
    f2 = stacked(system2, 'rps_forecast_yearly')
    c2 = stacked(system2, 'rps_climatology_yearly')
    a_f1, a_c1, a_f2, a_c2 = map(np.asarray, (f1, c1, f2, c2))
    valid = np.isfinite(a_f1) & np.isfinite(a_c1) & np.isfinite(a_f2) & np.isfinite(a_c2)
    a_f1, a_c1, a_f2, a_c2 = [np.where(valid, a, np.nan) for a in (a_f1, a_c1, a_f2, a_c2)]
    score1 = rpss_from_annual(a_f1, a_c1)
    score2 = rpss_from_annual(a_f2, a_c2)
    difference = score1 - score2
    indices = make_bootstrap_indices(f1.sizes[time_dim], args.n_bootstrap, args.block_length, args.seed, f1[time_dim].values)
    n_space = f1.sizes['space']
    lower = np.full(n_space, np.nan, dtype=np.float32)
    upper = np.full(n_space, np.nan, dtype=np.float32)
    pvalue = np.full(n_space, np.nan, dtype=np.float32)
    qlo = (1.0 - args.confidence) / 2.0
    qhi = 1.0 - qlo
    for start in range(0, n_space, args.chunk_size):
        stop = min(start + args.chunk_size, n_space)
        print(f'bootstrap grid cells {start}:{stop} of {n_space}')
        boot = np.empty((args.n_bootstrap, stop - start), dtype=np.float32)
        for replicate, sample in enumerate(indices):
            boot[replicate] = rpss_from_annual(a_f1[sample, start:stop], a_c1[sample, start:stop]) - rpss_from_annual(a_f2[sample, start:stop], a_c2[sample, start:stop])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            lower[start:stop] = np.nanquantile(boot, qlo, axis=0)
            upper[start:stop] = np.nanquantile(boot, qhi, axis=0)
        pvalue[start:stop] = bootstrap_pvalue(boot)
    space = f1['space']
    output = xr.Dataset({'valid_year_count': to_spatial(valid.sum(axis=0), space).astype(np.int16), 'rpss_system1': to_spatial(score1, space).astype(np.float32), 'rpss_system2': to_spatial(score2, space).astype(np.float32), 'rpss_difference': to_spatial(difference, space).astype(np.float32), 'rpss_difference_ci_lower': to_spatial(lower, space), 'rpss_difference_ci_upper': to_spatial(upper, space), 'rpss_difference_pvalue': to_spatial(pvalue, space)}, attrs={'title': 'Paired temporal-bootstrap difference in seasonal RPSS', 'system1': args.baseline, 'system2': args.comparator, 'difference_definition': 'RPSS(system1) - RPSS(system2)', 'bootstrap_dimension': time_dim, 'bootstrap_method': 'paired percentile bootstrap; both systems use identical sampled initialization years and each RPSS is recomputed from annual RPS', 'bootstrap_replicates': args.n_bootstrap, 'bootstrap_confidence': args.confidence, 'bootstrap_block_length_years': args.block_length, 'bootstrap_seed': args.seed, 'multiple_testing_correction': 'none', 'source_files': json.dumps(json.loads(system1.attrs['source_files']) + json.loads(system2.attrs['source_files']))})
    output['rpss_difference_significant'] = ((output['rpss_difference_ci_lower'] > 0) | (output['rpss_difference_ci_upper'] < 0)).astype(np.int8)
    output['rpss_difference_significant'].attrs.update(long_name=f'RPSS difference {100 * args.confidence:g}% confidence interval excludes zero', flag_values=np.asarray([0, 1], dtype=np.int8), flag_meanings='not_significant significant')
    for name in output.data_vars:
        if name.startswith('rpss_') and (not name.endswith(('pvalue', 'significant'))):
            output[name].attrs['units'] = '1'
    return output

def main() -> None:
    args = comparison_arguments(__doc__, precipitation_only=True)
    for field, source in comparison_fields(args):
        destinations = [comparison_output_path(args, model, field, source, rpss=True) for model in args.comparators]
        for destination in destinations:
            if destination.exists() and (not args.overwrite):
                raise FileExistsError(f'Output exists; use --overwrite: {destination}')
        observations = load_observations(args, field, source, apply_detrend=False)
        years = retained_years(args, observations, minimum=4)
        make_bootstrap_indices(len(years), 1, args.block_length, args.seed, years)
        baseline_members = load_member_forecasts(args, args.baseline, source, years)
        for model, destination in zip(args.comparators, destinations):
            print(f'Comparing RPSS: {args.baseline} minus {model}, {source} {args.season}', flush=True)
            comparator_members = load_member_forecasts(args, model, source, years)
            f1, f2, obs = xr.align(baseline_members[0], comparator_members[0], observations.rename({'time': 'initialization_year'}), join='exact', exclude={'member'})
            paired = np.isfinite(obs) & np.isfinite(f1).any('member') & np.isfinite(f2).any('member')
            baseline = annual_scores(args, args.baseline, source, observations, baseline_members, paired)
            comparator = annual_scores(args, model, source, observations, comparator_members, paired)
            args.comparator = model
            output = compare(args, baseline, comparator)
            output.attrs.update(comparison_attributes(args, model, field, source, observations))
            output.attrs.update(bootstrap_dimension='initialization_year', bootstrap_method='paired percentile bootstrap of annual LOYO RPS; RPSS recomputed as a ratio of means in each resample', difference_definition='RPSS(system1 baseline) - RPSS(system2 comparator)')
            write_comparison(output, destination, args.overwrite, args.exclude_ngcm_training)
            del comparator, baseline, comparator_members, f1, f2, obs, paired, output
            gc.collect()
        del baseline_members, observations
        gc.collect()
if __name__ == '__main__':
    main()
