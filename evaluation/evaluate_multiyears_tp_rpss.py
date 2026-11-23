#!/usr/bin/env python3
"""Leave-one-year-out tercile RPSS for seasonal precipitation anomalies.

The requested year range refers to forecast initialization years.  Therefore,
JJA 2000 is verified against June-August 2000, while DJF 2000 is verified
against December 2000-February 2001.  Observation and model tercile edges are
estimated separately at every grid point after excluding the verified year.
Saved anomalies use mm/day; defaults are members 0-24 without detrending.
"""

from __future__ import annotations
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY

from training_exclusion_utils import (
    add_training_exclusion_option, evaluation_years, validate_evaluation_years,
    exclusion_suffix, exclusion_directory, exclusion_metadata, write_metric,
)
import argparse
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
import xskillscore as xs


# Use the shared anomaly paths, numeric member selection, and GPCP baseline.
from seasonal_evaluation_utils import (
    DATA_ROOT, METRICS_ROOT, DEG, FORCINGS, add_member_options, anomaly_directory,
    detrend_time, get_info, load_forecast_anomaly, load_gpcp_anomalies,
    member_limit, metric_attributes, metric_output_root,
)

CATEGORIES = ("below_normal", "near_normal", "above_normal")
QUANTILES = np.asarray([1.0 / 3.0, 2.0 / 3.0])
CLIMATOLOGY_PROBABILITY = 1.0 / 3.0

# Retain the original RPSS system labels in output filenames.
SYSTEM_LABELS = {"ECMWFAnom": "NGCM_FF", "PersistAnom": "NGCM_PF", "ECMWF": "SEAS5"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", choices=("JJA", "DJF"))
    parser.add_argument("--year-start", type=int, default=1981)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument("--models", nargs="+", choices=FORCINGS + ["ECMWF"],
                        default=["ECMWFAnom", "PersistAnom", "ECMWF"])
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--metrics-root", type=Path, default=METRICS_ROOT)
    add_member_options(parser)
    add_training_exclusion_option(parser)
    parser.add_argument("--detrend", action="store_true",
                        help="Detrend observations and each member across evaluation years before RPSS.")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--block-length", type=int, default=1,
                        help="1: IID bootstrap; larger values: circular moving blocks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-chunk-size", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    years = validate_evaluation_years(args, parser, minimum=4)
    if not 1 <= args.block_length <= len(years):
        parser.error("block-length must be between 1 and the number of retained years")
    return args


def valid_year(initialization_year: int, season: str) -> int:
    """Auxiliary January/February year; season labels always use December."""
    return initialization_year + (season == "DJF")


def forecast_path(args: argparse.Namespace, year: int) -> Path:
    start_time, _, _, _, _ = get_info(year, args.season)
    label = "ECMWF" if args.model == "ECMWF" else f"NeuralGCM_{args.model}_{DEG}"
    return anomaly_directory(args.data_root, args.model, precipitation=True) / (
        f"{label}_tp_ensmembers_ano_init-{start_time}_{args.season}_interpGPCP.nc"
    )


def load_forecast_year(args: argparse.Namespace, year: int) -> tuple[xr.DataArray, int, str]:
    ds, member_dim = load_forecast_anomaly(
        args.data_root, args.model, year, args.season,
        precipitation=True, member_count=member_limit(args),
    )
    da = ds["tp"].isel(time=0, drop=True)
    if member_dim != "member":
        da = da.rename({member_dim: "member"})
    if da.sizes["member"] < 2:
        raise ValueError("RPSS requires at least two ensemble members")
    return (da.transpose("member", "latitude", "longitude"),
            da.sizes["member"], str(forecast_path(args, year)))


def load_forecasts(
    args: argparse.Namespace, years: np.ndarray
) -> tuple[xr.DataArray, xr.DataArray, list[str]]:
    fields, counts, source_files = [], [], []
    for year in years:
        print(f"loading {args.model} {args.season} initial year {year}", flush=True)
        field, count, path = load_forecast_year(args, int(year))
        fields.append(field)
        counts.append(count)
        source_files.append(path)
    # Outer alignment preserves missing late members in all-members mode.
    forecasts = xr.concat(
        fields, dim=xr.IndexVariable("initialization_year", years),
        join="outer", coords="minimal", compat="equals",
    )
    member_count = xr.DataArray(
        np.asarray(counts, dtype=np.int16), dims="initialization_year",
        coords={"initialization_year": years}, name="member_count",
    )
    return forecasts, member_count, source_files


def load_observation_anomalies(
    args: argparse.Namespace, years: np.ndarray, forecast_grid: xr.DataArray,
) -> xr.DataArray:
    anomalies = load_gpcp_anomalies(args.data_root, years.tolist(), args.season)
    anomalies = anomalies.rename({"time": "initialization_year"})
    grid = forecast_grid.isel(initialization_year=0, member=0, drop=True)
    same_grid = (
        anomalies.sizes["latitude"] == grid.sizes["latitude"]
        and anomalies.sizes["longitude"] == grid.sizes["longitude"]
        and np.allclose(anomalies.latitude, grid.latitude, atol=1e-6)
        and np.allclose(anomalies.longitude, grid.longitude, atol=1e-6)
    )
    if not same_grid:
        raise ValueError("Forecast latitude/longitude coordinates do not match GPCP.")
    return anomalies.assign_coords(
        latitude=grid.latitude, longitude=grid.longitude,
    ).transpose("initialization_year", "latitude", "longitude")


def weighted_quantiles_1d(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return 1/3 and 2/3 quantiles using a weighted midpoint empirical CDF."""
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[valid]
    weights = weights[valid]
    if values.size < 3 or weights.sum() <= 0:
        return np.full(2, np.nan)

    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(QUANTILES, cdf, values, left=values[0], right=values[-1])


def tercile_edges(
    values: xr.DataArray,
    sample_dims: tuple[str, ...],
    sample_weights: xr.DataArray,
) -> xr.DataArray:
    stacked_values = values.stack(sample=sample_dims)
    stacked_weights = sample_weights.stack(sample=sample_dims)
    edges = xr.apply_ufunc(
        weighted_quantiles_1d,
        stacked_values,
        stacked_weights,
        input_core_dims=[["sample"], ["sample"]],
        output_core_dims=[["category_edge"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        dask_gufunc_kwargs={"output_sizes": {"category_edge": 2}},
    )
    return edges.assign_coords(category_edge=("category_edge", QUANTILES))


def category_probabilities(
    values: xr.DataArray, edges: xr.DataArray
) -> xr.DataArray:
    lower = edges.isel(category_edge=0, drop=True)
    upper = edges.isel(category_edge=1, drop=True)
    valid = values.notnull() & lower.notnull() & upper.notnull()
    probabilities = xr.concat(
        [
            xr.where(valid, (values < lower).astype(float), np.nan),
            xr.where(
                valid,
                ((values >= lower) & (values < upper)).astype(float),
                np.nan,
            ),
            xr.where(valid, (values >= upper).astype(float), np.nan),
        ],
        dim=xr.IndexVariable("category", np.asarray(CATEGORIES, dtype=str)),
    )
    return probabilities


def leave_one_year_out_scores(
    forecasts: xr.DataArray,
    observations: xr.DataArray,
    member_count: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    years = forecasts.initialization_year.values
    forecast_scores = []
    climatology_scores = []

    for target_year in years:
        print(f"calculating LOYO terciles and RPS for initial year {target_year}")
        training_years = years[years != target_year]
        forecast_train = forecasts.sel(initialization_year=training_years)
        observation_train = observations.sel(initialization_year=training_years)

        # Each training year has total weight one, irrespective of whether it
        # contains 25 or 51 members. Padding members introduced by concat have
        # zero weight.
        counts = member_count.sel(initialization_year=training_years)
        member_index = xr.DataArray(
            np.arange(forecasts.sizes["member"]), dims="member"
        )
        valid_member = member_index < counts
        forecast_weights = xr.where(valid_member, 1.0 / counts, 0.0)
        forecast_edges = tercile_edges(
            forecast_train,
            ("initialization_year", "member"),
            forecast_weights,
        )

        observation_weights = xr.ones_like(
            observation_train.initialization_year, dtype=float
        )
        observation_edges = tercile_edges(
            observation_train,
            ("initialization_year",),
            observation_weights,
        )

        forecast_probability = category_probabilities(
            forecasts.sel(initialization_year=target_year), forecast_edges
        ).mean("member", skipna=True)
        observation_probability = category_probabilities(
            observations.sel(initialization_year=target_year), observation_edges
        )
        valid = (
            forecast_probability.notnull().all("category")
            & observation_probability.notnull().all("category")
        )
        forecast_probability = forecast_probability.where(valid)
        observation_probability = observation_probability.where(valid)
        climatology_probability = xr.full_like(
            observation_probability, CLIMATOLOGY_PROBABILITY
        ).where(valid)

        forecast_rps = xs.rps(
            observation_probability,
            forecast_probability,
            category_edges=None,
            dim=[],
            input_distributions="p",
        )
        climatology_rps = xs.rps(
            observation_probability,
            climatology_probability,
            category_edges=None,
            dim=[],
            input_distributions="p",
        )
        forecast_scores.append(
            forecast_rps.expand_dims(initialization_year=[int(target_year)])
        )
        climatology_scores.append(
            climatology_rps.expand_dims(initialization_year=[int(target_year)])
        )

    return (
        xr.concat(forecast_scores, dim="initialization_year", join="exact"),
        xr.concat(climatology_scores, dim="initialization_year", join="exact"),
    )


def make_bootstrap_indices(
    n_years: int, n_bootstrap: int, block_length: int, seed: int
) -> np.ndarray:
    """Generate IID or circular moving-block initialization-year samples."""
    if block_length < 1 or block_length > n_years:
        raise ValueError(f"--block-length must be between 1 and {n_years}")
    rng = np.random.default_rng(seed)
    if block_length == 1:
        return rng.integers(0, n_years, size=(n_bootstrap, n_years))
    n_blocks = int(np.ceil(n_years / block_length))
    starts = rng.integers(0, n_years, size=(n_bootstrap, n_blocks))
    indices = (starts[..., None] + np.arange(block_length)) % n_years
    return indices.reshape(n_bootstrap, -1)[:, :n_years]


def paired_rpss(
    forecast_rps: np.ndarray, climatology_rps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate RPSS from paired annual RPS arrays along axis zero."""
    valid = np.isfinite(forecast_rps) & np.isfinite(climatology_rps)
    count = valid.sum(axis=0)
    safe_count = np.maximum(count, 1)
    mean_forecast = np.where(valid, forecast_rps, 0.0).sum(axis=0) / safe_count
    mean_climatology = (
        np.where(valid, climatology_rps, 0.0).sum(axis=0) / safe_count
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        score = 1.0 - mean_forecast / mean_climatology
    usable = (count >= 3) & (mean_climatology > 0)
    return (
        np.where(usable, score, np.nan),
        np.where(count > 0, mean_forecast, np.nan),
        np.where(count > 0, mean_climatology, np.nan),
        count,
    )


def bootstrap_pvalue(samples: np.ndarray) -> np.ndarray:
    """Two-sided bootstrap probability for a null value of zero."""
    valid = np.isfinite(samples)
    count = valid.sum(axis=0)
    below = ((samples <= 0) & valid).sum(axis=0)
    above = ((samples >= 0) & valid).sum(axis=0)
    pvalue = 2.0 * np.minimum(
        (below + 1) / (count + 1), (above + 1) / (count + 1)
    )
    return np.where(count > 0, np.minimum(pvalue, 1.0), np.nan)


def to_spatial(values: np.ndarray, space: xr.DataArray) -> xr.DataArray:
    return xr.DataArray(values, dims="space", coords={"space": space}).unstack("space")


def bootstrap_rpss(
    forecast_rps_yearly: xr.DataArray,
    climatology_rps_yearly: xr.DataArray,
    indices: np.ndarray,
    confidence: float,
    chunk_size: int,
) -> xr.Dataset:
    """Bootstrap RPSS over paired initialization years at every grid cell."""
    forecast_rps_yearly, climatology_rps_yearly = xr.align(
        forecast_rps_yearly, climatology_rps_yearly, join="exact"
    )
    spatial_dims = [
        dim for dim in forecast_rps_yearly.dims if dim != "initialization_year"
    ]
    forecast_stacked = forecast_rps_yearly.transpose(
        "initialization_year", *spatial_dims
    ).stack(space=spatial_dims)
    climatology_stacked = climatology_rps_yearly.transpose(
        "initialization_year", *spatial_dims
    ).stack(space=spatial_dims)
    forecast_values = np.asarray(forecast_stacked)
    climatology_values = np.asarray(climatology_stacked)
    n_space = forecast_values.shape[1]
    lower = np.full(n_space, np.nan, dtype=np.float32)
    upper = np.full(n_space, np.nan, dtype=np.float32)
    pvalue = np.full(n_space, np.nan, dtype=np.float32)
    qlo = (1.0 - confidence) / 2.0
    qhi = 1.0 - qlo

    for start in range(0, n_space, chunk_size):
        stop = min(start + chunk_size, n_space)
        print(f"bootstrap grid cells {start}:{stop} of {n_space}")
        forecast_chunk = forecast_values[:, start:stop]
        climatology_chunk = climatology_values[:, start:stop]
        bootstrap_scores = np.empty(
            (len(indices), stop - start), dtype=np.float32
        )
        for replicate, sample in enumerate(indices):
            bootstrap_scores[replicate] = paired_rpss(
                forecast_chunk[sample], climatology_chunk[sample]
            )[0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            lower[start:stop] = np.nanquantile(bootstrap_scores, qlo, axis=0)
            upper[start:stop] = np.nanquantile(bootstrap_scores, qhi, axis=0)
        pvalue[start:stop] = bootstrap_pvalue(bootstrap_scores)

    space = forecast_stacked["space"]
    result = xr.Dataset(
        {
            "rpss_ci_lower": to_spatial(lower, space),
            "rpss_ci_upper": to_spatial(upper, space),
            "rpss_bootstrap_pvalue": to_spatial(pvalue, space),
        }
    )
    result["rpss_significant"] = (
        (result["rpss_ci_lower"] > 0) | (result["rpss_ci_upper"] < 0)
    ).astype(np.int8)
    return result


def output_path(args: argparse.Namespace) -> Path:
    member_tag = "allmembers" if args.all_members else "25members"
    filename = (
        f"RPSS_tp_{args.system}_2.8deg_{args.season}_"
        f"{args.year_start}-{args.year_end}{exclusion_suffix(args)}_LOYO_{member_tag}.nc"
    )
    return exclusion_directory(metric_output_root(args) / "tp" / "RPSS", args) / filename


def build_output(args: argparse.Namespace) -> xr.Dataset:
    if args.year_start > args.year_end:
        raise ValueError("--year-start must not exceed --year-end")
    if args.year_end - args.year_start + 1 < 4:
        raise ValueError("At least four years are required for leave-one-year-out terciles")
    if args.n_bootstrap < 1:
        raise ValueError("--n-bootstrap must be positive")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be between 0 and 1")
    if args.bootstrap_chunk_size < 1:
        raise ValueError("--bootstrap-chunk-size must be positive")

    years = np.asarray(evaluation_years(args, minimum=4), dtype=int)
    forecasts, member_count, source_files = load_forecasts(args, years)
    observations = load_observation_anomalies(args, years, forecasts)
    # Detrend each complete member series and GPCP before estimating LOYO terciles.
    if args.detrend:
        forecasts = detrend_time(forecasts.rename({"initialization_year": "time"})).rename(
            {"time": "initialization_year"}
        )
        observations = detrend_time(observations.rename({"initialization_year": "time"})).rename(
            {"time": "initialization_year"}
        )
    forecast_rps_yearly, climatology_rps_yearly = leave_one_year_out_scores(
        forecasts, observations, member_count
    )

    forecast_rps_yearly = forecast_rps_yearly.reset_coords(drop=True)
    climatology_rps_yearly = climatology_rps_yearly.reset_coords(drop=True)
    spatial_dims = [
        dim for dim in forecast_rps_yearly.dims if dim != "initialization_year"
    ]
    forecast_stacked = forecast_rps_yearly.transpose(
        "initialization_year", *spatial_dims
    ).stack(space=spatial_dims)
    climatology_stacked = climatology_rps_yearly.transpose(
        "initialization_year", *spatial_dims
    ).stack(space=spatial_dims)
    rpss_values, forecast_mean_values, climatology_mean_values, count_values = (
        paired_rpss(np.asarray(forecast_stacked), np.asarray(climatology_stacked))
    )
    space = forecast_stacked["space"]
    rpss = to_spatial(rpss_values, space)
    mean_forecast_rps = to_spatial(forecast_mean_values, space)
    mean_climatology_rps = to_spatial(climatology_mean_values, space)
    valid_year_count = to_spatial(count_values, space)
    rpss_yearly = (1.0 - forecast_rps_yearly / climatology_rps_yearly).where(
        climatology_rps_yearly > 0
    )
    if getattr(args, 'exclude_ngcm_training', False):
        from bootstrap_skill_utils import paired_bootstrap_indices
        indices = paired_bootstrap_indices(len(years), args.n_bootstrap, args.block_length, args.seed, years)
    else:
        indices = make_bootstrap_indices(len(years), args.n_bootstrap, args.block_length, args.seed)
    bootstrap = bootstrap_rpss(
        forecast_rps_yearly, climatology_rps_yearly, indices,
        args.confidence, args.bootstrap_chunk_size,
    )

    ds = xr.Dataset(
        {
            "rpss": rpss.astype(np.float32),
            "rps_forecast": mean_forecast_rps.astype(np.float32),
            "rps_climatology": mean_climatology_rps.astype(np.float32),
            "valid_year_count": valid_year_count.astype(np.int16),
            "rpss_yearly": rpss_yearly.astype(np.float32),
            "rps_forecast_yearly": forecast_rps_yearly.astype(np.float32),
            "rps_climatology_yearly": climatology_rps_yearly.astype(np.float32),
            "member_count": member_count.astype(np.int16),
        },
        attrs={
            **exclusion_metadata(args, years),
            "title": "LOYO tercile RPSS of seasonal precipitation anomalies",
            "system": args.system,
            "model": args.model,
            **metric_attributes(member_limit(args), args.detrend),
            "season": args.season,
            "initialization_years": f"{args.year_start}-{args.year_end}",
            "valid_years": (
                f"{valid_year(args.year_start, args.season)}-"
                f"{valid_year(args.year_end, args.season)}"
            ),
            "year_definition": (
                "initialization year; DJF verifies December of the initialization "
                "year plus January-February of the following year"
            ),
            "cross_validation": (
                "leave one initialization year out; observation and forecast "
                "terciles estimated separately at every grid point"
            ),
            "forecast_tercile_samples": (
                "all retained training-year ensemble members; each training year "
                "has equal total weight"
            ),
            "observation_anomaly_reference": (
                "December 1990-February 2020 (December labels 1990-2019)"
                if args.season == "DJF" else "JJA 1991-2020"
            ),
            "gpcp_seasonal_mean": "month-length-weighted mean precipitation rate",
            "categories": json.dumps(CATEGORIES),
            "category_intervals": (
                "below: x < q1; near: q1 <= x < q2; above: x >= q2"
            ),
            "climatology_probabilities": "1/3, 1/3, 1/3",
            "rps_definition": "xskillscore.rps with probability distributions",
            "rpss_definition": "1 - mean(RPS_forecast) / mean(RPS_climatology)",
            "bootstrap_method": (
                "paired percentile bootstrap over initialization_year; the same "
                "years resample forecast and climatology RPS, and RPSS is "
                "recomputed as a ratio of resampled means"
            ),
            "bootstrap_replicates": args.n_bootstrap,
            "bootstrap_confidence": args.confidence,
            "bootstrap_block_length_years": args.block_length,
            "bootstrap_seed": args.seed,
            "bootstrap_multiple_testing_correction": "none",
            "member_selection": (
                "all available members"
                if args.all_members
                else "first 25 numeric member IDs (0-24) in every year"
            ),
            "member_count_by_year": json.dumps(
                {
                    str(int(year)): int(count)
                    for year, count in zip(years, member_count.values)
                }
            ),
            "source_files": json.dumps(source_files),
        },
    )
    ds = xr.merge([ds, bootstrap], compat="equals", join="exact")
    ds = ds.assign_coords(
        valid_year=(
            "initialization_year",
            np.asarray([valid_year(int(year), args.season) for year in years]),
        )
    )
    ds["rpss"].attrs.update(
        long_name="ranked probability skill score", units="1"
    )
    ds["rps_forecast"].attrs.update(
        long_name="mean cross-validated forecast ranked probability score",
        units="1",
    )
    ds["rps_climatology"].attrs.update(
        long_name="mean ranked probability score of equal-probability climatology",
        units="1",
    )
    ds["valid_year_count"].attrs["long_name"] = (
        "number of valid cross-validated forecast-observation pairs"
    )
    ds["rpss_yearly"].attrs.update(
        long_name="annual cross-validated ranked probability skill score",
        units="1",
        definition=(
            "1 - annual RPS_forecast / annual RPS_climatology; its temporal "
            "mean is not the multi-year rpss statistic"
        ),
    )
    ds["rps_forecast_yearly"].attrs.update(
        long_name="annual cross-validated forecast ranked probability score",
        units="1",
    )
    ds["rps_climatology_yearly"].attrs.update(
        long_name="annual ranked probability score of equal-probability climatology",
        units="1",
    )
    ds["member_count"].attrs["long_name"] = "retained ensemble member count"
    ds["valid_year"].attrs.update(
        long_name="verification year", description="DJF is initialization year + 1"
    )
    confidence_percent = 100.0 * args.confidence
    ds["rpss_ci_lower"].attrs.update(
        long_name=f"lower bound of {confidence_percent:g}% RPSS confidence interval",
        units="1",
    )
    ds["rpss_ci_upper"].attrs.update(
        long_name=f"upper bound of {confidence_percent:g}% RPSS confidence interval",
        units="1",
    )
    ds["rpss_bootstrap_pvalue"].attrs.update(
        long_name="two-sided paired-bootstrap p-value for RPSS equal to zero",
        units="1",
    )
    ds["rpss_significant"].attrs.update(
        long_name=f"RPSS {confidence_percent:g}% confidence interval excludes zero",
        flag_values=np.asarray([0, 1], dtype=np.int8),
        flag_meanings="not_significant significant",
    )
    return ds


def main() -> None:
    args = parse_args()
    for model in args.models:
        args.model = model
        args.system = SYSTEM_LABELS.get(model, f"NGCM_{model}")
        destination = output_path(args)
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists; use --overwrite: {destination}")
        output = build_output(args)
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoding = {
            name: {"zlib": True, "complevel": 4, "shuffle": True}
            for name in output.data_vars
        }
        write_metric(output, destination, getattr(args, "exclude_ngcm_training", False), encoding=encoding)
        print(f"wrote {destination}", flush=True)
        del output
        gc.collect()


if __name__ == "__main__":
    main()
