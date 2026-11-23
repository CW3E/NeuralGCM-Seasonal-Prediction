#!/usr/bin/env python3
"""Reliability of probabilistic seasonal-anomaly events.

For each year and grid point, the forecast probability is the fraction of
ensemble members satisfying the requested anomaly event. Reliability is then
computed with xskillscore.reliability over year, latitude, and longitude using
ten probability bins bounded by np.linspace(0, 1, 11). Sharpness is stored
as the forecast-only relative frequency of using each probability bin.
"""

from __future__ import annotations
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
import xskillscore as xs

from spread_error import (
    REGIONS,
    SYSTEMS as SHARED_SYSTEMS,
    SystemConfig,
    UNITS,
    align_observation,
    choose_variable,
    gpcp_climatology,
    initial_month,
    load_era5_anomaly,
    load_era5_climatology,
    load_gpcp_monthly,
    normalize_names,
    seasonal_gpcp_mean,
    select_level,
    squeeze_nonspatial_singletons,
)


PROBABILITY_BIN_EDGES = np.linspace(0.0, 1.0, 11)

SYSTEMS = dict(SHARED_SYSTEMS)
SYSTEMS.setdefault(
    "NGCM_PF",
    SystemConfig(
        key="NGCM_PF",
        label="NGCM_PF",
        member_dim="member",
        circulation_dir="seasonal_anomalies_circ/NeuralGCM_forecasts_PersistAnom_2.8deg_6h",
        precipitation_dir="seasonal_anomalies_tp/NeuralGCM_forecasts_PersistAnom_2.8deg_6h",
        circulation_pattern=(
            "NeuralGCM_PersistAnom_2.8deg_ensmembers_ano_init-"
            "{initial_year}-{initial_month}-01_{season}_interpERA5.nc"
        ),
        precipitation_pattern=(
            "NeuralGCM_PersistAnom_2.8deg_tp_ensmembers_ano_init-"
            "{initial_year}-{initial_month}-01_{season}_interpGPCP.nc"
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=tuple(SYSTEMS), required=True)
    parser.add_argument("--season", choices=("DJF", "JJA"), required=True)
    parser.add_argument(
        "--variable", choices=("tp", "u", "v", "z", "q", "t"), required=True
    )
    parser.add_argument("--level", type=int, default=None)
    parser.add_argument("--start-year", type=int, default=1981)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument(
        "--max-members",
        type=int,
        choices=(25,),
        default=25,
        help="Use the first 25 members in numeric member-ID order.",
    )
    parser.add_argument("--event", choices=("above", "below"), default="above")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Anomaly threshold in the variable's native units.",
    )
    parser.add_argument(
        "--regions", nargs="+", choices=tuple(REGIONS), default=list(REGIONS)
    )
    parser.add_argument(
        "--forecasts-root", type=Path,
        default=Path(f"{PROJECT_ROOT}/forecasts"),
        help="Root containing seasonal_anomalies_circ and seasonal_anomalies_tp",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(f"{PROJECT_ROOT}/data"),
    )
    parser.add_argument(
        "--era5-climatology-template",
        default=None,
        help=(
            "Optional full path template; the default follows the existing "
            "ERA5 seasonal-climatology naming convention."
        ),
    )
    parser.add_argument("--output-root", type=Path, default=None,
                        help=f"Default: {PROJECT_ROOT}/metrics/members25/original/reliability_seasonal")
    parser.add_argument("--strict-grid", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_target(args: argparse.Namespace) -> None:
    if args.variable == "tp" and args.level is not None:
        raise ValueError("--level must be omitted for tp")
    if args.variable != "tp" and args.level is None:
        raise ValueError(f"--level is required for {args.variable}")


def target_tag(variable: str, level: int | None) -> str:
    return "tp" if variable == "tp" else f"{variable}{level}"


def threshold_tag(value: float) -> str:
    text = f"{value:g}".replace("-", "m").replace(".", "p")
    return text


def forecast_path(args: argparse.Namespace, year: int) -> Path:
    config = SYSTEMS[args.system]
    fields = {
        "initial_year": year,
        "initial_month": initial_month(args.season),
        "season": args.season,
    }
    if args.variable == "tp":
        return (
            args.forecasts_root
            / config.precipitation_dir
            / config.precipitation_pattern.format(**fields)
        )
    return (
        args.forecasts_root
        / config.circulation_dir
        / config.circulation_pattern.format(**fields)
    )


def load_forecast(args: argparse.Namespace, year: int) -> tuple[xr.DataArray, int]:
    path = forecast_path(args, year)
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as opened:
        ds = normalize_names(opened)
        da = choose_variable(ds, args.variable)
        da = select_level(da, args.level, args.variable)

        member_dim = SYSTEMS[args.system].member_dim
        if member_dim not in da.dims:
            alternate = "number" if member_dim == "member" else "member"
            if alternate not in da.dims:
                raise ValueError(f"No ensemble dimension in {path}: {da.dims}")
            member_dim = alternate
        if member_dim != "member":
            da = da.rename({member_dim: "member"})
        if args.max_members != 25:
            raise ValueError("This workflow requires exactly the first 25 members")
        if "member" in da.coords:
            ids = np.asarray(da.member.values, dtype=float)
            if not np.isfinite(ids).all() or len(np.unique(ids)) != len(ids):
                raise ValueError("Member IDs must be finite and unique")
            da = da.isel(member=np.argsort(ids))
        if args.max_members > 0:
            da = da.isel(member=slice(0, args.max_members))
        count = da.sizes["member"]
        if count < 2:
            raise ValueError(f"At least two members are required; found {count}")
        if args.max_members > 0 and count < args.max_members:
            raise ValueError(
                f"Requested {args.max_members} members, but only {count} are available"
            )
        da = squeeze_nonspatial_singletons(
            da, keep=("member", "latitude", "longitude")
        )
        da = da.transpose("member", "latitude", "longitude").load()
    return da, count


def event_condition(
    field: xr.DataArray, event: str, threshold: float
) -> xr.DataArray:
    return field > threshold if event == "above" else field < threshold


def output_path(args: argparse.Namespace) -> Path:
    root = args.output_root or (
        Path(f"{PROJECT_ROOT}/metrics/members25/original/reliability_seasonal")
    )
    tag = target_tag(args.variable, args.level)
    event = f"{args.event}{threshold_tag(args.threshold)}"
    return (
        root
        / args.season
        / tag
        / (
            f"reliability_{args.system}_{tag}_{args.season}_"
            f"{args.start_year}-{args.end_year}_{event}.nc"
        )
    )


def build_dataset(args: argparse.Namespace) -> xr.Dataset:
    years = np.arange(args.start_year, args.end_year + 1, dtype=int)
    if args.start_year > args.end_year:
        raise ValueError("--start-year must not exceed --end-year")

    if args.variable == "tp":
        gpcp = load_gpcp_monthly(args)
        climatology = gpcp_climatology(gpcp, args.season)
    else:
        gpcp = None
        climatology = load_era5_climatology(args)

    probabilities = []
    forecast_probabilities = []
    observations = []
    member_counts = []
    source_files = []
    for year in years:
        print(
            f"[{args.system} {args.season} "
            f"{target_tag(args.variable, args.level)}] {year}"
        )
        forecast, count = load_forecast(args, int(year))
        if args.variable == "tp":
            observation = (
                seasonal_gpcp_mean(gpcp, int(year), args.season) - climatology
            )
        else:
            observation = load_era5_anomaly(args, int(year), climatology)
        observation = align_observation(
            forecast.isel(member=0, drop=True), observation, args.strict_grid
        )

        member_event = xr.where(
            forecast.notnull(),
            event_condition(forecast, args.event, args.threshold).astype(float),
            np.nan,
        )
        probability = member_event.mean("member", skipna=True)
        forecast_probabilities.append(probability.expand_dims(year=[int(year)]))
        valid = probability.notnull() & observation.notnull()
        probability = probability.where(valid)
        # xskillscore.reliability requires a boolean observation array. Invalid
        # observations are set to False only after their forecast probability
        # is masked, so they cannot enter any probability bin or sample count.
        observed_event = event_condition(
            observation, args.event, args.threshold
        ).where(valid, False).astype(bool)
        probability = probability.expand_dims(year=[int(year)])
        observed_event = observed_event.expand_dims(year=[int(year)])
        probabilities.append(probability)
        observations.append(observed_event)
        member_counts.append(count)
        source_files.append(str(forecast_path(args, int(year))))

    probability = xr.concat(
        probabilities, dim="year", join="exact", coords="minimal", compat="equals"
    )
    observed_event = xr.concat(
        observations, dim="year", join="exact", coords="minimal", compat="equals"
    )

    forecast_probability = xr.concat(
        forecast_probabilities, dim="year", join="exact", coords="minimal", compat="equals"
    )
    forecast_counts = []
    observed_frequencies = []
    sample_counts = []
    for region in args.regions:
        lat_min, lat_max = REGIONS[region]
        mask = (probability.latitude >= lat_min) & (probability.latitude <= lat_max)
        region_latitudes = probability.latitude.where(mask, drop=True)
        # Coordinate-based selection preserves the boolean dtype required by
        # xskillscore.reliability. DataArray.where would promote the boolean
        # observations to float because its default fill value is NaN.
        forecast_values = forecast_probability.sel(latitude=region_latitudes).values.ravel()
        forecast_counts.append(np.histogram(
            forecast_values[np.isfinite(forecast_values)], bins=PROBABILITY_BIN_EDGES
        )[0])
        p_region = probability.sel(latitude=region_latitudes)
        o_region = observed_event.sel(latitude=region_latitudes)
        if o_region.dtype != np.bool_:
            raise TypeError(
                "Reliability observations must remain boolean after regional "
                f"selection; found {o_region.dtype} for {region}"
            )
        reliability = xs.reliability(
            o_region,
            p_region,
            dim=["year", "latitude", "longitude"],
            probability_bin_edges=PROBABILITY_BIN_EDGES,
        )
        observed_frequencies.append(reliability.expand_dims(region=[region]))
        sample_counts.append(
            reliability.coords["samples"].reset_coords(drop=True).expand_dims(
                region=[region]
            )
        )

    observed_frequency = xr.concat(observed_frequencies, dim="region", coords="different", compat="equals")
    observed_frequency = observed_frequency.reset_coords("samples", drop=True)
    sample_count = xr.concat(sample_counts, dim="region")
    observed_frequency.name = "observed_frequency"
    sample_count.name = "sample_count"

    forecast_count = xr.DataArray(
        np.asarray(forecast_counts, dtype=np.int64),
        dims=("region", "forecast_probability"),
        coords={"region": sample_count.region,
                "forecast_probability": sample_count.forecast_probability},
    )
    forecast_total = forecast_count.sum("forecast_probability")
    forecast_frequency = forecast_count / forecast_total.where(forecast_total > 0)

    ds = xr.Dataset(
        {
            "observed_frequency": observed_frequency,
            "sample_count": sample_count.astype(np.int64),
            "forecast_count": forecast_count,
            "forecast_frequency": forecast_frequency,
            "member_count": ("year", np.asarray(member_counts, dtype=np.int16)),
            "probability_bin_edges": (
                "probability_bin_edge", PROBABILITY_BIN_EDGES
            ),
        },
        attrs={
            "title": "Reliability of a seasonal-mean anomaly event",
            "system": args.system,
            "variable": args.variable,
            "level_hpa": args.level if args.level is not None else "none",
            "units": UNITS[args.variable],
            "season": args.season,
            "event": args.event,
            "event_definition": f"anomaly {args.event} {args.threshold:g}",
            "threshold": args.threshold,
            "probability_definition": "fraction of ensemble members satisfying event",
            "probability_bin_edges": "np.linspace(0, 1, 11)",
            "sample_dimensions": "year, latitude, longitude",
            "spatial_weighting": (
                "none; xskillscore.reliability pools valid grid-point samples"
            ),
            "year_definition": (
                "initial year; DJF uses December of year and January-February of year+1"
            ),
            "climatology_period": "1991-2020 initial years",
            "z_unit_handling": (
                "Forecast anomalies are geopotential height; ERA5 raw and "
                "climatology fields are divided by g=9.80665"
                if args.variable == "z"
                else "not applicable"
            ),
            "source_files": json.dumps(source_files),
        },
    )
    ds["observed_frequency"].attrs["long_name"] = (
        "observed relative frequency conditional on forecast probability bin"
    )
    ds["sample_count"].attrs["long_name"] = "number of samples in probability bin"
    ds["forecast_count"].attrs.update(
        long_name="number of valid forecasts in each probability bin",
        observation_mask="none; includes forecasts with missing observations",
    )
    ds["forecast_frequency"].attrs.update(
        long_name="forecast probability usage frequency (sharpness)",
        units="1",
        normalization="forecast_count / sum(forecast_count) within each region",
        observation_mask="none; forecast-only statistic",
    )
    return ds


def main() -> None:
    args = parse_args()
    validate_target(args)
    path = output_path(args)
    if path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {path}; use --overwrite")
    ds = build_dataset(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {
        "observed_frequency": {"zlib": True, "complevel": 4},
        "sample_count": {"zlib": True, "complevel": 4},
        "forecast_count": {"zlib": True, "complevel": 4},
        "forecast_frequency": {"zlib": True, "complevel": 4},
    }
    ds.to_netcdf(path, encoding=encoding)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
