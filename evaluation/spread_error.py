#!/usr/bin/env python3
"""Compute binned spread-skill relationships for seasonal-mean anomalies.

The sample axis is the pooled set of (initial year, latitude, longitude) points
inside each requested latitude band.  Samples are sorted by ensemble spread,
placed into approximately equally weighted bins, and summarized as

    binned spread = sqrt(weighted mean(ensemble variance))
    binned skill  = sqrt(weighted mean((ensemble mean - observation)**2))

By default the weights are cos(latitude), so the bins contain approximately
equal area-year weight.  Use --no-area-weighting to reproduce equal-count bins.

For a finite ensemble of M exchangeable members, the ensemble-mean RMSE is
expected to be sqrt((M+1)/M) times the sample standard deviation.  The script
therefore applies this factor to spread by default so that the 1:1 line is the
finite-ensemble reliability reference.  Disable it with
--no-finite-member-correction when comparison with an uncorrected convention is
required.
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
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr


GRAVITY = 9.80665

REGIONS = {
    "global": (-90.0, 90.0),
    "tropics": (-25.0, 25.0),
    "northern_extratropics": (25.0, 90.0),
    "southern_extratropics": (-90.0, -25.0),
}

VARIABLE_ALIASES = {
    "tp": ("tp", "precip", "precipitation", "tprate"),
    "u": ("u", "u_component_of_wind"),
    "v": ("v", "v_component_of_wind"),
    "z": ("z", "geopotential_height", "geopotential"),
    "q": ("q", "specific_humidity"),
    "t": ("t", "temperature"),
}

UNITS = {
    "tp": "mm day-1",
    "u": "m s-1",
    "v": "m s-1",
    "z": "m",
    "q": "kg kg-1",
    "t": "K",
}


@dataclass(frozen=True)
class SystemConfig:
    key: str
    label: str
    member_dim: str
    circulation_dir: str
    precipitation_dir: str
    circulation_pattern: str
    precipitation_pattern: str


SYSTEMS = {
    "NGCM_FF": SystemConfig(
        key="NGCM_FF",
        label="NGCM_FF",
        member_dim="member",
        circulation_dir="seasonal_anomalies_circ/NeuralGCM_forecasts_ECMWFAnom_2.8deg_6h",
        precipitation_dir="seasonal_anomalies_tp/NeuralGCM_forecasts_ECMWFAnom_2.8deg_6h",
        circulation_pattern=(
            "NeuralGCM_ECMWFAnom_2.8deg_ensmembers_ano_init-"
            "{initial_year}-{initial_month}-01_{season}_interpERA5.nc"
        ),
        precipitation_pattern=(
            "NeuralGCM_ECMWFAnom_2.8deg_tp_ensmembers_ano_init-"
            "{initial_year}-{initial_month}-01_{season}_interpGPCP.nc"
        ),
    ),
    "NGCM_PF": SystemConfig(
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
    "SEAS5": SystemConfig(
        key="SEAS5",
        label="SEAS5",
        member_dim="number",
        circulation_dir="seasonal_anomalies_circ/ECMWF_seasonal_forecasts",
        precipitation_dir="seasonal_anomalies_tp/ECMWF_seasonal_forecasts",
        circulation_pattern=(
            "ECMWF_ensmembers_ano_init-{initial_year}-{initial_month}-01_"
            "{season}_interpERA5.nc"
        ),
        precipitation_pattern=(
            "ECMWF_tp_ensmembers_ano_init-{initial_year}-{initial_month}-01_"
            "{season}_interpGPCP.nc"
        ),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seasonal anomaly binned spread-skill analysis"
    )
    self_test = "--self-test" in sys.argv
    parser.add_argument("--system", choices=SYSTEMS, required=not self_test)
    parser.add_argument("--season", choices=("DJF", "JJA"), required=not self_test)
    parser.add_argument(
        "--variable", choices=tuple(VARIABLE_ALIASES), required=not self_test
    )
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        help="Pressure level in hPa; omit for tp",
    )
    parser.add_argument("--start-year", type=int, default=1981)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument(
        "--max-members",
        type=int,
        choices=(25,),
        default=25,
        help="Use the first 25 members in numeric member-ID order",
    )
    parser.add_argument("--n-bins", type=int, default=20)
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
        "--output-root",
        type=Path,
        default=None,
        help=f"Default: {PROJECT_ROOT}/metrics/members25/original/spread_error",
    )
    parser.add_argument(
        "--forecast-template",
        default=None,
        help=(
            "Optional full path template. Available fields: initial_year, "
            "initial_month, season, variable, level"
        ),
    )
    parser.add_argument(
        "--era5-climatology-template",
        default=None,
        help=(
            "Optional full path template; default is "
            "DATA_ROOT/ERA5/monthly/ERA5.{variable}.clim.1991-2020.{season}.nc"
        ),
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        choices=tuple(REGIONS),
        default=list(REGIONS),
    )
    parser.add_argument(
        "--no-area-weighting",
        action="store_true",
        help="Use equal-count bins and unweighted bin statistics",
    )
    parser.add_argument(
        "--no-finite-member-correction",
        action="store_true",
        help="Do not multiply sample spread by sqrt((M+1)/M)",
    )
    parser.add_argument(
        "--strict-grid",
        action="store_true",
        help="Fail instead of interpolating observations if grids differ",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic binner checks and exit",
    )
    return parser.parse_args()


def normalize_names(obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    rename = {}
    for old, new in (
        ("lat", "latitude"),
        ("lon", "longitude"),
        ("valid_time", "time"),
        ("pressure_level", "level"),
        ("isobaricInhPa", "level"),
        ("isobaricInPa", "level"),
    ):
        if old in obj.dims or old in obj.coords:
            if new not in obj.dims and new not in obj.coords:
                rename[old] = new
    if rename:
        obj = obj.rename(rename)

    if "longitude" in obj.coords:
        obj = obj.assign_coords(longitude=(obj.longitude % 360)).sortby("longitude")
    if "latitude" in obj.coords:
        obj = obj.sortby("latitude")
    if "level" in obj.coords and float(obj.level.max()) > 2000:
        obj = obj.assign_coords(level=obj.level / 100.0)
    return obj


def choose_variable(ds: xr.Dataset, variable: str) -> xr.DataArray:
    for name in VARIABLE_ALIASES[variable]:
        if name in ds.data_vars:
            return ds[name].rename(variable)
    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars.values())).rename(variable)
    raise KeyError(
        f"Could not find {variable!r}; variables are {list(ds.data_vars)}"
    )


def select_level(da: xr.DataArray, level: int | None, variable: str) -> xr.DataArray:
    if variable == "tp":
        if level is not None:
            raise ValueError("--level must be omitted for tp")
        return da
    if level is None:
        raise ValueError(f"--level is required for {variable}")
    if "level" not in da.dims:
        raise ValueError(f"{variable} has no level dimension: {da.dims}")
    available = np.asarray(da.level.values, dtype=float)
    if not np.any(np.isclose(available, level, atol=0.1)):
        raise ValueError(f"Level {level} hPa not found; available={available.tolist()}")
    return da.sel(level=available[np.argmin(np.abs(available - level))], drop=True)


def squeeze_nonspatial_singletons(
    da: xr.DataArray, keep: Iterable[str]
) -> xr.DataArray:
    keep = set(keep)
    for dim in list(da.dims):
        if dim not in keep:
            if da.sizes[dim] != 1:
                raise ValueError(
                    f"Unexpected non-singleton dimension {dim}={da.sizes[dim]} in {da.dims}"
                )
            da = da.isel({dim: 0}, drop=True)
    return da


def initial_month(season: str) -> str:
    return "11" if season == "DJF" else "05"


def season_months(initial_year: int, season: str) -> tuple[tuple[int, int], ...]:
    if season == "DJF":
        return ((initial_year, 12), (initial_year + 1, 1), (initial_year + 1, 2))
    return ((initial_year, 6), (initial_year, 7), (initial_year, 8))


def forecast_path(args: argparse.Namespace, year: int) -> Path:
    config = SYSTEMS[args.system]
    fields = dict(
        initial_year=year,
        initial_month=initial_month(args.season),
        season=args.season,
        variable=args.variable,
        level=args.level if args.level is not None else "surface",
    )
    if args.forecast_template:
        return Path(args.forecast_template.format(**fields))
    if args.variable == "tp":
        directory = args.forecasts_root / config.precipitation_dir
        pattern = config.precipitation_pattern
    else:
        directory = args.forecasts_root / config.circulation_dir
        pattern = config.circulation_pattern
    return directory / pattern.format(**fields)


def load_forecast(args: argparse.Namespace, year: int) -> tuple[xr.DataArray, int]:
    path = forecast_path(args, year)
    if not path.exists():
        raise FileNotFoundError(f"Forecast file not found: {path}")
    with xr.open_dataset(path) as ds:
        ds = normalize_names(ds)
        da = choose_variable(ds, args.variable)
        da = select_level(da, args.level, args.variable)

        member_dim = SYSTEMS[args.system].member_dim
        if member_dim not in da.dims:
            alternate = "number" if member_dim == "member" else "member"
            if alternate in da.dims:
                member_dim = alternate
            else:
                raise ValueError(f"No ensemble dimension in {path}: {da.dims}")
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
        n_members = da.sizes["member"]
        if n_members < 2:
            raise ValueError(f"At least 2 members are required; found {n_members} in {path}")
        if args.max_members > 0 and n_members < args.max_members:
            raise ValueError(
                f"Requested {args.max_members} members but only {n_members} exist in {path}"
            )

        da = squeeze_nonspatial_singletons(
            da, keep=("member", "latitude", "longitude")
        )
        da = da.transpose("member", "latitude", "longitude").load()
    return da, n_members


def era5_climatology_path(args: argparse.Namespace) -> Path:
    fields = dict(variable=args.variable, season=args.season, level=args.level)
    if args.era5_climatology_template:
        return Path(args.era5_climatology_template.format(**fields))
    return (
        args.data_root
        / "ERA5/monthly"
        / f"ERA5.{args.variable}.clim.1991-2020.{args.season}.nc"
    )


def load_era5_climatology(args: argparse.Namespace) -> xr.DataArray:
    path = era5_climatology_path(args)
    if not path.exists():
        raise FileNotFoundError(f"ERA5 climatology not found: {path}")
    with xr.open_dataset(path) as ds:
        ds = normalize_names(ds)
        da = choose_variable(ds, args.variable)
        da = select_level(da, args.level, args.variable)
        for dim in list(da.dims):
            if dim not in ("latitude", "longitude"):
                da = da.mean(dim)
        if args.variable == "z":
            da = da / GRAVITY
        da = da.transpose("latitude", "longitude").load()
    return da


def open_era5_year(args: argparse.Namespace, year: int) -> xr.DataArray:
    path = (
        args.data_root
        / "ERA5/monthly"
        / args.variable
        / f"ERA5.{args.variable}.{year}.mon.nc"
    )
    if not path.exists():
        raise FileNotFoundError(f"ERA5 monthly file not found: {path}")
    with xr.open_dataset(path) as ds:
        ds = normalize_names(ds)
        da = choose_variable(ds, args.variable)
        da = select_level(da, args.level, args.variable)
        for dim in list(da.dims):
            if dim not in ("time", "latitude", "longitude"):
                if da.sizes[dim] != 1:
                    raise ValueError(f"Unexpected ERA5 dimension {dim}={da.sizes[dim]}")
                da = da.isel({dim: 0}, drop=True)
        da = da.transpose("time", "latitude", "longitude").load()
    return da


def load_era5_anomaly(
    args: argparse.Namespace, year: int, climatology: xr.DataArray
) -> xr.DataArray:
    pieces = []
    for source_year in sorted({y for y, _ in season_months(year, args.season)}):
        pieces.append(open_era5_year(args, source_year))
    monthly = xr.concat(pieces, dim="time").sortby("time")
    wanted = season_months(year, args.season)
    mask = xr.zeros_like(monthly.time, dtype=bool)
    for y, m in wanted:
        mask = mask | ((monthly.time.dt.year == y) & (monthly.time.dt.month == m))
    selected = monthly.where(mask, drop=True)
    if selected.sizes.get("time", 0) != 3:
        found = [str(v) for v in selected.time.values]
        raise ValueError(f"Expected 3 ERA5 months for {year} {args.season}; found {found}")
    seasonal_mean = selected.mean("time")
    if args.variable == "z":
        seasonal_mean = seasonal_mean / GRAVITY
    return (seasonal_mean - climatology).rename(args.variable)


def load_gpcp_monthly(args: argparse.Namespace) -> xr.DataArray:
    path = args.data_root / "GPCP/precip.mon.mean.nc"
    if not path.exists():
        raise FileNotFoundError(f"GPCP file not found: {path}")
    with xr.open_dataset(path) as ds:
        ds = normalize_names(ds)
        da = choose_variable(ds, "tp").load()
    return da.transpose("time", "latitude", "longitude")


def seasonal_gpcp_mean(monthly: xr.DataArray, year: int, season: str) -> xr.DataArray:
    wanted = season_months(year, season)
    mask = xr.zeros_like(monthly.time, dtype=bool)
    for y, m in wanted:
        mask = mask | ((monthly.time.dt.year == y) & (monthly.time.dt.month == m))
    selected = monthly.where(mask, drop=True)
    if selected.sizes.get("time", 0) != 3:
        found = [str(v) for v in selected.time.values]
        raise ValueError(f"Expected 3 GPCP months for {year} {season}; found {found}")
    days = selected.time.dt.days_in_month.astype(float)
    return (selected * days).sum("time") / days.sum("time")


def gpcp_climatology(monthly: xr.DataArray, season: str) -> xr.DataArray:
    seasons = [seasonal_gpcp_mean(monthly, y, season) for y in range(1991, 2021)]
    return xr.concat(seasons, dim="clim_year").mean("clim_year")


def align_observation(
    forecast: xr.DataArray, observation: xr.DataArray, strict: bool
) -> xr.DataArray:
    forecast = normalize_names(forecast)
    observation = normalize_names(observation)
    same_shape = (
        forecast.sizes["latitude"] == observation.sizes["latitude"]
        and forecast.sizes["longitude"] == observation.sizes["longitude"]
    )
    same_coords = same_shape and np.allclose(
        forecast.latitude.values, observation.latitude.values, atol=1e-6
    ) and np.allclose(
        forecast.longitude.values, observation.longitude.values, atol=1e-6
    )
    if same_coords:
        return observation.assign_coords(
            latitude=forecast.latitude, longitude=forecast.longitude
        )
    if strict:
        raise ValueError(
            "Forecast and observation grids differ; rerun without --strict-grid "
            "to interpolate the observation"
        )
    return observation.interp(
        latitude=forecast.latitude,
        longitude=forecast.longitude,
        method="linear",
    )


def weighted_binned_statistics(
    spread: np.ndarray,
    raw_spread: np.ndarray,
    squared_error: np.ndarray,
    weights: np.ndarray,
    n_bins: int,
) -> dict[str, np.ndarray | float]:
    spread = np.asarray(spread, dtype=float).ravel()
    raw_spread = np.asarray(raw_spread, dtype=float).ravel()
    squared_error = np.asarray(squared_error, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    valid = (
        np.isfinite(spread)
        & np.isfinite(raw_spread)
        & np.isfinite(squared_error)
        & np.isfinite(weights)
        & (weights > 0)
    )
    spread = spread[valid]
    raw_spread = raw_spread[valid]
    squared_error = squared_error[valid]
    weights = weights[valid]
    if spread.size < n_bins:
        raise ValueError(f"Only {spread.size} samples are available for {n_bins} bins")

    order = np.argsort(spread, kind="mergesort")
    spread = spread[order]
    raw_spread = raw_spread[order]
    squared_error = squared_error[order]
    weights = weights[order]

    cumulative_centers = np.cumsum(weights) - 0.5 * weights
    bin_id = np.floor(n_bins * cumulative_centers / weights.sum()).astype(int)
    bin_id = np.clip(bin_id, 0, n_bins - 1)

    result = {
        "spread": np.full(n_bins, np.nan),
        "spread_uncorrected": np.full(n_bins, np.nan),
        "mean_spread": np.full(n_bins, np.nan),
        "rmse": np.full(n_bins, np.nan),
        "mean_absolute_error": np.full(n_bins, np.nan),
        "sample_count": np.zeros(n_bins, dtype=np.int64),
        "weight_sum": np.zeros(n_bins, dtype=float),
    }
    for b in range(n_bins):
        use = bin_id == b
        if not np.any(use):
            continue
        w = weights[use]
        result["sample_count"][b] = int(use.sum())
        result["weight_sum"][b] = float(w.sum())
        result["spread"][b] = math.sqrt(np.average(spread[use] ** 2, weights=w))
        result["spread_uncorrected"][b] = math.sqrt(
            np.average(raw_spread[use] ** 2, weights=w)
        )
        result["mean_spread"][b] = np.average(spread[use], weights=w)
        result["rmse"][b] = math.sqrt(np.average(squared_error[use], weights=w))
        result["mean_absolute_error"][b] = np.average(
            np.sqrt(squared_error[use]), weights=w
        )

    overall_spread = math.sqrt(np.average(spread**2, weights=weights))
    overall_rmse = math.sqrt(np.average(squared_error, weights=weights))
    result["overall_spread"] = overall_spread
    result["overall_rmse"] = overall_rmse
    result["spread_skill_ratio"] = overall_spread / overall_rmse

    good = np.isfinite(result["spread"]) & np.isfinite(result["rmse"])
    x = result["spread"][good]
    y = result["rmse"][good]
    w = result["weight_sum"][good]
    result["slope_through_origin"] = float(np.sum(w * x * y) / np.sum(w * x * x))
    result["mean_abs_curve_departure"] = float(
        np.average(np.abs(y - x), weights=w)
    )
    return result


def target_tag(variable: str, level: int | None) -> str:
    return "tp" if variable == "tp" else f"{variable}{level}"


def output_path(args: argparse.Namespace) -> Path:
    root = args.output_root or (
        Path(f"{PROJECT_ROOT}/metrics/members25/original/spread_error")
    )
    return (
        root
        / args.season
        / target_tag(args.variable, args.level)
        / (
            f"binned_spread_skill_{args.system}_{target_tag(args.variable, args.level)}_"
            f"{args.season}_{args.start_year}-{args.end_year}.nc"
        )
    )


def compute(args: argparse.Namespace) -> xr.Dataset:
    years = np.arange(args.start_year, args.end_year + 1, dtype=int)
    if args.start_year > args.end_year:
        raise ValueError("--start-year must not exceed --end-year")
    if args.n_bins < 2:
        raise ValueError("--n-bins must be at least 2")

    if args.variable == "tp":
        gpcp = load_gpcp_monthly(args)
        obs_clim = gpcp_climatology(gpcp, args.season)
    else:
        gpcp = None
        obs_clim = load_era5_climatology(args)

    pools = {
        region: {"spread": [], "raw_spread": [], "squared_error": [], "weight": []}
        for region in args.regions
    }
    member_counts = []
    source_files = []

    for year in years:
        print(f"[{args.system} {args.season} {target_tag(args.variable, args.level)}] {year}")
        forecast, n_members = load_forecast(args, int(year))
        member_counts.append(n_members)
        source_files.append(str(forecast_path(args, int(year))))

        if args.variable == "tp":
            observation = seasonal_gpcp_mean(gpcp, int(year), args.season) - obs_clim
        else:
            observation = load_era5_anomaly(args, int(year), obs_clim)
        observation = align_observation(
            forecast.isel(member=0, drop=True), observation, args.strict_grid
        )

        ensemble_mean = forecast.mean("member")
        raw_spread = forecast.std("member", ddof=1)
        correction = (
            math.sqrt((n_members + 1.0) / n_members)
            if not args.no_finite_member_correction
            else 1.0
        )
        spread = raw_spread * correction
        squared_error = (ensemble_mean - observation) ** 2

        for region, (lat_min, lat_max) in REGIONS.items():
            if region not in pools:
                continue
            lat_mask = (spread.latitude >= lat_min) & (spread.latitude <= lat_max)
            sp = spread.where(lat_mask, drop=True)
            rsp = raw_spread.where(lat_mask, drop=True)
            se = squared_error.where(lat_mask, drop=True)
            lat_weight = np.cos(np.deg2rad(sp.latitude.values))
            w2d = np.broadcast_to(lat_weight[:, None], sp.shape)
            if args.no_area_weighting:
                w2d = np.ones_like(w2d, dtype=float)
            pools[region]["spread"].append(sp.values.ravel())
            pools[region]["raw_spread"].append(rsp.values.ravel())
            pools[region]["squared_error"].append(se.values.ravel())
            pools[region]["weight"].append(w2d.ravel())

        forecast.close()

    region_results = {}
    for region, pool in pools.items():
        region_results[region] = weighted_binned_statistics(
            np.concatenate(pool["spread"]),
            np.concatenate(pool["raw_spread"]),
            np.concatenate(pool["squared_error"]),
            np.concatenate(pool["weight"]),
            args.n_bins,
        )

    regions = list(pools)
    bins = np.arange(1, args.n_bins + 1)
    data_vars = {}
    per_bin_names = (
        "spread",
        "spread_uncorrected",
        "mean_spread",
        "rmse",
        "mean_absolute_error",
        "sample_count",
        "weight_sum",
    )
    scalar_names = (
        "overall_spread",
        "overall_rmse",
        "spread_skill_ratio",
        "slope_through_origin",
        "mean_abs_curve_departure",
    )
    for name in per_bin_names:
        data_vars[name] = (
            ("region", "bin"),
            np.stack([region_results[r][name] for r in regions]),
        )
    for name in scalar_names:
        data_vars[name] = (
            ("region",),
            np.asarray([region_results[r][name] for r in regions]),
        )
    data_vars["member_count"] = (("year",), np.asarray(member_counts, dtype=np.int16))

    ds = xr.Dataset(
        data_vars,
        coords={"region": regions, "bin": bins, "year": years},
        attrs={
            "title": "Binned spread-skill relationship for seasonal-mean anomalies",
            "system": args.system,
            "variable": args.variable,
            "level_hpa": args.level if args.level is not None else "none",
            "season": args.season,
            "year_definition": (
                "initial year; DJF uses December of year and January-February of year+1"
            ),
            "climatology_period": "1991-2020 initial years",
            "n_bins": args.n_bins,
            "max_members": args.max_members,
            "area_weighted": str(not args.no_area_weighting).lower(),
            "binning": (
                "equal area-year weight quantiles sorted by spread"
                if not args.no_area_weighting
                else "equal-count quantiles sorted by spread"
            ),
            "binned_spread_definition": "sqrt(weighted mean(ensemble variance))",
            "binned_skill_definition": (
                "sqrt(weighted mean squared error of ensemble mean)"
            ),
            "ensemble_std_ddof": 1,
            "finite_member_correction": str(
                not args.no_finite_member_correction
            ).lower(),
            "finite_member_correction_definition": "sqrt((M+1)/M)",
            "z_unit_handling": (
                "Forecast anomaly is already geopotential height; ERA5 raw and "
                "climatology are divided by g=9.80665"
                if args.variable == "z"
                else "not applicable"
            ),
            "source_files": json.dumps(source_files),
        },
    )
    unit = UNITS[args.variable]
    for name in (
        "spread",
        "spread_uncorrected",
        "mean_spread",
        "rmse",
        "mean_absolute_error",
        "overall_spread",
        "overall_rmse",
        "mean_abs_curve_departure",
    ):
        ds[name].attrs["units"] = unit
    ds["spread_skill_ratio"].attrs["interpretation"] = (
        "<1 underdispersive; >1 overdispersive; 1 calibrated"
    )
    ds["slope_through_origin"].attrs["interpretation"] = (
        ">1 underdispersive; <1 overdispersive; 1 calibrated"
    )
    ds["sample_count"].attrs["long_name"] = "unweighted valid sample count"
    ds["weight_sum"].attrs["long_name"] = "sum of bin weights"
    return ds


def run_self_test() -> None:
    spread = np.array([1.0, 2.0, 3.0, 4.0])
    squared_error = spread**2
    result = weighted_binned_statistics(
        spread, spread, squared_error, np.ones(4), n_bins=2
    )
    expected = np.sqrt(np.array([2.5, 12.5]))
    np.testing.assert_allclose(result["spread"], expected)
    np.testing.assert_allclose(result["rmse"], expected)
    np.testing.assert_allclose(result["spread_skill_ratio"], 1.0)
    assert season_months(1981, "DJF") == ((1981, 12), (1982, 1), (1982, 2))
    assert season_months(1981, "JJA") == ((1981, 6), (1981, 7), (1981, 8))
    print("Synthetic self-test passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    out = output_path(args)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = compute(args)
    ds.to_netcdf(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
