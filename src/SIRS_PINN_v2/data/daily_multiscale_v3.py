"""Versioned Hong Kong daily-environment / weekly-outcome preprocessing.

Weekly influenza observations remain weekly. Daily exposures are retained in a
28-day window from ``outcome_end - 34`` through ``outcome_end - 7`` inclusive;
this module never creates daily incidence or changes the RK4 time step.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping, Sequence
import uuid

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


PIPELINE_VERSION = "daily_multiscale_v3"
SCHEMA_VERSION = 3
DATE_COLUMN = "Date"
OUTCOME_COLUMN = "outcome_end"
LOOKBACK_DAYS = 28
BIOLOGICAL_LAG_WEEKS = 1
WINDOW_START_OFFSET_DAYS = 34
WINDOW_END_OFFSET_DAYS = 7
DEFAULT_MAX_GAP_DAYS = 3
TARGET_SMOOTHING_SIGMA = 1.0
FORMAL_TARGET_ROLE = "formal_raw_weekly_incidence"
SMOOTHED_TARGET_ROLE = "visualization_only_two_sided_gaussian"
POLICY_EXCLUSION_START = "2020-01-04"
POLICY_EXCLUSION_END = "2022-12-31"

RAW_VARIABLES = ("Temp", "RH", "SO2", "NO2", "RSP", "O3", "UV_Index")
DAILY_VARIABLES = ("Temp", "RH", "AH", "SO2", "NO2", "RSP", "O3", "UV_Index")
MODEL_VARIABLES = ("Temp", "AH", "SO2", "NO2", "RSP", "O3", "UV_Index")
MODEL_FEATURE_PRESET: Mapping[str, tuple[str, ...]] = {
    "Temp": ("mean", "min", "range"),
    "AH": ("mean", "min", "range"),
    "SO2": ("mean", "max"),
    "NO2": ("mean", "max"),
    "RSP": ("mean", "max"),
    "O3": ("mean", "max"),
    "UV_Index": ("mean", "max"),
}
MODEL_FEATURE_NAMES = tuple(
    f"{variable}_{statistic}"
    for variable, statistics in MODEL_FEATURE_PRESET.items()
    for statistic in statistics
)
LAG_WEEK_NUMBERS_CHRONOLOGICAL = (4, 3, 2, 1)
STRAINS = ("H1", "H3", "B")
INCIDENCE_PER_1000_COLUMNS = tuple(
    f"Incidence_{strain}_per_1000_raw" for strain in STRAINS
)
INCIDENCE_PROPORTION_RAW_COLUMNS = tuple(
    f"Incidence_{strain}_proportion_raw" for strain in STRAINS
)
# The formal target is the unsmoothed weekly population proportion.  The
# two-sided Gaussian series remains available only under its explicit name for
# retrospective visualization or explicitly labelled sensitivity analyses.
INCIDENCE_TARGET_COLUMNS = INCIDENCE_PROPORTION_RAW_COLUMNS
INCIDENCE_SMOOTHED_COLUMNS = tuple(
    f"Incidence_{strain}_proportion_smoothed_sigma1" for strain in STRAINS
)
INCIDENCE_ALIAS_COLUMNS = tuple(f"Incidence_{strain}" for strain in STRAINS)
FORMAL_TARGET_ARRAY = "incidence_proportion_raw"
SMOOTHED_SENSITIVITY_ARRAY = "incidence_proportion_smoothed_sigma1"
SMOOTHED_ALLOWED_USES = (
    "retrospective_visualization",
    "explicitly_labeled_sensitivity_analysis",
)
SMOOTHED_FORBIDDEN_USES = (
    "training",
    "early_stopping",
    "checkpoint_selection",
    "rho_fitting",
    "primary_metrics",
)
ARTIFACT_FILENAMES = {
    "daily_csv": f"daily_environment_{PIPELINE_VERSION}.csv",
    "weekly_csv": f"weekly_environment_{PIPELINE_VERSION}.csv",
    "windows_npz": f"exposure_windows_{PIPELINE_VERSION}.npz",
    "dataset_manifest_json": f"dataset_manifest_{PIPELINE_VERSION}.json",
    "qc_summary_json": f"qc_summary_{PIPELINE_VERSION}.json",
    "sha256_manifest_json": f"sha256_manifest_{PIPELINE_VERSION}.json",
}


class DailyMultiscaleError(ValueError):
    """Raised when the preprocessing contract is violated."""


@dataclass(frozen=True)
class SourceBlock:
    """One source-file coverage block for one variable."""

    variable: str
    frame: pd.DataFrame
    source_id: str
    source_path: str | None = None


@dataclass
class DailyMultiscaleResult:
    daily: pd.DataFrame
    weekly: pd.DataFrame
    arrays: dict[str, np.ndarray]
    source_metadata: list[dict[str, Any]]
    parameters: dict[str, Any]


def calculate_absolute_humidity(
    temperature_c: Sequence[float] | np.ndarray | pd.Series,
    relative_humidity_percent: Sequence[float] | np.ndarray | pd.Series,
) -> np.ndarray:
    """Buck-style absolute humidity in g/m^3; invalid inputs remain NaN."""

    temperature = np.asarray(temperature_c, dtype=np.float64)
    humidity = np.asarray(relative_humidity_percent, dtype=np.float64)
    temperature, humidity = np.broadcast_arrays(temperature, humidity)
    valid = (
        np.isfinite(temperature)
        & np.isfinite(humidity)
        & (humidity >= 0.0)
        & (humidity <= 100.0)
        & (temperature > -273.15)
    )
    result = np.full(temperature.shape, np.nan, dtype=np.float64)
    saturation = 6.112 * np.exp(
        17.67 * temperature[valid] / (temperature[valid] + 243.5)
    )
    result[valid] = (
        216.7 * saturation * (humidity[valid] / 100.0) / (temperature[valid] + 273.15)
    )
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _write_strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(
            _json_safe(dict(payload)),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _parse_hko_daily_value(path: Path, variable: str) -> pd.DataFrame:
    frame = pd.read_csv(path, skiprows=2, encoding="utf-8-sig")
    if frame.shape[1] < 4:
        raise DailyMultiscaleError(f"HKO file has fewer than four columns: {path}")
    columns = list(frame.columns)
    dates = pd.to_datetime(
        {
            "year": pd.to_numeric(frame[columns[0]], errors="coerce"),
            "month": pd.to_numeric(frame[columns[1]], errors="coerce"),
            "day": pd.to_numeric(frame[columns[2]], errors="coerce"),
        },
        errors="coerce",
    )
    values = pd.to_numeric(frame[columns[3]].astype(str).str.strip(), errors="coerce")
    parsed = pd.DataFrame({DATE_COLUMN: dates, variable: values}).dropna(subset=[DATE_COLUMN])
    return parsed.groupby(DATE_COLUMN, as_index=False)[variable].mean().sort_values(DATE_COLUMN)


def _parse_air_daily(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        skiprows=11,
        encoding="utf-8-sig",
        na_values=["N.A.", "N.A", "NA", ""],
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    date_column = next((name for name in ("日期", "Date", "date") if name in frame), None)
    if date_column is None:
        raise DailyMultiscaleError(f"Cannot find date column in air file: {path}")
    parsed = pd.DataFrame(
        {DATE_COLUMN: pd.to_datetime(frame[date_column], format="%d-%m-%Y", errors="coerce")}
    )
    for variable in ("SO2", "NO2", "RSP", "O3"):
        if variable not in frame:
            raise DailyMultiscaleError(f"Missing {variable} in air file: {path}")
        parsed[variable] = pd.to_numeric(frame[variable], errors="coerce")
    parsed = parsed.dropna(subset=[DATE_COLUMN])
    return parsed.groupby(DATE_COLUMN, as_index=False)[["SO2", "NO2", "RSP", "O3"]].mean()


def _normalise_source_frame(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    if DATE_COLUMN not in frame or variable not in frame:
        raise DailyMultiscaleError(f"Source for {variable} needs Date and {variable} columns.")
    result = frame[[DATE_COLUMN, variable]].copy()
    result[DATE_COLUMN] = pd.to_datetime(result[DATE_COLUMN], errors="coerce").dt.normalize()
    result[variable] = pd.to_numeric(result[variable], errors="coerce")
    result = result.dropna(subset=[DATE_COLUMN])
    if result.empty:
        raise DailyMultiscaleError(f"Source for {variable} has no valid dates.")
    return result.groupby(DATE_COLUMN, as_index=False)[variable].mean().sort_values(DATE_COLUMN)


def _validate_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Validate weekly geometry and construct the frozen v3 target contract."""

    required = {"period_start", OUTCOME_COLUMN, "segment_id", "segment_role"}
    missing = required.difference(outcomes.columns)
    if missing:
        raise DailyMultiscaleError(f"Outcome weeks missing columns: {sorted(missing)}")
    frame = outcomes.copy()
    frame["period_start"] = pd.to_datetime(
        frame["period_start"], errors="coerce"
    ).dt.normalize()
    frame[OUTCOME_COLUMN] = pd.to_datetime(
        frame[OUTCOME_COLUMN], errors="coerce"
    ).dt.normalize()
    if frame[["period_start", OUTCOME_COLUMN]].isna().any().any():
        raise DailyMultiscaleError("Outcome weeks contain invalid dates.")
    expected_start = frame[OUTCOME_COLUMN] - pd.Timedelta(days=6)
    if not frame["period_start"].eq(expected_start).all():
        raise DailyMultiscaleError(
            "period_start must equal outcome_end - 6 days for every observation."
        )
    if not frame[OUTCOME_COLUMN].dt.weekday.eq(5).all():
        raise DailyMultiscaleError("All outcome weeks must end on Saturday.")
    if frame.duplicated(OUTCOME_COLUMN).any():
        raise DailyMultiscaleError("Outcome dates may not span multiple policy segments.")

    frame["segment_id"] = frame["segment_id"].astype(str)
    frame["segment_role"] = frame["segment_role"].astype(str)
    if not frame["segment_role"].isin({"train", "excluded", "validation"}).all():
        raise DailyMultiscaleError("segment_role must be train, excluded, or validation.")
    if "trajectory_id" not in frame:
        frame["trajectory_id"] = np.where(
            frame["segment_role"].eq("excluded"), None, frame["segment_id"]
        )
    active_missing_trajectory = (
        ~frame["segment_role"].eq("excluded") & frame["trajectory_id"].isna()
    )
    if active_missing_trajectory.any():
        raise DailyMultiscaleError("Train/validation outcomes require a trajectory_id.")

    frame = frame.sort_values(OUTCOME_COLUMN).reset_index(drop=True)
    segment_intervals: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for segment_id, segment in frame.groupby("segment_id", sort=False):
        if (
            segment["segment_role"].nunique() != 1
            or segment["trajectory_id"].nunique(dropna=False) != 1
        ):
            raise DailyMultiscaleError(f"Inconsistent metadata in segment {segment_id}.")
        segment = segment.sort_values(OUTCOME_COLUMN)
        if len(segment) > 1 and not segment[OUTCOME_COLUMN].diff().iloc[1:].dt.days.eq(7).all():
            raise DailyMultiscaleError(
                f"Segment {segment_id} must contain strictly consecutive 7-day outcome weeks."
            )
        segment_intervals.append(
            (
                pd.Timestamp(segment["period_start"].min()),
                pd.Timestamp(segment[OUTCOME_COLUMN].max()),
                str(segment_id),
            )
        )

    for trajectory_id, trajectory in frame.dropna(subset=["trajectory_id"]).groupby(
        "trajectory_id", sort=False
    ):
        trajectory = trajectory.sort_values(OUTCOME_COLUMN)
        if len(trajectory) > 1 and not trajectory[OUTCOME_COLUMN].diff().iloc[1:].dt.days.eq(7).all():
            raise DailyMultiscaleError(
                f"Trajectory {trajectory_id} must contain strictly consecutive 7-day outcome weeks."
            )

    segment_intervals.sort(key=lambda item: item[0])
    for previous, current in zip(segment_intervals, segment_intervals[1:]):
        if current[0] <= previous[1]:
            raise DailyMultiscaleError(
                "Outcome segments must not overlap: "
                f"{previous[2]} [{previous[0].date()}, {previous[1].date()}] and "
                f"{current[2]} [{current[0].date()}, {current[1].date()}]."
            )

    core = ("ILI_PMP", "H1_proportion", "H3_proportion", "B_proportion")
    if set(core).issubset(frame.columns):
        for column in core:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame.loc[:, core].isna().any().any():
            raise DailyMultiscaleError("Core influenza outcome columns contain missing values.")
        if (frame["ILI_PMP"] < 0.0).any():
            raise DailyMultiscaleError("ILI_PMP may not be negative.")
        for strain in STRAINS:
            proportion = frame[f"{strain}_proportion"]
            if ((proportion < 0.0) | (proportion > 1.0)).any():
                raise DailyMultiscaleError(
                    f"{strain}_proportion must lie within [0, 1]."
                )
            per_1000 = f"Incidence_{strain}_per_1000_raw"
            raw_proportion = f"Incidence_{strain}_proportion_raw"
            frame[per_1000] = frame["ILI_PMP"] * proportion
            frame[raw_proportion] = frame[per_1000] / 1000.0
    else:
        missing_targets = set(INCIDENCE_PROPORTION_RAW_COLUMNS).difference(frame.columns)
        if missing_targets:
            raise DailyMultiscaleError(
                "Outcomes need either ILI_PMP/strain proportions or explicit raw "
                f"proportion targets; missing {sorted(missing_targets)}."
            )

    # This intentionally two-sided series is a retrospective/sensitivity
    # artifact only.  Keeping it segment-local prevents cross-COVID support, but
    # it still uses future neighbouring weeks and is therefore forbidden as a
    # rolling-origin training, selection, rho-fitting, or primary-metric target.
    for target in INCIDENCE_SMOOTHED_COLUMNS:
        frame[target] = np.nan
    for _, segment_index in frame.groupby("segment_id", sort=False).groups.items():
        ordered_index = frame.loc[segment_index].sort_values(OUTCOME_COLUMN).index
        for strain in STRAINS:
            raw_column = f"Incidence_{strain}_proportion_raw"
            target_column = f"Incidence_{strain}_proportion_smoothed_sigma1"
            raw = pd.to_numeric(frame.loc[ordered_index, raw_column], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if not np.isfinite(raw).all():
                raise DailyMultiscaleError(f"Non-finite values in {raw_column}.")
            frame.loc[ordered_index, target_column] = np.clip(
                gaussian_filter1d(raw, sigma=TARGET_SMOOTHING_SIGMA), 0.0, None
            )

    # Unqualified compatibility names resolve to the formal raw target.  The
    # smoothed artifact is accessible only through its explicit, labelled name.
    for strain in STRAINS:
        frame[f"Incidence_{strain}"] = frame[f"Incidence_{strain}_proportion_raw"]
    return frame.sort_values(OUTCOME_COLUMN).reset_index(drop=True)

def load_hong_kong_outcomes(raw_root: str | Path) -> pd.DataFrame:
    """Load all weekly influenza observations and annotate the three frozen periods."""

    raw_root = Path(raw_root)
    path = raw_root / "02_Raw_Influenza" / "flu_flux_data_raw.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {
        "From",
        "To",
        "ILI_PMP",
        "H1_proportion",
        "H3_proportion",
        "B_proportion",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise DailyMultiscaleError(f"Influenza file missing columns: {sorted(missing)}")
    frame["period_start"] = pd.to_datetime(frame["From"], dayfirst=True, errors="coerce")
    frame[OUTCOME_COLUMN] = pd.to_datetime(frame["To"], dayfirst=True, errors="coerce")
    if frame[["period_start", OUTCOME_COLUMN]].isna().any().any():
        raise DailyMultiscaleError("Influenza file contains invalid From/To dates.")
    if not (frame[OUTCOME_COLUMN] - frame["period_start"]).dt.days.eq(6).all():
        raise DailyMultiscaleError("Influenza observations must cover seven-day weeks.")

    year = frame[OUTCOME_COLUMN].dt.year
    frame["segment_id"] = np.select(
        [year.between(2014, 2019), year.between(2020, 2022), year.between(2023, 2025)],
        ["hk_2014_2019", "covid_policy_2020_2022", "hk_2023_2025"],
        default="unassigned",
    )
    frame["segment_role"] = np.select(
        [year.between(2014, 2019), year.between(2020, 2022), year.between(2023, 2025)],
        ["train", "excluded", "validation"],
        default="unassigned",
    )
    if frame["segment_id"].eq("unassigned").any():
        bad = frame.loc[frame["segment_id"].eq("unassigned"), OUTCOME_COLUMN]
        raise DailyMultiscaleError(f"Unassigned influenza dates: {bad.astype(str).tolist()[:5]}")
    frame["trajectory_id"] = np.select(
        [frame["segment_role"].eq("train"), frame["segment_role"].eq("validation")],
        ["hk_trajectory_2014_2019", "hk_trajectory_2023_2025"],
        default=None,
    )
    frame["policy_excluded"] = frame["segment_role"].eq("excluded")
    frame["exclusion_reason"] = np.where(
        frame["policy_excluded"], "COVID-19 policy-intervention period", ""
    )
    for column in ("ILI_PMP", "H1_proportion", "H3_proportion", "B_proportion"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["ILI_PMP", "H1_proportion", "H3_proportion", "B_proportion"]].isna().any().any():
        raise DailyMultiscaleError("Core influenza outcome columns contain missing values.")
    return _validate_outcomes(frame)


def _influenza_source_metadata(
    raw_root: str | Path, outcomes: pd.DataFrame
) -> dict[str, Any]:
    """Return outcome-file provenance, including the complete target transform."""

    path = Path(raw_root) / "02_Raw_Influenza" / "flu_flux_data_raw.csv"
    raw = pd.read_csv(path, encoding="utf-8-sig")
    core_columns = [
        "From",
        "To",
        "ILI_PMP",
        "H1_proportion",
        "H3_proportion",
        "B_proportion",
    ]
    return {
        "source_type": "influenza_outcomes",
        "source_id": "hong_kong_weekly_influenza",
        "source_path": str(path.resolve()),
        "source_sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "row_count": int(len(raw)),
        "first_period_start": pd.to_datetime(outcomes["period_start"]).min(),
        "last_outcome_end": pd.to_datetime(outcomes[OUTCOME_COLUMN]).max(),
        "core_columns": core_columns,
        "missing_counts": {
            column: int(raw[column].isna().sum()) for column in core_columns
        },
        "target_transform": {
            "per_1000_raw": "ILI_PMP * strain_proportion",
            "proportion_raw": "per_1000_raw / 1000.0",
            "formal_training_target": "proportion_raw",
            "formal_training_target_transform": "none",
            "smoothed_artifact_status": (
                "retrospective visualization or explicitly labeled sensitivity only"
            ),
            "smoothing": {
                "method": "scipy.ndimage.gaussian_filter1d",
                "sigma_weeks": TARGET_SMOOTHING_SIGMA,
                "boundary_mode": "reflect (SciPy default)",
                "grouping": "independent within each segment/trajectory; never across COVID",
                "temporal_support": "two-sided; includes future neighbouring weeks",
                "post_transform": "clip lower bound at zero",
            },
        },
    }


def load_hong_kong_source_blocks(raw_root: str | Path) -> tuple[list[SourceBlock], list[dict[str, Any]]]:
    """Load daily meteorology files without aggregating or boundary filling."""

    root = Path(raw_root) / "01_Raw_Meteorology"
    paths = {
        "Temp": root / "CLMTEMP_HKO_.csv",
        "RH": root / "daily_HKO_RH_ALL.csv",
        "UV_Index": root / "daily_KP_UV_ALL.csv",
        "air_train": root / "2014_2019air_daily.csv",
        "air_validation": root / "2023-2025air_daily.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing raw meteorology files: " + ", ".join(missing))

    blocks: list[SourceBlock] = []
    metadata: list[dict[str, Any]] = []

    def add(variable: str, frame: pd.DataFrame, source_id: str, path: Path) -> None:
        normalized = _normalise_source_frame(frame, variable)
        blocks.append(
            SourceBlock(
                variable=variable,
                frame=normalized,
                source_id=source_id,
                source_path=str(path.resolve()),
            )
        )
        metadata.append(
            {
                "variable": variable,
                "source_id": source_id,
                "source_path": str(path.resolve()),
                "source_sha256": _sha256(path),
                "first_date_row": normalized[DATE_COLUMN].min(),
                "last_date_row": normalized[DATE_COLUMN].max(),
                "first_valid_observation": normalized.loc[
                    normalized[variable].notna(), DATE_COLUMN
                ].min(),
                "last_valid_observation": normalized.loc[
                    normalized[variable].notna(), DATE_COLUMN
                ].max(),
                "row_count": len(normalized),
                "observed_count": int(normalized[variable].notna().sum()),
                "missing_count": int(normalized[variable].isna().sum()),
                "size_bytes": path.stat().st_size,
            }
        )

    add("Temp", _parse_hko_daily_value(paths["Temp"], "Temp"), "hko_temperature", paths["Temp"])
    add("RH", _parse_hko_daily_value(paths["RH"], "RH"), "hko_relative_humidity", paths["RH"])
    add("UV_Index", _parse_hko_daily_value(paths["UV_Index"], "UV_Index"), "kp_uv", paths["UV_Index"])
    for period in ("air_train", "air_validation"):
        air = _parse_air_daily(paths[period])
        for variable in ("SO2", "NO2", "RSP", "O3"):
            add(variable, air[[DATE_COLUMN, variable]], period, paths[period])
    return blocks, metadata


def _segment_daily_bounds(outcomes: pd.DataFrame) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    bounds: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for segment_id, segment in outcomes.groupby("segment_id", sort=False):
        start = (
            pd.to_datetime(segment["period_start"]).min()
            if "period_start" in segment
            else pd.to_datetime(segment[OUTCOME_COLUMN]).min() - pd.Timedelta(days=6)
        )
        end = pd.to_datetime(segment[OUTCOME_COLUMN]).max()
        bounds[str(segment_id)] = (pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    return bounds


def _missing_runs(mask: pd.Series) -> Iterable[tuple[int, int]]:
    values = mask.to_numpy(dtype=bool)
    start: int | None = None
    for index, missing in enumerate(values):
        if missing and start is None:
            start = index
        if start is not None and (not missing or index == len(values) - 1):
            end = index - 1 if not missing else index
            yield start, end
            start = None


def _short_internal_interpolate(values: pd.Series, max_gap_days: int) -> tuple[pd.Series, pd.Series]:
    """Fill only fully bounded missing runs of length <= max_gap_days."""

    result = values.astype(float).copy()
    filled = pd.Series(False, index=result.index)
    missing = result.isna()
    for start, end in _missing_runs(missing):
        length = end - start + 1
        if length > max_gap_days or start == 0 or end == len(result) - 1:
            continue
        if not (np.isfinite(result.iloc[start - 1]) and np.isfinite(result.iloc[end + 1])):
            continue
        left = float(result.iloc[start - 1])
        right = float(result.iloc[end + 1])
        step = (right - left) / (length + 1)
        result.iloc[start : end + 1] = [left + step * (offset + 1) for offset in range(length)]
        filled.iloc[start : end + 1] = True
    return result, filled


def _assemble_daily_variable(
    blocks: Sequence[SourceBlock],
    variable: str,
    date_index: pd.DatetimeIndex,
    max_gap_days: int,
) -> pd.DataFrame:
    result = pd.DataFrame(index=date_index)
    result[variable] = np.nan
    result[f"{variable}_observed"] = False
    result[f"{variable}_imputed"] = False
    result[f"{variable}_source_available"] = False
    result[f"{variable}_imputation_method"] = "unavailable"
    result[f"{variable}_source_id"] = ""

    variable_blocks = [block for block in blocks if block.variable == variable]
    if not variable_blocks:
        raise DailyMultiscaleError(f"No source blocks supplied for {variable}.")
    occupied = pd.Series(False, index=date_index)
    for block in variable_blocks:
        normalized = _normalise_source_frame(block.frame, variable).set_index(DATE_COLUMN)[variable]
        valid_observations = normalized[np.isfinite(normalized.to_numpy(dtype=np.float64))]
        if valid_observations.empty:
            raise DailyMultiscaleError(
                f"Source block {block.source_id} has no valid observations for {variable}."
            )
        # Coverage is bounded by the first/last *valid observation*, not merely
        # by date rows that may contain NaN at either edge.  Consequently neither
        # linear interpolation nor climatology can extrapolate boundary values.
        first_valid = valid_observations.index.min()
        last_valid = valid_observations.index.max()
        coverage = (date_index >= first_valid) & (date_index <= last_valid)
        if occupied.loc[coverage].any():
            raise DailyMultiscaleError(f"Overlapping source coverage for {variable}: {block.source_id}")
        occupied.loc[coverage] = True
        block_index = date_index[coverage]
        raw = normalized.reindex(block_index)
        interpolated, short_filled = _short_internal_interpolate(raw, max_gap_days)
        observed = raw.notna()
        result.loc[block_index, variable] = interpolated.to_numpy()
        result.loc[block_index, f"{variable}_observed"] = observed.to_numpy()
        result.loc[block_index, f"{variable}_imputed"] = short_filled.to_numpy()
        result.loc[block_index, f"{variable}_source_available"] = True
        result.loc[block_index, f"{variable}_imputation_method"] = np.where(
            observed, "observed", np.where(short_filled, "linear_internal", "missing")
        )
        result.loc[block_index, f"{variable}_source_id"] = block.source_id
    return result


def _apply_train_climatology(
    daily: pd.DataFrame,
    variable: str,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
) -> dict[str, Any]:
    train_mask = daily.index.to_series().between(train_start, train_end)
    train_values = daily.loc[
        train_mask
        & daily[f"{variable}_source_available"]
        & daily[variable].notna(),
        variable,
    ]
    if train_values.empty:
        raise DailyMultiscaleError(f"No train values available to fit climatology for {variable}.")
    month_day = train_values.index.strftime("%m-%d")
    climatology = train_values.groupby(month_day).median()
    global_median = float(train_values.median())
    fill_mask = daily[f"{variable}_source_available"] & daily[variable].isna()
    fill_dates = daily.index[fill_mask]
    fill_values = [float(climatology.get(date.strftime("%m-%d"), global_median)) for date in fill_dates]
    if len(fill_dates):
        daily.loc[fill_dates, variable] = fill_values
        daily.loc[fill_dates, f"{variable}_imputed"] = True
        daily.loc[fill_dates, f"{variable}_imputation_method"] = "train_month_day_climatology"
    return {
        "variable": variable,
        "fit_start": train_start,
        "fit_end": train_end,
        "fit_value_count": int(len(train_values)),
        "month_day_keys": int(len(climatology)),
        "fallback_global_median": global_median,
        "climatology_imputed_count": int(len(fill_dates)),
    }


def _summarise_model_window(window: pd.DataFrame) -> np.ndarray:
    """Return the frozen 16-feature summary for one ordered day window."""

    values: list[float] = []
    for variable, statistics in MODEL_FEATURE_PRESET.items():
        series = pd.to_numeric(window[variable], errors="coerce").to_numpy(dtype=np.float64)
        finite = series[np.isfinite(series)]
        for statistic in statistics:
            if not len(finite):
                values.append(np.nan)
            elif statistic == "mean":
                values.append(float(finite.mean()))
            elif statistic == "min":
                values.append(float(finite.min()))
            elif statistic == "max":
                values.append(float(finite.max()))
            elif statistic == "range":
                values.append(float(finite.max() - finite.min()))
            else:  # pragma: no cover - guarded by the frozen preset
                raise DailyMultiscaleError(f"Unsupported summary statistic: {statistic}")
    return np.asarray(values, dtype=np.float64)


def _fit_standard_scaler(
    fit_values: np.ndarray,
    feature_names: Sequence[str],
    *,
    scaler_name: str,
) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray]:
    matrix = np.asarray(fit_values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise DailyMultiscaleError(
            f"{scaler_name} fit matrix must have shape (n, {len(feature_names)})."
        )
    if matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise DailyMultiscaleError(f"{scaler_name} requires non-empty finite train values.")
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0, ddof=0)
    invalid = ~np.isfinite(scales) | (scales <= 0.0)
    if invalid.any():
        bad = [str(feature_names[index]) for index in np.flatnonzero(invalid)]
        raise DailyMultiscaleError(
            f"{scaler_name} cannot scale constant/non-finite features: {bad}."
        )
    metadata = {
        str(name): {"mean": float(means[index]), "std": float(scales[index])}
        for index, name in enumerate(feature_names)
    }
    return metadata, means, scales


def build_daily_multiscale(
    outcomes: pd.DataFrame,
    source_blocks: Sequence[SourceBlock],
    *,
    source_metadata: Sequence[Mapping[str, Any]] | None = None,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
) -> DailyMultiscaleResult:
    """Build the audited v3 daily, lag-week, and weekly-target representations."""

    if max_gap_days < 0:
        raise DailyMultiscaleError("max_gap_days must be non-negative.")
    outcomes = _validate_outcomes(outcomes)
    bounds = _segment_daily_bounds(outcomes)
    train_segments = outcomes.loc[
        outcomes["segment_role"].eq("train"), "segment_id"
    ].unique()
    train_trajectories = outcomes.loc[
        outcomes["segment_role"].eq("train"), "trajectory_id"
    ].dropna().unique()
    if len(train_segments) != 1 or len(train_trajectories) != 1:
        raise DailyMultiscaleError(
            "Exactly one train segment/trajectory is required for scaler and climatology fitting."
        )
    train_segment = str(train_segments[0])
    train_trajectory = str(train_trajectories[0])
    train_start, train_end = bounds[train_segment]
    overall_start = min(start for start, _ in bounds.values())
    overall_end = max(end for _, end in bounds.values())
    date_index = pd.date_range(overall_start, overall_end, freq="D", name=DATE_COLUMN)

    daily = pd.DataFrame(index=date_index)
    for variable in RAW_VARIABLES:
        daily = daily.join(
            _assemble_daily_variable(
                source_blocks, variable, date_index, max_gap_days
            )
        )

    climatology_metadata: list[dict[str, Any]] = []
    for variable in RAW_VARIABLES:
        climatology_metadata.append(
            _apply_train_climatology(daily, variable, train_start, train_end)
        )

    daily["AH"] = calculate_absolute_humidity(daily["Temp"], daily["RH"])
    daily["AH_observed"] = (
        daily["Temp_observed"] & daily["RH_observed"] & daily["AH"].notna()
    )
    daily["AH_imputed"] = daily["AH"].notna() & ~daily["AH_observed"]
    daily["AH_source_available"] = (
        daily["Temp_source_available"] & daily["RH_source_available"]
    )
    daily["AH_imputation_method"] = np.where(
        daily["AH_observed"],
        "derived_observed",
        np.where(daily["AH"].notna(), "derived_with_imputation", "unavailable"),
    )
    daily["AH_source_id"] = np.where(
        daily["AH_source_available"], "derived:HKO_Temp+RH", ""
    )

    finite_rh = daily["RH"].dropna()
    if not finite_rh.between(0.0, 100.0).all():
        raise DailyMultiscaleError("Relative humidity contains values outside [0, 100].")
    for nonnegative in ("AH", "SO2", "NO2", "RSP", "O3", "UV_Index"):
        if (daily[nonnegative].dropna() < 0.0).any():
            raise DailyMultiscaleError(
                f"{nonnegative} contains physically impossible negative values."
            )

    daily["segment_id"] = ""
    daily["segment_role"] = "outside_segment"
    daily["trajectory_id"] = ""
    for segment_id, (start_date, end_date) in bounds.items():
        segment = outcomes.loc[outcomes["segment_id"].eq(segment_id)].iloc[0]
        mask = daily.index.to_series().between(start_date, end_date)
        daily.loc[mask, "segment_id"] = segment_id
        daily.loc[mask, "segment_role"] = segment["segment_role"]
        daily.loc[mask, "trajectory_id"] = (
            "" if pd.isna(segment["trajectory_id"]) else str(segment["trajectory_id"])
        )

    # Daily scaler: one contribution per unique calendar day in the train
    # trajectory.  It is intentionally not fitted from overlapping 28-day
    # windows, which would repeat-weight interior dates up to four times.
    daily_train_mask = daily["trajectory_id"].eq(train_trajectory)
    daily_train_values = daily.loc[daily_train_mask, MODEL_VARIABLES].to_numpy(
        dtype=np.float64
    )
    daily_scaler, daily_means, daily_scales = _fit_standard_scaler(
        daily_train_values,
        MODEL_VARIABLES,
        scaler_name="daily_variable_scaler",
    )
    for index, variable in enumerate(MODEL_VARIABLES):
        daily[f"{variable}_z"] = (
            pd.to_numeric(daily[variable], errors="coerce") - daily_means[index]
        ) / daily_scales[index]

    weekly_rows: list[dict[str, Any]] = []
    window_values: list[np.ndarray] = []
    window_observed: list[np.ndarray] = []
    window_imputed: list[np.ndarray] = []
    window_available: list[np.ndarray] = []
    lag_summary_values: list[np.ndarray] = []

    for _, outcome in outcomes.iterrows():
        outcome_end = pd.Timestamp(outcome[OUTCOME_COLUMN]).normalize()
        window_start = outcome_end - pd.Timedelta(days=WINDOW_START_OFFSET_DAYS)
        window_end = outcome_end - pd.Timedelta(days=WINDOW_END_OFFSET_DAYS)
        expected_dates = pd.date_range(window_start, window_end, freq="D")
        segment_start, segment_end = bounds[str(outcome["segment_id"])]
        boundary_ok = window_start >= segment_start and window_end <= segment_end
        window = daily.reindex(expected_dates)
        exact_28_days = len(window) == LOOKBACK_DAYS and window.index.equals(expected_dates)
        values = window.loc[:, MODEL_VARIABLES].to_numpy(dtype=np.float64)
        observed = window.loc[
            :, [f"{variable}_observed" for variable in MODEL_VARIABLES]
        ].fillna(False).to_numpy(dtype=bool)
        imputed = window.loc[
            :, [f"{variable}_imputed" for variable in MODEL_VARIABLES]
        ].fillna(False).to_numpy(dtype=bool)
        available = window.loc[
            :, [f"{variable}_source_available" for variable in MODEL_VARIABLES]
        ].fillna(False).to_numpy(dtype=bool)
        finite = bool(np.isfinite(values).all())
        coverage_complete = bool(available.all())
        policy_allowed = str(outcome["segment_role"]) != "excluded"
        eligible = bool(
            boundary_ok
            and exact_28_days
            and finite
            and coverage_complete
            and policy_allowed
        )

        row = outcome.to_dict()
        row.update(
            {
                "window_start": window_start,
                "window_end": window_end,
                "window_days": LOOKBACK_DAYS,
                "window_within_segment": bool(boundary_ok),
                "source_coverage_complete": coverage_complete,
                "window_all_finite": finite,
                "policy_allowed": policy_allowed,
                "model_eligible": eligible,
                "ineligibility_reason": "",
            }
        )
        reasons: list[str] = []
        if not boundary_ok:
            reasons.append("insufficient_same_segment_history")
        if not coverage_complete:
            reasons.append("source_coverage_incomplete")
        if not finite:
            reasons.append("non_finite_environment")
        if not policy_allowed:
            reasons.append("covid_policy_excluded")
        row["ineligibility_reason"] = ";".join(reasons)

        for variable in DAILY_VARIABLES:
            series = pd.to_numeric(window[variable], errors="coerce").to_numpy(
                dtype=np.float64
            )
            finite_series = series[np.isfinite(series)]
            row[f"{variable}_mean"] = (
                float(finite_series.mean()) if len(finite_series) else np.nan
            )
            row[f"{variable}_min"] = (
                float(finite_series.min()) if len(finite_series) else np.nan
            )
            row[f"{variable}_max"] = (
                float(finite_series.max()) if len(finite_series) else np.nan
            )
            row[f"{variable}_std"] = (
                float(finite_series.std(ddof=0)) if len(finite_series) else np.nan
            )
            row[f"{variable}_range"] = (
                float(finite_series.max() - finite_series.min())
                if len(finite_series)
                else np.nan
            )
            row[f"{variable}_observed_days"] = int(
                window[f"{variable}_observed"].fillna(False).sum()
            )
            row[f"{variable}_imputed_days"] = int(
                window[f"{variable}_imputed"].fillna(False).sum()
            )
            row[f"{variable}_source_available_days"] = int(
                window[f"{variable}_source_available"].fillna(False).sum()
            )

        per_lag_summaries: list[np.ndarray] = []
        for position, lag_week in enumerate(LAG_WEEK_NUMBERS_CHRONOLOGICAL):
            seven_day_window = window.iloc[position * 7 : (position + 1) * 7]
            summary = _summarise_model_window(seven_day_window)
            per_lag_summaries.append(summary)
            for feature_index, feature in enumerate(MODEL_FEATURE_NAMES):
                row[f"lag_week_{lag_week}_{feature}"] = summary[feature_index]

        weekly_rows.append(row)
        window_values.append(values)
        window_observed.append(observed)
        window_imputed.append(imputed)
        window_available.append(available)
        lag_summary_values.append(np.stack(per_lag_summaries, axis=0))

    weekly = pd.DataFrame(weekly_rows).sort_values(OUTCOME_COLUMN).reset_index(drop=True)
    train_eligible = weekly["segment_role"].eq("train") & weekly["model_eligible"]
    if not train_eligible.any():
        raise DailyMultiscaleError("No eligible train weeks available to fit feature scalers.")

    window_summary_matrix = weekly.loc[:, MODEL_FEATURE_NAMES].to_numpy(dtype=np.float64)
    window_summary_scaler, window_means, window_scales = _fit_standard_scaler(
        window_summary_matrix[train_eligible.to_numpy()],
        MODEL_FEATURE_NAMES,
        scaler_name="window_summary_feature_scaler",
    )
    window_summary_matrix_z = (
        window_summary_matrix - window_means[None, :]
    ) / window_scales[None, :]
    for feature_index, feature in enumerate(MODEL_FEATURE_NAMES):
        weekly[f"{feature}_z"] = window_summary_matrix_z[:, feature_index]

    lag_summary_matrix = np.stack(lag_summary_values, axis=0)
    lag_fit = lag_summary_matrix[train_eligible.to_numpy()].reshape(
        -1, len(MODEL_FEATURE_NAMES)
    )
    lag_summary_scaler, lag_means, lag_scales = _fit_standard_scaler(
        lag_fit,
        MODEL_FEATURE_NAMES,
        scaler_name="lag_week_summary_feature_scaler",
    )
    lag_summary_matrix_z = (
        lag_summary_matrix - lag_means[None, None, :]
    ) / lag_scales[None, None, :]
    for position, lag_week in enumerate(LAG_WEEK_NUMBERS_CHRONOLOGICAL):
        for feature_index, feature in enumerate(MODEL_FEATURE_NAMES):
            weekly[f"lag_week_{lag_week}_{feature}_z"] = lag_summary_matrix_z[
                :, position, feature_index
            ]

    # Canonical v3 hierarchy: lag-week x day-within-week x feature.
    # Chronological lag order is [4, 3, 2, 1]; each row is exactly [T-34, T-7].
    daily_window_matrix = np.stack(window_values, axis=0).reshape(
        -1, len(LAG_WEEK_NUMBERS_CHRONOLOGICAL), 7, len(MODEL_VARIABLES)
    )
    daily_window_matrix_z = (
        daily_window_matrix - daily_means[None, None, None, :]
    ) / daily_scales[None, None, None, :]
    per_1000_targets = weekly.loc[:, INCIDENCE_PER_1000_COLUMNS].to_numpy(
        dtype=np.float64
    )
    proportion_raw_targets = weekly.loc[
        :, INCIDENCE_PROPORTION_RAW_COLUMNS
    ].to_numpy(dtype=np.float64)
    formal_targets = weekly.loc[:, INCIDENCE_TARGET_COLUMNS].to_numpy(dtype=np.float64)
    smoothed_sensitivity = weekly.loc[:, INCIDENCE_SMOOTHED_COLUMNS].to_numpy(
        dtype=np.float64
    )

    arrays = {
        "outcome_end": weekly[OUTCOME_COLUMN].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        "window_start": weekly["window_start"].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        "window_end": weekly["window_end"].dt.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        "segment_id": weekly["segment_id"].astype(str).to_numpy(dtype="U32"),
        "segment_role": weekly["segment_role"].astype(str).to_numpy(dtype="U16"),
        "trajectory_id": weekly["trajectory_id"].fillna("").astype(str).to_numpy(dtype="U40"),
        "model_variable_names": np.asarray(MODEL_VARIABLES, dtype="U16"),
        "model_feature_names": np.asarray(MODEL_FEATURE_NAMES, dtype="U32"),
        "lag_week_numbers_chronological": np.asarray(
            LAG_WEEK_NUMBERS_CHRONOLOGICAL, dtype=np.int64
        ),
        "daily_window_values": daily_window_matrix,
        "daily_window_values_z": daily_window_matrix_z,
        "daily_window_observed": np.stack(window_observed, axis=0).reshape(-1, 4, 7, 7),
        "daily_window_imputed": np.stack(window_imputed, axis=0).reshape(-1, 4, 7, 7),
        "daily_window_source_available": np.stack(window_available, axis=0).reshape(-1, 4, 7, 7),
        "lag_week_summary_features": lag_summary_matrix,
        "lag_week_summary_features_z": lag_summary_matrix_z,
        "window_summary_features": window_summary_matrix,
        "window_summary_features_z": window_summary_matrix_z,
        "incidence_per_1000_raw": per_1000_targets,
        "incidence_proportion_raw": proportion_raw_targets,
        "incidence_proportion_smoothed_sigma1": smoothed_sensitivity,
        "formal_target_role": np.asarray(FORMAL_TARGET_ROLE),
        "smoothed_target_role": np.asarray(SMOOTHED_TARGET_ROLE),
        # Explicit compatibility aliases resolve to the formal raw target; the
        # two-sided smoothed artifact is never exposed by the model loader.
        "weekly_features": window_summary_matrix,
        "weekly_features_z": window_summary_matrix_z,
        "incidence": formal_targets,
        "model_eligible": weekly["model_eligible"].to_numpy(dtype=bool),
        "preprocessing_valid": np.asarray(True, dtype=bool),
        "hard_rk4_migration_ready": np.asarray(True, dtype=bool),
    }
    if not np.array_equal(arrays["incidence"], arrays[FORMAL_TARGET_ARRAY]):
        raise AssertionError("incidence compatibility alias diverged from raw formal target.")

    parameters = {
        "pipeline_version": PIPELINE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "preprocessing_valid": True,
        "hard_rk4_migration_ready": True,
        "formal_real_data_training_authorized": False,
        "authorization_note": (
            "The v3 data and loader contracts are ready; a separately validated real-data "
            "trainer and observation-operator contract are still required before formal training."
        ),
        "outcome_resolution": "weekly",
        "environment_resolution": "daily",
        "daily_incidence_created": False,
        "rk4_time_step_changed": False,
        "biological_lag_weeks": BIOLOGICAL_LAG_WEEKS,
        "lookback_days": LOOKBACK_DAYS,
        "window_start_offset_days": WINDOW_START_OFFSET_DAYS,
        "window_end_offset_days": WINDOW_END_OFFSET_DAYS,
        "max_internal_linear_gap_days": max_gap_days,
        "long_gap_method": "train_month_day_climatology_median",
        "source_coverage_definition": "first_to_last_valid_observation_in_each_source_block",
        "boundary_extrapolation": "forbidden",
        "model_variables": list(MODEL_VARIABLES),
        "model_feature_names": list(MODEL_FEATURE_NAMES),
        "lag_week_numbers_chronological": list(LAG_WEEK_NUMBERS_CHRONOLOGICAL),
        "policy_outcome_exclusion": {
            "start": POLICY_EXCLUSION_START,
            "end": POLICY_EXCLUSION_END,
            "inclusive": True,
            "trajectory_policy": "independent_before_and_after_gap",
        },
        "incomplete_source_policy": "mark_ineligible_and_truncate_to_last_complete_window; never future-fill",
        "target_contract": {
            "strains": list(STRAINS),
            "per_1000_raw_columns": list(INCIDENCE_PER_1000_COLUMNS),
            "proportion_raw_columns": list(INCIDENCE_PROPORTION_RAW_COLUMNS),
            "formal_training_target_array": FORMAL_TARGET_ARRAY,
            "formal_training_target_role": FORMAL_TARGET_ROLE,
            "formal_training_target_columns": list(INCIDENCE_TARGET_COLUMNS),
            "formal_training_target_unit": "population proportion per epidemiological week",
            "formal_training_target_transform": "none",
            "formal_training_allowed_uses": [
                "training",
                "early_stopping",
                "checkpoint_selection",
                "rho_fitting",
                "primary_metrics",
            ],
            "per_1000_to_proportion_divisor": 1000.0,
            "retrospective_smoothed_artifact": {
                "array": SMOOTHED_SENSITIVITY_ARRAY,
                "columns": list(INCIDENCE_SMOOTHED_COLUMNS),
                "role": SMOOTHED_TARGET_ROLE,
                "status": "retrospective_visualization_or_explicitly_labeled_sensitivity_only",
                "allowed_uses": list(SMOOTHED_ALLOWED_USES),
                "forbidden_uses": list(SMOOTHED_FORBIDDEN_USES),
                "smoothing": {
                    "method": "scipy.ndimage.gaussian_filter1d",
                    "sigma_weeks": TARGET_SMOOTHING_SIGMA,
                    "boundary_mode": "reflect (SciPy default)",
                    "grouping": "independent per segment/trajectory; never across COVID",
                    "temporal_support": "two-sided; includes future neighbouring weeks",
                    "post_transform": "clip lower bound at zero",
                },
            },
        },
        "representations": {
            "daily": {
                "array": "daily_window_values",
                "z_array": "daily_window_values_z",
                "shape": ["N", 4, 7, len(MODEL_VARIABLES)],
                "lag_order": list(LAG_WEEK_NUMBERS_CHRONOLOGICAL),
                "days_per_lag_week": 7,
                "feature_order": list(MODEL_VARIABLES),
            },
            "lag_week_rich_summary": {
                "array": "lag_week_summary_features",
                "z_array": "lag_week_summary_features_z",
                "shape": ["N", 4, len(MODEL_FEATURE_NAMES)],
                "lag_order": list(LAG_WEEK_NUMBERS_CHRONOLOGICAL),
                "feature_order": list(MODEL_FEATURE_NAMES),
                "days_per_token": 7,
            },
            "whole_window_summary": {
                "array": "window_summary_features",
                "z_array": "window_summary_features_z",
                "shape": ["N", len(MODEL_FEATURE_NAMES)],
                "feature_order": list(MODEL_FEATURE_NAMES),
            },
        },
        "compatibility_aliases": {
            "Incidence_H1": "Incidence_H1_proportion_raw",
            "Incidence_H3": "Incidence_H3_proportion_raw",
            "Incidence_B": "Incidence_B_proportion_raw",
            "incidence": "incidence_proportion_raw",
            "weekly_features": "window_summary_features",
            "weekly_features_z": "window_summary_features_z",
        },
        "segment_bounds": {
            segment_id: {"start": start_date, "end": end_date}
            for segment_id, (start_date, end_date) in bounds.items()
        },
        "climatology": climatology_metadata,
        "scalers": {
            "daily_variables": {
                "fit_segment": train_segment,
                "fit_trajectory": train_trajectory,
                "fit_unique_day_count": int(daily_train_mask.sum()),
                "fit_first_date": daily.index[daily_train_mask].min(),
                "fit_last_date": daily.index[daily_train_mask].max(),
                "duplicate_day_weighting": False,
                "parameters": daily_scaler,
            },
            "lag_week_summary_features": {
                "fit_segment": train_segment,
                "fit_eligible_week_count": int(train_eligible.sum()),
                "fit_token_count": int(lag_fit.shape[0]),
                "parameters": lag_summary_scaler,
            },
            "whole_window_summary_features": {
                "fit_segment": train_segment,
                "fit_eligible_week_count": int(train_eligible.sum()),
                "parameters": window_summary_scaler,
            },
        },
        # Explicit legacy-compatible metadata aliases.
        "feature_scaler_fit_segment": train_segment,
        "feature_scaler": window_summary_scaler,
    }
    return DailyMultiscaleResult(
        daily=daily.reset_index(),
        weekly=weekly,
        arrays=arrays,
        source_metadata=[dict(item) for item in (source_metadata or [])],
        parameters=parameters,
    )

def _csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[column]):
            result[column] = result[column].dt.strftime("%Y-%m-%d")
    return result


def _is_symlink_or_junction(path: Path) -> bool:
    """Detect symbolic links and Windows reparse-point junctions without following them."""

    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if is_junction is not None and is_junction(path):
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        reparse_flag = getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        return bool(attributes & reparse_flag)
    except (FileNotFoundError, OSError):
        return False


def _load_strict_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(
                handle,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    DailyMultiscaleError(f"Non-finite JSON token {token} in {path}.")
                ),
            )
    except (OSError, json.JSONDecodeError) as exc:
        raise DailyMultiscaleError(f"Invalid JSON manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DailyMultiscaleError(f"Manifest must contain a JSON object: {path}")
    return payload


def _verify_v3_output_directory(directory: Path) -> None:
    """Fail closed unless *directory* is an intact output of this exact v3 pipeline."""

    if _is_symlink_or_junction(directory):
        raise DailyMultiscaleError(
            f"Refusing symlink/junction output directory: {directory}"
        )
    if not directory.is_dir():
        raise DailyMultiscaleError(f"Output target is not a directory: {directory}")
    for item in directory.iterdir():
        if _is_symlink_or_junction(item):
            raise DailyMultiscaleError(
                f"Refusing output containing symlink/junction: {item}"
            )

    expected_paths = {
        key: directory / filename for key, filename in ARTIFACT_FILENAMES.items()
    }
    missing = [str(path) for path in expected_paths.values() if not path.is_file()]
    if missing:
        raise DailyMultiscaleError(
            f"Not a recognized {PIPELINE_VERSION} output; missing artifacts: {missing}"
        )

    dataset_manifest = _load_strict_json(expected_paths["dataset_manifest_json"])
    sha_manifest = _load_strict_json(expected_paths["sha256_manifest_json"])
    for name, payload in (
        ("dataset manifest", dataset_manifest),
        ("SHA256 manifest", sha_manifest),
    ):
        if payload.get("pipeline_version") != PIPELINE_VERSION:
            raise DailyMultiscaleError(
                f"{name} pipeline_version is not {PIPELINE_VERSION}."
            )
    if dataset_manifest.get("schema_version") != SCHEMA_VERSION:
        raise DailyMultiscaleError(
            f"Dataset manifest schema_version is not {SCHEMA_VERSION}."
        )
    if dataset_manifest.get("preprocessing_valid") is not True:
        raise DailyMultiscaleError("Dataset manifest is not marked preprocessing_valid=true.")
    if dataset_manifest.get("hard_rk4_migration_ready") is not True:
        raise DailyMultiscaleError(
            "Dataset manifest has an unexpected hard_rk4_migration_ready status."
        )
    if sha_manifest.get("algorithm") != "sha256":
        raise DailyMultiscaleError("SHA manifest algorithm must be sha256.")

    sha_entries = sha_manifest.get("artifacts")
    if not isinstance(sha_entries, dict):
        raise DailyMultiscaleError("SHA manifest artifacts must be an object.")
    for key, path in expected_paths.items():
        if key == "sha256_manifest_json":
            continue
        entry = sha_entries.get(key)
        if not isinstance(entry, dict) or entry.get("filename") != path.name:
            raise DailyMultiscaleError(f"Invalid SHA manifest entry for {key}.")
        if entry.get("size_bytes") != path.stat().st_size or entry.get("sha256") != _sha256(path):
            raise DailyMultiscaleError(f"Artifact hash/size mismatch for {path}.")

    dataset_entries = dataset_manifest.get("artifacts")
    if not isinstance(dataset_entries, dict):
        raise DailyMultiscaleError("Dataset manifest artifacts must be an object.")
    for key in ("daily_csv", "weekly_csv", "windows_npz", "qc_summary_json"):
        path = expected_paths[key]
        entry = dataset_entries.get(key)
        if not isinstance(entry, dict) or entry.get("filename") != path.name:
            raise DailyMultiscaleError(f"Invalid dataset manifest entry for {key}.")
        if entry.get("size_bytes") != path.stat().st_size or entry.get("sha256") != _sha256(path):
            raise DailyMultiscaleError(f"Dataset artifact hash/size mismatch for {path}.")


def _remove_generated_tree(path: Path, parent: Path, required_prefix: str) -> None:
    """Remove only an internally generated sibling staging/backup directory."""

    if not path.exists():
        return
    if _is_symlink_or_junction(path):
        raise DailyMultiscaleError(f"Refusing to remove symlink/junction: {path}")
    resolved_parent = parent.resolve()
    resolved = path.resolve()
    if resolved.parent != resolved_parent or not path.name.startswith(required_prefix):
        raise DailyMultiscaleError(f"Refusing unsafe generated-directory removal: {resolved}")
    shutil.rmtree(path)


def write_daily_multiscale_artifacts(
    result: DailyMultiscaleResult,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write v3 using a verified staging + backup swap without modifying any v2 artifact."""

    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        if _is_symlink_or_junction(output_dir):
            raise DailyMultiscaleError(
                f"Refusing symlink/junction overwrite target: {output_dir}"
            )
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        _verify_v3_output_directory(output_dir)
        existing_output = True
    else:
        existing_output = False

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    parent = output_dir.parent.resolve()
    resolved_candidate = (parent / output_dir.name).resolve(strict=False)
    if resolved_candidate.parent != parent or output_dir.name in {"", ".", ".."}:
        raise DailyMultiscaleError(f"Refusing unsafe output target: {resolved_candidate}")

    staging = output_dir.parent / f".{output_dir.name}.tmp-{uuid.uuid4().hex}"
    backup = output_dir.parent / f".{output_dir.name}.backup-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    backup_created = False
    try:
        paths = {key: staging / name for key, name in ARTIFACT_FILENAMES.items()}
        _csv_ready(result.daily).to_csv(paths["daily_csv"], index=False, encoding="utf-8")
        _csv_ready(result.weekly).to_csv(paths["weekly_csv"], index=False, encoding="utf-8")
        np.savez_compressed(paths["windows_npz"], **result.arrays)

        weekly = result.weekly
        segment_summary: dict[str, Any] = {}
        for segment_id, segment in weekly.groupby("segment_id", sort=False):
            segment_summary[str(segment_id)] = {
                "role": str(segment["segment_role"].iloc[0]),
                "trajectory_id": (
                    None
                    if pd.isna(segment["trajectory_id"].iloc[0])
                    else str(segment["trajectory_id"].iloc[0])
                ),
                "first_outcome_end": segment[OUTCOME_COLUMN].min(),
                "last_outcome_end": segment[OUTCOME_COLUMN].max(),
                "week_count": int(len(segment)),
                "eligible_week_count": int(segment["model_eligible"].sum()),
                "ineligible_week_count": int((~segment["model_eligible"]).sum()),
                "first_eligible_outcome_end": (
                    segment.loc[segment["model_eligible"], OUTCOME_COLUMN].min()
                    if segment["model_eligible"].any()
                    else None
                ),
                "last_eligible_outcome_end": (
                    segment.loc[segment["model_eligible"], OUTCOME_COLUMN].max()
                    if segment["model_eligible"].any()
                    else None
                ),
            }
        qc = {
            "pipeline_version": PIPELINE_VERSION,
            "preprocessing_valid": True,
            "hard_rk4_migration_ready": True,
            "generated_at_utc": datetime.now(timezone.utc),
            "daily_first_date": result.daily[DATE_COLUMN].min(),
            "daily_last_date": result.daily[DATE_COLUMN].max(),
            "daily_row_count": int(len(result.daily)),
            "weekly_row_count": int(len(weekly)),
            "segment_summary": segment_summary,
            "imputation_counts": {
                variable: {
                    method: int(count)
                    for method, count in result.daily[
                        f"{variable}_imputation_method"
                    ].value_counts(dropna=False).items()
                }
                for variable in DAILY_VARIABLES
            },
            "unavailable_day_counts": {
                variable: int((~result.daily[f"{variable}_source_available"]).sum())
                for variable in DAILY_VARIABLES
            },
            "value_ranges": {
                variable: {
                    "min": pd.to_numeric(result.daily[variable], errors="coerce").min(),
                    "max": pd.to_numeric(result.daily[variable], errors="coerce").max(),
                }
                for variable in DAILY_VARIABLES
            },
        }
        _write_strict_json(paths["qc_summary_json"], qc)

        module_path = Path(__file__).resolve()
        cli_path = module_path.parents[1] / "scripts" / "run_preprocess_daily_multiscale_v3.py"
        code_files = [module_path]
        if cli_path.is_file():
            code_files.append(cli_path)
        dataset_manifest = {
            "pipeline_version": PIPELINE_VERSION,
            "schema_version": SCHEMA_VERSION,
            "preprocessing_valid": True,
            "hard_rk4_migration_ready": True,
            "generated_at_utc": datetime.now(timezone.utc),
            "parameters": result.parameters,
            "source_files": result.source_metadata,
            "code_files": [
                {
                    "path": str(code_path),
                    "sha256": _sha256(code_path),
                    "size_bytes": code_path.stat().st_size,
                }
                for code_path in code_files
            ],
            "artifacts": {
                key: {
                    "filename": path.name,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for key, path in paths.items()
                if key not in {"dataset_manifest_json", "sha256_manifest_json"}
            },
        }
        _write_strict_json(paths["dataset_manifest_json"], dataset_manifest)
        sha_payload = {
            "algorithm": "sha256",
            "pipeline_version": PIPELINE_VERSION,
            "artifacts": {
                key: {
                    "filename": path.name,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for key, path in paths.items()
                if key != "sha256_manifest_json"
            },
        }
        _write_strict_json(paths["sha256_manifest_json"], sha_payload)
        _verify_v3_output_directory(staging)

        if existing_output:
            os.replace(output_dir, backup)
            backup_created = True
            try:
                os.replace(staging, output_dir)
            except Exception:
                if not output_dir.exists() and backup.exists():
                    os.replace(backup, output_dir)
                    backup_created = False
                raise
            # The new directory is fully verified before the old one is removed.
            _verify_v3_output_directory(output_dir)
            try:
                _remove_generated_tree(
                    backup, output_dir.parent, f".{output_dir.name}.backup-"
                )
                backup_created = False
            except OSError:
                # A valid new output is already installed.  Leaving a clearly
                # named backup is safer than rolling back or deleting broadly.
                pass
        else:
            os.replace(staging, output_dir)
            _verify_v3_output_directory(output_dir)
    except Exception:
        if staging.exists():
            _remove_generated_tree(
                staging, output_dir.parent, f".{output_dir.name}.tmp-"
            )
        if backup_created and backup.exists() and not output_dir.exists():
            os.replace(backup, output_dir)
        raise
    return {key: output_dir / name for key, name in ARTIFACT_FILENAMES.items()}

def preprocess_hong_kong_daily_multiscale(
    raw_root: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    max_gap_days: int = DEFAULT_MAX_GAP_DAYS,
) -> dict[str, Path]:
    outcomes = load_hong_kong_outcomes(raw_root)
    blocks, source_metadata = load_hong_kong_source_blocks(raw_root)
    source_metadata = [
        _influenza_source_metadata(raw_root, outcomes),
        *source_metadata,
    ]
    result = build_daily_multiscale(
        outcomes,
        blocks,
        source_metadata=source_metadata,
        max_gap_days=max_gap_days,
    )
    return write_daily_multiscale_artifacts(result, output_dir, overwrite=overwrite)







