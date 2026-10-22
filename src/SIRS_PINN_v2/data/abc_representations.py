"""Aligned A/B/C representations for the Hong Kong hard-RK4 experiments.

The loader keeps the two epidemiological trajectories separate and derives all
three model inputs from the same immutable ``daily_multiscale_v2`` dataset:

A. seven lag-week means, ``(T, 4, 7)``;
B. sixteen lag-week rich summaries, ``(T, 4, 16)``;
C. the 28 daily observations reshaped as ``(T, 4, 7, 7)``.

No function in this module concatenates the 2014--2019 and 2023--2025
trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from SIRS_PINN_v2.data.daily_multiscale_loader import (
    DailyMultiscaleDataset,
    DailyMultiscaleLoaderError,
    DailyMultiscaleTrajectory,
    load_daily_multiscale_v2,
)

MEAN_FEATURES = (
    "Temp_mean",
    "AH_mean",
    "SO2_mean",
    "NO2_mean",
    "RSP_mean",
    "O3_mean",
    "UV_Index_mean",
)
ABC_SCHEMA = "hk_abc_representations/v1"


def _canonical(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _readonly(value: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(value).copy()
    out.setflags(write=False)
    return out


def _equal(label: str, left: Any, right: Any) -> None:
    if left != right:
        raise DailyMultiscaleLoaderError(
            f"A/B/C alignment mismatch for {label}: {left!r} != {right!r}"
        )


def _same_array(label: str, left: np.ndarray, right: np.ndarray) -> None:
    if left.shape != right.shape or not np.array_equal(left, right):
        raise DailyMultiscaleLoaderError(f"A/B/C alignment mismatch for {label}")


@dataclass(frozen=True)
class ABCTrajectoryInputs:
    segment_id: str
    role: str
    trajectory_id: str
    dates: np.ndarray
    incidence: np.ndarray
    weekly_mean_z: np.ndarray
    rich_summary_z: np.ndarray
    hierarchical_daily_z: np.ndarray
    source_row_indices: np.ndarray

    @property
    def n_weeks(self) -> int:
        return int(self.dates.shape[0])

    def representation(self, name: str) -> np.ndarray:
        mapping = {
            "weekly_mean": self.weekly_mean_z,
            "lag_week_rich_summary": self.rich_summary_z,
            "hierarchical_daily": self.hierarchical_daily_z,
        }
        try:
            return mapping[name]
        except KeyError as exc:
            raise DailyMultiscaleLoaderError(
                f"unknown A/B/C representation {name!r}; expected {tuple(mapping)}"
            ) from exc


@dataclass(frozen=True)
class ABCRepresentationBundle:
    dataset_dir: Path
    dataset_identity_sha256: str
    lag_order: tuple[int, ...]
    train: ABCTrajectoryInputs
    validation: ABCTrajectoryInputs
    contracts: Mapping[str, Mapping[str, Any]]

    @property
    def trajectories(self) -> tuple[ABCTrajectoryInputs, ABCTrajectoryInputs]:
        return self.train, self.validation


def _validate_dataset_alignment(
    rich: DailyMultiscaleDataset,
    daily: DailyMultiscaleDataset,
) -> str:
    rich_identity = rich.dataset_identity.get("dataset_identity_sha256")
    daily_identity = daily.dataset_identity.get("dataset_identity_sha256")
    if not isinstance(rich_identity, str) or len(rich_identity) != 64:
        raise DailyMultiscaleLoaderError("rich-summary dataset identity is invalid")
    _equal("dataset identity", rich_identity, daily_identity)
    _equal("dataset directory", rich.dataset_dir.resolve(), daily.dataset_dir.resolve())
    _equal("lag order", rich.lag_order, daily.lag_order)
    _equal("train trajectory id", rich.train.trajectory_id, daily.train.trajectory_id)
    _equal(
        "validation trajectory id",
        rich.validation.trajectory_id,
        daily.validation.trajectory_id,
    )
    if rich.train.trajectory_id == rich.validation.trajectory_id:
        raise DailyMultiscaleLoaderError("train and validation trajectory IDs must differ")
    return rich_identity


def _aligned_trajectory(
    rich: DailyMultiscaleTrajectory,
    daily: DailyMultiscaleTrajectory,
    *,
    mean_indices: tuple[int, ...],
) -> ABCTrajectoryInputs:
    for label, left, right in (
        ("segment id", rich.segment_id, daily.segment_id),
        ("role", rich.role, daily.role),
        ("trajectory id", rich.trajectory_id, daily.trajectory_id),
    ):
        _equal(label, left, right)
    for label, left, right in (
        ("outcome dates", rich.outcome_end, daily.outcome_end),
        ("window starts", rich.window_start, daily.window_start),
        ("window ends", rich.window_end, daily.window_end),
        ("source row indices", rich.source_row_indices, daily.source_row_indices),
        ("incidence target", rich.incidence, daily.incidence),
    ):
        _same_array(label, np.asarray(left), np.asarray(right))

    n = rich.n_weeks
    if rich.features_z.shape != (n, 4, 16):
        raise DailyMultiscaleLoaderError(
            f"rich-summary shape must be {(n, 4, 16)}, got {rich.features_z.shape}"
        )
    if daily.features_z.shape != (n, 28, 7):
        raise DailyMultiscaleLoaderError(
            f"daily shape must be {(n, 28, 7)}, got {daily.features_z.shape}"
        )

    weekly_mean = rich.features_z[:, :, mean_indices]
    hierarchical_daily = daily.features_z.reshape(n, 4, 7, 7)
    for label, array in (
        ("weekly mean", weekly_mean),
        ("rich summary", rich.features_z),
        ("hierarchical daily", hierarchical_daily),
        ("incidence", rich.incidence),
    ):
        if not np.isfinite(array).all():
            raise DailyMultiscaleLoaderError(f"{label} contains non-finite values")

    return ABCTrajectoryInputs(
        segment_id=rich.segment_id,
        role=rich.role,
        trajectory_id=rich.trajectory_id,
        dates=_readonly(np.asarray(rich.outcome_end)),
        incidence=_readonly(np.asarray(rich.incidence, dtype=np.float64)),
        weekly_mean_z=_readonly(np.asarray(weekly_mean, dtype=np.float64)),
        rich_summary_z=_readonly(np.asarray(rich.features_z, dtype=np.float64)),
        hierarchical_daily_z=_readonly(
            np.asarray(hierarchical_daily, dtype=np.float64)
        ),
        source_row_indices=_readonly(np.asarray(rich.source_row_indices)),
    )


def _contract(
    *,
    representation: str,
    input_shape: list[Any],
    feature_order: tuple[str, ...],
    source_contract: Mapping[str, Any],
    dataset_identity_sha256: str,
    lag_order: tuple[int, ...],
    derivation: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": ABC_SCHEMA,
        "representation": representation,
        "input_shape": input_shape,
        "feature_order": list(feature_order),
        "lag_order": list(lag_order),
        "dataset_identity_sha256": dataset_identity_sha256,
        "source_loader_contract_sha256": source_contract["contract_sha256"],
        "derivation": derivation,
        "independent_trajectories": [
            "hk_trajectory_2014_2019",
            "hk_trajectory_2023_2025",
        ],
        "implicit_concatenation_allowed": False,
    }
    payload["contract_sha256"] = _digest(payload)
    return payload


def load_abc_representations(
    dataset_dir: str | Path,
) -> ABCRepresentationBundle:
    """Load aligned A/B/C inputs from one validated v2 dataset."""
    root = Path(dataset_dir)
    rich = load_daily_multiscale_v2(root, representation="lag_week_rich_summary")
    daily = load_daily_multiscale_v2(root, representation="daily_raw")
    identity = _validate_dataset_alignment(rich, daily)

    try:
        mean_indices = tuple(rich.feature_order.index(name) for name in MEAN_FEATURES)
    except ValueError as exc:
        raise DailyMultiscaleLoaderError(
            f"rich-summary feature order does not contain {MEAN_FEATURES}"
        ) from exc
    if len(set(mean_indices)) != len(MEAN_FEATURES):
        raise DailyMultiscaleLoaderError("weekly-mean feature indices are not unique")

    train = _aligned_trajectory(rich.train, daily.train, mean_indices=mean_indices)
    validation = _aligned_trajectory(
        rich.validation, daily.validation, mean_indices=mean_indices
    )

    contracts = {
        "weekly_mean": _contract(
            representation="weekly_mean",
            input_shape=["T", 4, 7],
            feature_order=MEAN_FEATURES,
            source_contract=rich.checkpoint_contract,
            dataset_identity_sha256=identity,
            lag_order=rich.lag_order,
            derivation="select the seven *_mean columns from lag_week_summary_features_z",
        ),
        "lag_week_rich_summary": _contract(
            representation="lag_week_rich_summary",
            input_shape=["T", 4, 16],
            feature_order=rich.feature_order,
            source_contract=rich.checkpoint_contract,
            dataset_identity_sha256=identity,
            lag_order=rich.lag_order,
            derivation="validated canonical lag_week_summary_features_z",
        ),
        "hierarchical_daily": _contract(
            representation="hierarchical_daily",
            input_shape=["T", 4, 7, 7],
            feature_order=daily.feature_order,
            source_contract=daily.checkpoint_contract,
            dataset_identity_sha256=identity,
            lag_order=daily.lag_order,
            derivation="reshape validated daily_window_values_z from (T,28,7) to (T,4,7,7)",
        ),
    }
    if len({value["contract_sha256"] for value in contracts.values()}) != 3:
        raise DailyMultiscaleLoaderError("A/B/C representation contracts must be distinct")

    return ABCRepresentationBundle(
        dataset_dir=root.resolve(),
        dataset_identity_sha256=identity,
        lag_order=rich.lag_order,
        train=train,
        validation=validation,
        contracts=contracts,
    )


__all__ = [
    "ABCRepresentationBundle",
    "ABCTrajectoryInputs",
    "ABC_SCHEMA",
    "MEAN_FEATURES",
    "load_abc_representations",
]