"""Load the project's X/Y samples and adapt them to AGCRN's axis order.

The sample contract and target-time split match AGSTN_custom.  AGCRN uses the
original observations directly; no IMF file or precomputed graph is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "DataPreprocess/data/air_quality/samples"
MEASUREMENTS = {"pm25": "PM2.5", "so2": "SO2"}


@dataclass(frozen=True)
class SampleBundle:
    X_raw: np.ndarray                 # (S, N, tau), original units
    Y: np.ndarray                     # (S, N, 1), one target at fixed delta
    input_start_indices: np.ndarray
    target_indices: np.ndarray
    station_ids: np.ndarray
    station_names: np.ndarray
    timestamps: np.ndarray
    measurement_code: str
    tau: int
    delta: int
    provenance: dict


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float32(values: np.ndarray, name: str) -> np.ndarray:
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values after float32 conversion.")
    return result


def load_samples(
    xy_path: Path, *, expected_measurement: str | None = None,
    expected_tau: int | None = None, expected_delta: int | None = None,
) -> SampleBundle:
    """Read numeric X/Y and metadata without unpickling the object 'samples'."""
    xy_path = Path(xy_path).resolve()
    source_bytes = xy_path.read_bytes()
    required = {
        "X", "Y", "tau", "delta", "measurement_code", "station_ids",
        "station_names", "timestamps", "input_start_indices", "target_indices",
    }
    with np.load(io.BytesIO(source_bytes), allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{xy_path.name} is missing fields: {sorted(missing)}")
        fields = {key: archive[key] for key in required}
    for name in ("tau", "delta"):
        value = fields[name]
        if value.ndim != 0 or value.dtype.kind not in "iu" or int(value) < 1:
            raise ValueError(f"{name} must be a positive integer scalar.")
    tau, delta = int(fields["tau"]), int(fields["delta"])
    if fields["measurement_code"].ndim != 0:
        raise ValueError("measurement_code must be a scalar.")
    code = str(fields["measurement_code"].item())
    for name, actual, expected in (
        ("measurement_code", code, expected_measurement),
        ("tau", tau, expected_tau), ("delta", delta, expected_delta),
    ):
        if expected is not None and actual != expected:
            raise ValueError(f"X/Y {name}={actual!r} does not match requested {expected!r}.")
    X, Y = _float32(fields["X"], "X"), _float32(fields["Y"], "Y")
    if X.ndim != 3 or min(X.shape) == 0 or X.shape[2] != tau:
        raise ValueError("X must have nonempty shape (S,N,tau).")
    S, N, _ = X.shape
    if Y.shape != (S, N, 1):
        raise ValueError(f"Y must have shape {(S, N, 1)}; got {Y.shape}.")
    if (X < 0).any() or (Y < 0).any():
        raise ValueError("Air-quality X/Y concentrations must be nonnegative.")
    indices = {}
    for name in ("input_start_indices", "target_indices"):
        values = fields[name]
        if values.shape != (S,) or values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer array with shape ({S},).")
        if (values < 0).any() or len(np.unique(values)) != S:
            raise ValueError(f"{name} must contain unique nonnegative indices.")
        indices[name] = values.astype(np.int64)
    starts, targets = indices["input_start_indices"], indices["target_indices"]
    if not np.array_equal(targets, starts + tau + delta - 1):
        raise ValueError("target_indices disagree with input_start_indices, tau and delta.")
    station_ids, station_names = fields["station_ids"].astype(str), fields["station_names"].astype(str)
    if station_ids.shape != (N,) or station_names.shape != (N,) or len(np.unique(station_ids)) != N:
        raise ValueError("Station metadata must match N and have unique station_ids.")
    timestamps = fields["timestamps"].astype(str)
    if timestamps.ndim != 1 or not len(timestamps) or targets.max() >= len(timestamps):
        raise ValueError("timestamps do not cover all target_indices.")
    try:
        times = [datetime.fromisoformat(stamp) for stamp in timestamps]
        ordered = all(later > earlier for earlier, later in zip(times, times[1:]))
    except (ValueError, TypeError) as exc:
        raise ValueError("timestamps must contain comparable ISO dates.") from exc
    if not ordered:
        raise ValueError("timestamps must be strictly increasing.")
    provenance = {"xy_path": str(xy_path), "xy_sha256": hashlib.sha256(source_bytes).hexdigest()}
    return SampleBundle(X, Y, starts, targets, station_ids, station_names, timestamps, code, tau, delta, provenance)


def split_by_target_time(
    data: SampleBundle, train_ratio: float = 0.7, val_ratio: float = 0.1,
) -> dict[str, np.ndarray]:
    """Use exactly AGSTN_custom's chronological sample allocation."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")
    order = np.argsort(data.target_indices, kind="stable")
    train_end = int(len(order) * train_ratio)
    val_end = train_end + int(len(order) * val_ratio)
    if not 0 < train_end < val_end < len(order):
        raise ValueError("Not enough samples for nonempty train/validation/test splits.")
    return {"train": order[:train_end], "val": order[train_end:val_end], "test": order[val_end:]}


@dataclass(frozen=True)
class ValueScaler:
    """Per-station standardization, saved as plain lists in best.pt.

    Fit on unique historical times from training X only.  Repeated overlapping
    windows do not reweight a time point, and validation/test never fit a scaler.
    """
    name: str
    mean: np.ndarray                 # (N,)
    std: np.ndarray                  # (N,)
    fit_time_count: int = 0

    @classmethod
    def fit(cls, data: SampleBundle, train_indices: np.ndarray, name: str = "std") -> ValueScaler:
        N = data.X_raw.shape[1]
        if name == "none":
            return cls(name, np.zeros(N, dtype=np.float32), np.ones(N, dtype=np.float32))
        if name != "std":
            raise ValueError("normalizer must be std or none.")
        time_indices = data.input_start_indices[train_indices, None] + np.arange(data.tau)
        _, unique_positions = np.unique(time_indices.ravel(), return_index=True)
        observations = data.X_raw[train_indices].transpose(0, 2, 1).reshape(-1, N)[unique_positions].astype(np.float64)
        mean, std = observations.mean(axis=0), observations.std(axis=0)
        std = np.where(std == 0, 1.0, std)
        return cls(name, mean.astype(np.float32), std.astype(np.float32), len(observations))

    def state_dict(self) -> dict:
        return {"name": self.name, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "fit_source": "train_X_unique_times", "fit_time_count": self.fit_time_count}

    @classmethod
    def from_state_dict(cls, state: dict, num_nodes: int) -> ValueScaler:
        if not isinstance(state, dict) or state.get("name") not in {"std", "none"}:
            raise ValueError("Checkpoint scaler must specify std or none.")
        mean = np.asarray(state.get("mean"), dtype=np.float32)
        std = np.asarray(state.get("std"), dtype=np.float32)
        if mean.shape != (num_nodes,) or std.shape != (num_nodes,):
            raise ValueError("Checkpoint scaler shape does not match num_nodes.")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Checkpoint scaler must have finite means and positive finite standard deviations.")
        if state["name"] == "none" and (np.any(mean != 0) or np.any(std != 1)):
            raise ValueError("A none scaler must be the identity transform.")
        return cls(state["name"], mean, std, int(state.get("fit_time_count", 0)))

    def inverse_tensor(self, prediction: torch.Tensor) -> torch.Tensor:
        # prediction: (B,N,1). Use the same stored parameters on CPU and CUDA.
        mean = torch.as_tensor(self.mean, device=prediction.device, dtype=prediction.dtype)[None, :, None]
        std = torch.as_tensor(self.std, device=prediction.device, dtype=prediction.dtype)[None, :, None]
        return prediction * std + mean


class AGCRNDataset(Dataset):
    """CPU tensors: normalized X=(S,tau,N,1), original-unit Y=(S,N,1)."""

    def __init__(self, data: SampleBundle, sample_indices: np.ndarray, scaler: ValueScaler):
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64).copy()
        if self.sample_indices.ndim != 1 or not len(self.sample_indices):
            raise ValueError("Dataset sample_indices must be a nonempty 1D array.")
        if (self.sample_indices < 0).any() or (self.sample_indices >= len(data.X_raw)).any():
            raise ValueError("Dataset sample_indices are out of range.")
        X = data.X_raw[self.sample_indices].transpose(0, 2, 1)[..., None]
        normalized = (X - scaler.mean[None, None, :, None]) / scaler.std[None, None, :, None]
        self.X = torch.from_numpy(_float32(normalized, "normalized X"))
        self.Y = torch.from_numpy(data.Y[self.sample_indices].copy())

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, index):
        return self.X[index], self.Y[index]
