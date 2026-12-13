"""Shared training/evaluation routines and experiment file formats."""

from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .dataset import SampleBundle, ValueScaler
from .model.AGCRN import AGCRN
from .ranking_metrics import save_ranking_metrics


CHECKPOINT_VERSION = 1


def timestamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        requested = "cuda:0"
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, cuda or cuda:<index>.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use --device cpu or auto.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable.")
        torch.cuda.set_device(device)
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def jsonable(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: Path, value: dict) -> None:
    Path(path).write_text(
        json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )


def build_model(model_kwargs: dict, *, initialize: bool = False) -> AGCRN:
    model = AGCRN(argparse.Namespace(**model_kwargs))
    if initialize:
        # Match the original AGCRN Run.py parameter initialization.
        for parameter in model.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)
    return model


def split_manifest(data: SampleBundle, splits: dict) -> dict:
    manifest = {}
    for name, indices in splits.items():
        targets = data.target_indices[indices]
        manifest[name] = {
            "samples": len(indices), "first_target_index": int(targets[0]),
            "last_target_index": int(targets[-1]),
            "first_target_time": str(data.timestamps[targets[0]]),
            "last_target_time": str(data.timestamps[targets[-1]]),
        }
    return manifest


def save_splits(run_dir: Path, data: SampleBundle, splits: dict) -> None:
    np.savez_compressed(
        run_dir / "split_indices.npz", **splits, target_indices=data.target_indices,
        input_start_indices=data.input_start_indices, timestamps=data.timestamps,
        station_ids=data.station_ids, station_names=data.station_names,
    )


def load_saved_splits(run_dir: Path, data: SampleBundle, manifest: dict, expected_sha256: str) -> dict:
    """Restore original sample rows; evaluation never repartitions the data."""
    split_bytes = (run_dir / "split_indices.npz").read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != expected_sha256:
        raise ValueError("Saved split SHA-256 does not match the trained checkpoint.")
    metadata = ("target_indices", "input_start_indices", "timestamps", "station_ids", "station_names")
    required = {"train", "val", "test", *metadata}
    with np.load(io.BytesIO(split_bytes), allow_pickle=False) as archive:
        if not required.issubset(archive.files):
            raise ValueError("Saved split file is missing sample metadata or split indices.")
        saved = {name: archive[name] for name in required}
    for name in metadata:
        if not np.array_equal(saved[name], getattr(data, name)):
            raise ValueError(f"Saved split {name} does not match the current dataset.")
    S = len(data.X_raw)
    splits = {}
    for name in ("train", "val", "test"):
        indices = saved[name]
        if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu":
            raise ValueError(f"Saved {name} indices must be nonempty 1D integers.")
        if (indices < 0).any() or (indices >= S).any() or len(np.unique(indices)) != len(indices):
            raise ValueError(f"Saved {name} indices contain duplicates or out-of-range values.")
        indices = indices.astype(np.int64)
        if (np.diff(data.target_indices[indices]) <= 0).any():
            raise ValueError(f"Saved {name} indices are not in target-time order.")
        splits[name] = indices
    combined = np.concatenate(list(splits.values()))
    if len(combined) != S or len(np.unique(combined)) != S:
        raise ValueError("Saved splits overlap or do not cover the original dataset.")
    if not (data.target_indices[splits["train"][-1]] < data.target_indices[splits["val"][0]]
            and data.target_indices[splits["val"][-1]] < data.target_indices[splits["test"][0]]):
        raise ValueError("Saved split boundaries are not chronological.")
    if split_manifest(data, splits) != manifest:
        raise ValueError("Saved splits do not match the checkpoint split manifest.")
    return splits


def run_epoch(
    model, loader, device, scaler: ValueScaler, *, phase: str, loss_name: str = "mae",
    optimizer=None, grad_clip: float | None = None, debug: bool = False,
    collect_predictions: bool = False,
) -> dict:
    """Predict original-unit (B,N,1) targets, with element-weighted metrics."""
    training = optimizer is not None
    model.train(training)
    squared_error = absolute_error = loss_sum = 0.0
    elements = samples = 0
    station_squared = np.zeros(model.num_node, dtype=np.float64)
    station_absolute = np.zeros_like(station_squared)
    predictions, targets, gradient_norms = [], [], []
    if loss_name not in {"mae", "mse"}:
        raise ValueError("loss must be mae or mse.")
    for batch_index, (X, Y) in enumerate(loader):
        X, Y = X.to(device, non_blocking=device.type == "cuda"), Y.to(device, non_blocking=device.type == "cuda")
        if debug and batch_index == 0:
            print(f"[{phase}] X={tuple(X.shape)} Y={tuple(Y.shape)} device={device}", flush=True)
        anomaly_context = torch.autograd.detect_anomaly() if debug and training else contextlib.nullcontext()
        try:
            with torch.set_grad_enabled(training), anomaly_context:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                normalized = model(X)
                if normalized.shape != (len(Y), 1, Y.shape[1], 1):
                    raise ValueError(f"Model output {tuple(normalized.shape)} must be (B,1,N,1).")
                prediction = scaler.inverse_tensor(normalized[:, 0])
                loss_function = nn.functional.l1_loss if loss_name == "mae" else nn.functional.mse_loss
                loss = loss_function(prediction, Y)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Loss is NaN/Inf.")
                if training:
                    loss.backward()
                    if debug:
                        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
                        if missing:
                            raise RuntimeError(f"Missing gradients: {missing}")
                    norm = nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip if grad_clip is not None else float("inf"),
                        error_if_nonfinite=True,
                    )
                    gradient_norms.append(float(norm))
                    optimizer.step()
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise RuntimeError(f"{phase} batch {batch_index} failed: {exc}") from exc
        error = prediction.detach().double() - Y.detach().double()
        station_squared += error.square().sum(dim=(0, 2)).cpu().numpy()
        station_absolute += error.abs().sum(dim=(0, 2)).cpu().numpy()
        elements += Y.numel()
        samples += len(Y)
        loss_sum += float(loss.detach()) * Y.numel()
        if collect_predictions:
            predictions.append(prediction.detach().cpu().numpy())
            targets.append(Y.detach().cpu().numpy())
    if not elements:
        raise ValueError(f"{phase} DataLoader is empty.")
    squared_error, absolute_error = float(station_squared.sum()), float(station_absolute.sum())
    metrics = {
        "loss": loss_sum / elements, "mse": squared_error / elements,
        "mae": absolute_error / elements, "rmse": float(np.sqrt(squared_error / elements)),
        "samples": samples, "station_mae": (station_absolute / samples).tolist(),
        "station_rmse": np.sqrt(station_squared / samples).tolist(),
        "grad_norm": float(np.mean(gradient_norms)) if gradient_norms else None,
    }
    if collect_predictions:
        metrics.update(y_pred=np.concatenate(predictions), y_true=np.concatenate(targets))
    return metrics


def save_test_results(output_dir: Path, data: SampleBundle, indices: np.ndarray, result: dict) -> dict:
    """Use AGSTN_custom's prediction shapes, CSV columns and metric definitions."""
    target_indices = data.target_indices[indices]
    target_times = data.timestamps[target_indices]
    np.savez_compressed(
        output_dir / "test_predictions.npz", y_pred=result["y_pred"], y_true=result["y_true"],
        sample_indices=indices, input_start_indices=data.input_start_indices[indices],
        target_indices=target_indices, target_timestamps=target_times,
        station_ids=data.station_ids, station_names=data.station_names,
        measurement_code=np.asarray(data.measurement_code), delta=np.int32(data.delta), tau=np.int32(data.tau),
    )
    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target_time", "target_index", "sample_index", "station_id", "station_name", "y_true", "y_pred"])
        for row, q in enumerate(indices):
            for station, station_id in enumerate(data.station_ids):
                writer.writerow([target_times[row], int(target_indices[row]), int(q), station_id,
                                 data.station_names[station], float(result["y_true"][row, station, 0]),
                                 float(result["y_pred"][row, station, 0])])
    ranking = save_ranking_metrics(
        output_dir, result["y_true"], result["y_pred"], sample_indices=indices,
        target_indices=target_indices, target_timestamps=target_times, station_ids=data.station_ids,
    )
    return {
        "measurement_code": data.measurement_code, "delta": data.delta, "tau": data.tau,
        "test_mse": result["mse"], "test_mae": result["mae"], "test_rmse": result["rmse"],
        "test_samples": result["samples"], "test_first_target_time": str(target_times[0]),
        "test_last_target_time": str(target_times[-1]), **ranking,
        "station_metrics": [{"station_id": str(station_id), "station_name": str(data.station_names[i]),
                             "mae": result["station_mae"][i], "rmse": result["station_rmse"][i]}
                            for i, station_id in enumerate(data.station_ids)],
    }
