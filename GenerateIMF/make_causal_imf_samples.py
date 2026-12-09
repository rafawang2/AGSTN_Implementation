"""Build IMF features without EEMD look-ahead from each original X window.

Every station in every sample is decomposed independently using only its own
``X[window, station, :]`` history. The output has axes (window, station, IMF,
time), and is shared by different forecast horizons through the input start
indices. Full-year IMF files are never read by this program.
Upstream preprocessing of X must be audited separately for future-value use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eemd import eemd_decompose


DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parent.parent / "DataPreprocess" / "data" / "air_quality" / "samples"
MEASUREMENTS = {"pm25": "PM2.5", "so2": "SO2"}


@dataclass(frozen=True)
class SampleInput:
    measurement_code: str
    measurement_name: str
    X: np.ndarray  # (window, station, time), original units
    tau: int
    starts: np.ndarray
    station_ids: np.ndarray
    station_names: np.ndarray
    timestamps: np.ndarray
    counties: np.ndarray | None
    source_tensor: str
    source_files: tuple[Path, ...]
    source_deltas: tuple[int, ...]


def _load_one(path: Path, expected_code: str, tau: int) -> tuple[dict, int]:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "X", "tau", "delta", "input_start_indices", "target_indices",
            "measurement_code", "station_ids", "station_names", "timestamps",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing keys: {sorted(missing)}")
        fields = {key: data[key] for key in required}
        for key in ("measurement_name", "counties", "source_tensor"):
            if key in data:
                fields[key] = data[key]

    X = fields["X"]
    starts = fields["input_start_indices"]
    targets = fields["target_indices"]
    delta = int(fields["delta"])
    if int(fields["tau"]) != tau or delta < 1:
        raise ValueError(f"{path} has a different tau or an invalid delta.")
    if str(fields["measurement_code"].item()) != expected_code:
        raise ValueError(f"{path} has a different measurement code.")
    if X.ndim != 3 or X.shape[2] != tau or X.shape[0] == 0:
        raise ValueError(f"{path} must contain X with shape (windows, stations, {tau}).")
    if X.dtype.kind not in "iuf" or not np.isfinite(X).all():
        raise ValueError(f"{path} contains nonfinite or nonnumeric X values.")
    if starts.shape != (len(X),) or starts.dtype.kind not in "iu":
        raise ValueError(f"{path} has invalid input_start_indices.")
    if not np.array_equal(starts, np.arange(len(X), dtype=starts.dtype)):
        raise ValueError(f"{path} must contain all consecutive windows starting at 0.")
    if targets.shape != starts.shape or not np.array_equal(targets, starts + tau + delta - 1):
        raise ValueError(f"{path} has target indices inconsistent with tau and delta.")
    if fields["station_ids"].shape != (X.shape[1],) or fields["station_names"].shape != (X.shape[1],):
        raise ValueError(f"{path} has station metadata inconsistent with X.")
    if fields["timestamps"].ndim != 1 or int(targets[-1]) >= len(fields["timestamps"]):
        raise ValueError(f"{path} has an invalid complete timestamp axis.")
    if "counties" in fields and fields["counties"].shape != (X.shape[1],):
        raise ValueError(f"{path} has counties inconsistent with X.")
    if len(X) > 1 and not np.array_equal(X[:-1, :, 1:], X[1:, :, :-1]):
        raise ValueError(f"{path} X rows are not consecutive sliding windows.")
    return fields, delta


def load_sample_inputs(samples_dir: Path, measurement: str, tau: int) -> SampleInput:
    """Use the longest X file and verify every other delta shares its windows."""

    if tau < 3:
        raise ValueError("EEMD requires tau >= 3.")
    code = MEASUREMENTS[measurement]
    pattern = re.compile(rf"air_quality_tensor_.+_{measurement}_tau{tau}_delta\d+\.npz$")
    paths = tuple(sorted(path for path in samples_dir.glob("*.npz") if pattern.fullmatch(path.name)))
    if not paths:
        raise FileNotFoundError(f"No {code} tau={tau} original X sample files in {samples_dir}.")
    loaded = [(path, *_load_one(path, code, tau)) for path in paths]
    primary_path, primary, _ = max(loaded, key=lambda item: len(item[1]["X"]))
    for path, fields, _ in loaded:
        for key in ("station_ids", "station_names", "timestamps"):
            if not np.array_equal(fields[key], primary[key]):
                raise ValueError(f"{path} has {key} different from {primary_path}.")
        for key in ("counties", "source_tensor"):
            if key in fields and key in primary and not np.array_equal(fields[key], primary[key]):
                raise ValueError(f"{path} has {key} different from {primary_path}.")
        if not np.array_equal(fields["X"], primary["X"][:len(fields["X"])]):
            raise ValueError(f"{path} X windows do not match {primary_path}.")
    return SampleInput(
        measurement_code=code,
        measurement_name=str(primary.get("measurement_name", primary["measurement_code"]).item()),
        X=np.asarray(primary["X"]),
        tau=tau,
        starts=np.asarray(primary["input_start_indices"], dtype=np.int64),
        station_ids=np.asarray(primary["station_ids"]),
        station_names=np.asarray(primary["station_names"]),
        timestamps=np.asarray(primary["timestamps"]),
        counties=np.asarray(primary["counties"]) if "counties" in primary else None,
        source_tensor=str(primary["source_tensor"].item()) if "source_tensor" in primary else "",
        source_files=paths,
        source_deltas=tuple(delta for _, _, delta in loaded),
    )


def _process_chunk(task: tuple) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    start, station, windows, k, trials, noise_width, seed = task
    features = np.zeros((len(windows), k, windows.shape[1]), dtype=np.float32)
    counts = np.zeros(len(windows), dtype=np.int16)
    residue = np.empty(windows.shape, dtype=np.float32)
    for index, signal in enumerate(windows):
        if np.ptp(signal) == 0:
            residue[index] = signal
            continue
        result = eemd_decompose(signal, trials=trials, noise_width=noise_width, seed=seed)
        counts[index] = result.available_imfs
        keep = min(k, result.available_imfs)
        features[index, :keep] = result.imfs[:keep]
        residue[index] = signal.astype(np.float64) - features[index].sum(axis=0, dtype=np.float64)
    return start, station, features, counts, residue


def compute_causal_samples(
    source: SampleInput,
    *,
    k: int,
    trials: int,
    noise_width: float,
    seed: int,
    workers: int,
    chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return IMF, actual mode count and residue arrays in source window order."""

    if k < 1 or trials < 1 or workers < 1 or chunk_size < 1:
        raise ValueError("k, trials, workers, and chunk_size must be positive.")
    if not np.isfinite(noise_width) or noise_width < 0 or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Invalid noise_width or seed.")
    S, N, tau = source.X.shape
    samples = np.empty((S, N, k, tau), dtype=np.float32)
    counts = np.empty((S, N), dtype=np.int16)
    residues = np.empty((S, N, tau), dtype=np.float32)
    tasks = (
        (start, station, source.X[start:start + chunk_size, station, :], k, trials, noise_width, seed)
        for start in range(0, S, chunk_size)
        for station in range(N)
    )
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = executor.map(_process_chunk, tasks) if executor else map(_process_chunk, tasks)
        next_report = 1000
        for start, station, part, part_counts, part_residue in results:
            stop = start + len(part)
            samples[start:stop, station] = part
            counts[start:stop, station] = part_counts
            residues[start:stop, station] = part_residue
            if station == N - 1 and (stop >= next_report or stop == S):
                print(f"{source.measurement_code}: {stop}/{S} windows", flush=True)
                next_report = stop + 1000
    finally:
        if executor:
            executor.shutdown()
    return samples, counts, residues


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_causal_samples(
    path: Path,
    source: SampleInput,
    samples: np.ndarray,
    counts: np.ndarray,
    residues: np.ndarray,
    *,
    k: int,
    trials: int,
    noise_width: float,
    seed: int,
) -> float:
    """Validate reconstruction, then atomically save one numeric NPZ."""

    S, N, tau = source.X.shape
    if samples.shape != (S, N, k, tau) or counts.shape != (S, N) or residues.shape != (S, N, tau):
        raise ValueError("Causal IMF arrays have inconsistent shapes.")
    if not np.isfinite(samples).all() or not np.isfinite(residues).all():
        raise ValueError("Causal IMF arrays contain nonfinite values.")
    error = float(np.max(np.abs(
        samples.sum(axis=2, dtype=np.float64) + residues.astype(np.float64)
        - source.X.astype(np.float64)
    )))
    if error > 1e-4:
        raise ValueError(f"IMF plus residue does not reconstruct X: max error={error}.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        metadata = {
            "samples": samples,
            "residue": residues,
            "original_imf_counts": counts,
            "imf_mask": np.arange(k)[None, None, :] < counts[:, :, None],
            "tau": np.int32(tau),
            "k": np.int32(k),
            "axis_order": np.asarray(["window", "station", "imf", "time"]),
            "measurement_code": np.asarray(source.measurement_code),
            "measurement_name": np.asarray(source.measurement_name),
            "imf_source_mode": np.asarray("causal_window"),
            "decomposition_history_steps": np.int32(tau),
            "input_start_indices": source.starts,
            "input_end_indices": source.starts + tau - 1,
            "station_ids": source.station_ids,
            "station_names": source.station_names,
            "timestamps": source.timestamps,
            "trials": np.int32(trials),
            "noise_width": np.float64(noise_width),
            "seed": np.uint64(seed),
            "seed_strategy": np.asarray("fixed_for_each_window_and_station"),
            "source_sample_files": np.asarray([str(p.resolve()) for p in source.source_files]),
            "source_sample_sha256": np.asarray([_sha256(p) for p in source.source_files]),
            "source_sample_deltas": np.asarray(source.source_deltas, dtype=np.int32),
            "source_tensor": np.asarray(source.source_tensor),
            "max_reconstruction_error": np.float64(error),
        }
        if source.counties is not None:
            metadata["counties"] = source.counties
        np.savez_compressed(temporary, **metadata)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--measurement", choices=("all", *MEASUREMENTS), default="all")
    parser.add_argument("--tau", type=int, default=6)
    parser.add_argument("--k", type=int, default=3, help="Fixed IMF feature count (default: 3)")
    parser.add_argument("--trials", type=int, default=20, help="EEMD ensemble trials (default: 20)")
    parser.add_argument("--noise-width", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing causal NPZ files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.k < 1 or args.trials < 1 or args.workers < 1 or args.chunk_size < 1:
        raise ValueError("k, trials, workers, and chunk-size must be positive.")
    if not 0 <= args.seed <= 2**32 - 1 or not np.isfinite(args.noise_width) or args.noise_width < 0:
        raise ValueError("Invalid seed or noise-width.")
    selected = MEASUREMENTS if args.measurement == "all" else (args.measurement,)
    prepared = []
    for measurement in selected:
        source = load_sample_inputs(args.samples_dir, measurement, args.tau)
        output = args.samples_dir / f"imf_samples_{measurement}_tau{args.tau}_k{args.k}.npz"
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"{output} exists; use --overwrite to replace it.")
        prepared.append((source, output))

    for source, output in prepared:
        print(
            f"Decomposing {source.measurement_code}: X={source.X.shape}, "
            f"k={args.k}, trials={args.trials}, workers={args.workers}", flush=True
        )
        samples, counts, residues = compute_causal_samples(
            source,
            k=args.k,
            trials=args.trials,
            noise_width=args.noise_width,
            seed=args.seed,
            workers=args.workers,
            chunk_size=args.chunk_size,
        )
        error = save_causal_samples(
            output, source, samples, counts, residues,
            k=args.k, trials=args.trials, noise_width=args.noise_width, seed=args.seed,
        )
        print(json.dumps({
            "output": str(output.resolve()),
            "samples_shape": list(samples.shape),
            "max_actual_imfs": int(counts.max()),
            "max_reconstruction_error": error,
        }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

