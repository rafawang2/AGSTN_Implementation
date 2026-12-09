"""Decompose each station's full-year PM2.5 and SO2 series into EEMD IMFs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .eemd import EEMDResult, eemd_decompose


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "DataPreprocess" / "data" / "air_quality" / "processed"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent
MEASUREMENTS = {
    "pm25": ("PM2.5", "PM25_IMF"),
    "so2": ("SO2", "SO2_IMF"),
}


def load_year(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Read and validate a complete, hourly station-by-time tensor."""

    with np.load(path, allow_pickle=False) as archive:
        required = {"values", "timestamps", "station_ids", "station_names"}
        if not required.issubset(archive.files):
            raise ValueError(f"{path} is missing keys: {sorted(required - set(archive.files))}")
        values = np.asarray(archive["values"], dtype=np.float64)
        timestamps = np.asarray(archive["timestamps"], dtype=str)
        station_ids = [str(value) for value in archive["station_ids"]]
        station_names = [str(value) for value in archive["station_names"]]

    if values.ndim != 2 or values.shape[1] != 8760:
        raise ValueError(f"Expected (stations, 8760) data in {path}; got {values.shape}.")
    if len(station_ids) != values.shape[0] or len(station_names) != values.shape[0]:
        raise ValueError(f"Station metadata length does not match the values in {path}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains missing or infinite values; repair them first.")
    if len(set(station_ids)) != len(station_ids) or len(set(station_names)) != len(station_names):
        raise ValueError(f"{path} contains duplicate station IDs or names.")
    if any(not name or any(char in name for char in '<>:"/\\|?*') for name in station_names):
        raise ValueError(f"{path} contains an invalid station filename.")
    if timestamps.shape != (8760,):
        raise ValueError(f"Expected 8760 timestamps in {path}; got {timestamps.shape}.")
    try:
        times = [datetime.fromisoformat(value) for value in timestamps]
    except ValueError as exc:
        raise ValueError(f"{path} contains an invalid ISO timestamp.") from exc
    one_hour = timedelta(hours=1)
    if any(later - earlier != one_hour for earlier, later in zip(times, times[1:])):
        raise ValueError(f"Timestamps in {path} are not consecutive hours.")
    return values, timestamps, station_ids, station_names


def save_station(
    path: Path,
    result: EEMDResult,
    *,
    timestamps: np.ndarray,
    station_id: str,
    station_name: str,
    measurement: str,
    source: Path,
) -> None:
    """Atomically write one station's original series and decomposition."""

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(
            temporary,
            signal=result.signal,
            imfs=result.imfs,
            residue=result.residue,
            timestamps=timestamps,
            station_id=np.str_(station_id),
            station_name=np.str_(station_name),
            measurement=np.str_(measurement),
            source_file=np.str_(str(source)),
            available_imfs=np.int64(result.available_imfs),
            trials=np.int64(result.trials),
            noise_width=np.float64(result.noise_width),
            seed=np.uint64(result.seed),
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--noise-width", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing station NPZ files")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sources = {}
    for key, (measurement, directory) in MEASUREMENTS.items():
        source = args.data_dir / f"air_quality_tensor_2025_{key}.npz"
        values, timestamps, station_ids, station_names = load_year(source)
        sources[key] = (measurement, directory, source, values, timestamps, station_ids, station_names)

    planned = [
        args.output_root / directory / f"{name}_IMF.npz"
        for _, directory, _, _, _, _, names in sources.values()
        for name in names
    ]
    existing = [path for path in planned if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"{len(existing)} output file(s) already exist; use --overwrite to replace them."
        )

    summary = []
    for measurement, directory, source, values, timestamps, station_ids, station_names in sources.values():
        output_dir = args.output_root / directory
        output_dir.mkdir(parents=True, exist_ok=True)
        for station_id, station_name, signal in zip(station_ids, station_names, values):
            result = eemd_decompose(
                signal, trials=args.trials, noise_width=args.noise_width, seed=args.seed
            )
            output = output_dir / f"{station_name}_IMF.npz"
            save_station(
                output,
                result,
                timestamps=timestamps,
                station_id=station_id,
                station_name=station_name,
                measurement=measurement,
                source=source.resolve(),
            )
            row = {
                "measurement": measurement,
                "station_id": station_id,
                "station_name": station_name,
                "imfs": result.available_imfs,
                "samples": int(signal.size),
                "output": str(output.resolve()),
            }
            summary.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    print(json.dumps({"files_written": len(summary), "stations": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

