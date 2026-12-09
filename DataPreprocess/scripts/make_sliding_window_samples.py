"""Build sliding-window (X, Y) samples from make_air_quality_tensor.py outputs.

For a window starting at s, X = values[:, s:s+tau] and the single target is
Y = values[:, s+tau+delta-1:s+tau+delta]. Windows advance one time step.
Each measurement and delta is saved separately so X has shape (S, N, tau)
and Y has shape (S, N, 1). ``samples`` is a one-dimensional object array of
actual (X, Y) tuples, with independent numeric arrays for each sample.
Load this field with np.load(..., allow_pickle=True), then unpack samples[i].

Run from any directory::

    python /path/to/DataPreprocess/scripts/make_sliding_window_samples.py

Settings come from DataPreprocess/sliding_window_config.json by default.
Paths inside a config file are relative to that file's directory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "sliding_window_config.json"


@dataclass(frozen=True)
class SlidingWindowConfig:
    input_path: Path
    output_dir: Path
    tau: int
    deltas: tuple[int, ...]


def positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 必須是大於等於 1 的整數。")
    return value


def load_config(path: Path = DEFAULT_CONFIG) -> SlidingWindowConfig:
    path = path.resolve()
    with path.open(encoding="utf-8-sig") as stream:
        settings = json.load(stream)
    if not isinstance(settings, dict):
        raise ValueError("參數檔最外層必須是 JSON 物件。")
    unknown = set(settings) - {"input", "output_dir", "tau", "delta"}
    if unknown:
        raise ValueError("參數檔包含未知設定：" + ", ".join(sorted(unknown)))

    def config_path(name: str) -> Path:
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} 必須是非空的路徑字串。")
        return (path.parent / value).resolve()

    tau = positive_integer(settings.get("tau", 6), "tau")
    raw_deltas = settings.get("delta", [1, 5])
    if type(raw_deltas) is int:
        raw_deltas = [raw_deltas]
    if not isinstance(raw_deltas, list) or not raw_deltas:
        raise ValueError("delta 必須是正整數或非空的正整數陣列，例如 [1, 5]。")
    deltas = tuple(positive_integer(value, "delta") for value in raw_deltas)
    if len(set(deltas)) != len(deltas):
        raise ValueError("delta 不可包含重複的跨度。")
    return SlidingWindowConfig(config_path("input"), config_path("output_dir"), tau, deltas)


def load_tensor(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Normalize combined (M, N, T) and per-measurement (N, T) NPZ files."""
    with np.load(path, allow_pickle=False) as bundle:
        if "values" not in bundle:
            raise ValueError("輸入 NPZ 缺少 values。")
        values = bundle["values"]
        if values.ndim not in (2, 3) or any(size == 0 for size in values.shape):
            raise ValueError("values 必須是非空的 (N, T) 或 (M, N, T) 張量。")
        if not (np.issubdtype(values.dtype, np.integer)
                or np.issubdtype(values.dtype, np.floating)):
            raise ValueError("values 必須包含實數數值。")
        single_measurement = values.ndim == 2
        if single_measurement:
            values = values[np.newaxis, ...]
        code_key = "measurement_code" if single_measurement else "measurement_codes"
        required = {code_key, "station_ids", "timestamps"}
        missing = required - set(bundle.files)
        if missing:
            raise ValueError("輸入 NPZ 缺少欄位：" + ", ".join(sorted(missing)))
        metadata = {
            "measurement_codes": bundle[code_key].reshape(-1),
            "station_ids": bundle["station_ids"],
            "timestamps": bundle["timestamps"],
        }
        name_key = "measurement_name" if single_measurement else "measurement_names"
        metadata["measurement_names"] = (
            bundle[name_key].reshape(-1) if name_key in bundle
            else metadata["measurement_codes"].copy()
        )
        for key in ("station_names", "counties"):
            if key in bundle:
                metadata[key] = bundle[key]

    measurements, stations, time_steps = values.shape
    expected_lengths = {
        "measurement_codes": measurements, "measurement_names": measurements,
        "station_ids": stations, "station_names": stations, "counties": stations,
        "timestamps": time_steps,
    }
    for key, length in expected_lengths.items():
        if key in metadata and metadata[key].shape != (length,):
            raise ValueError(f"{key} 必須是一維陣列，長度須為 {length}。")
    return values, metadata


def make_sliding_windows(
    values: np.ndarray, tau: int, delta: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return X (S, N, tau) and Y (S, N, 1), preserving dtype and NaNs."""
    positive_integer(tau, "tau")
    positive_integer(delta, "delta")
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("單一測項 values 必須是 (N, T) 張量，且至少包含一個測站。")
    sample_count = values.shape[1] - tau - delta + 1
    if sample_count < 1:
        raise ValueError(
            f"時間步不足：T={values.shape[1]}，tau={tau}、delta={delta} "
            f"至少需要 {tau + delta} 個時間步。"
        )
    windows = np.lib.stride_tricks.sliding_window_view(values, tau, axis=1)
    X = windows[:, :sample_count, :].transpose(1, 0, 2)
    Y = values[:, tau + delta - 1:].T[:, :, np.newaxis]
    return X, Y


def generate_samples(config: SlidingWindowConfig) -> list[Path]:
    values, metadata = load_tensor(config.input_path)
    # Validate every horizon before writing files, including a too-long delta.
    positive_integer(config.tau, "tau")
    for delta in config.deltas:
        positive_integer(delta, "delta")
        if values.shape[-1] < config.tau + delta:
            raise ValueError(
                f"時間步不足：T={values.shape[-1]}，tau={config.tau}、delta={delta} "
                f"至少需要 {config.tau + delta} 個時間步。"
            )

    codes = metadata["measurement_codes"].astype(str).tolist()
    stems = [re.sub(r"[^a-z0-9]", "", code.lower()) for code in codes]
    if any(not stem for stem in stems) or len(set(stems)) != len(stems):
        raise ValueError("測項代碼必須可轉為非空且不重複的檔名。")
    shared_metadata = {
        key: value for key, value in metadata.items()
        if key not in {"measurement_codes", "measurement_names"}
    }
    output_paths: list[Path] = []
    config.output_dir.mkdir(parents=True, exist_ok=True)
    for measurement_index, (code, stem) in enumerate(zip(codes, stems)):
        output_stem = config.input_path.stem
        if not output_stem.lower().endswith(f"_{stem}"):
            output_stem += f"_{stem}"
        for delta in config.deltas:
            X, Y = make_sliding_windows(values[measurement_index], config.tau, delta)
            samples = np.empty(len(X), dtype=object)
            for index in range(len(X)):
                # Independent copies let preprocessing change one sample's X
                # without changing its label or overlapping input windows.
                samples[index] = (X[index].copy(), Y[index].copy())
            starts = np.arange(len(samples), dtype=np.int64)
            targets = starts + config.tau + delta - 1
            output_path = config.output_dir / (
                f"{output_stem}_tau{config.tau}_delta{delta}.npz"
            )
            np.savez_compressed(
                output_path,
                samples=samples, X=X, Y=Y,
                tau=np.asarray(config.tau), delta=np.asarray(delta),
                input_start_indices=starts, target_indices=targets,
                measurement_code=np.asarray(code),
                measurement_name=metadata["measurement_names"][measurement_index],
                source_tensor=np.asarray(str(config.input_path.resolve())),
                **shared_metadata,
            )
            print(f"{output_path}: samples={samples.shape}, X={X.shape}, Y={Y.shape}")
            output_paths.append(output_path)
    return output_paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="將空氣品質 tensor 以滑動視窗轉成各測項／delta 的 (X, Y) 樣本 NPZ。"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help=f"外部 JSON 參數檔；預設：{DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="覆寫參數檔中的輸入 NPZ；run_preprocess.py 會傳入最後建立的 tensor。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="覆寫參數檔中的樣本輸出資料夾。",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        overrides = {}
        if args.input is not None:
            overrides["input_path"] = args.input.resolve()
        if args.output_dir is not None:
            overrides["output_dir"] = args.output_dir.resolve()
        if overrides:
            config = replace(config, **overrides)
        generate_samples(config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
