"""Combine full-year station IMFs into retrospective sliding windows.

These features incorporate future observations through full-year EEMD. Do not
use them for forecasting; use GenerateIMF.make_causal_imf_samples instead.

PM2.5 and SO2 are independent datasets. Each dataset chooses its own k:
null keeps every IMF and zero-pads stations to that dataset's maximum count;
an explicit positive k selects the first k IMFs and pads missing rows.

All T-tau+1 history windows are saved. Use an (X, Y) sample file's
input_start_indices to select its matching IMF windows.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from make_sliding_window_samples import (
    SlidingWindowConfig, load_config as load_sliding_config, load_tensor, positive_integer,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "imf_sliding_window_config.json"


@dataclass(frozen=True)
class IMFDatasetConfig:
    measurement: str
    input_dir: Path
    k: int | None


@dataclass(frozen=True)
class IMFWindowConfig:
    sliding: SlidingWindowConfig
    datasets: tuple[IMFDatasetConfig, ...]


def load_config(path: Path = DEFAULT_CONFIG) -> IMFWindowConfig:
    path = path.resolve()
    with path.open(encoding="utf-8-sig") as stream:
        settings = json.load(stream)
    if not isinstance(settings, dict) or set(settings) != {"sliding_window_config", "datasets"}:
        raise ValueError("IMF 參數檔必須包含 sliding_window_config 與 datasets。")
    sliding_path = settings["sliding_window_config"]
    if not isinstance(sliding_path, str) or not sliding_path.strip():
        raise ValueError("sliding_window_config 必須是非空的路徑字串。")
    sliding = load_sliding_config(path.parent / sliding_path)
    datasets = settings["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets 必須是以測項為鍵的非空 JSON 物件。")
    sources = []
    for measurement, options in datasets.items():
        if not isinstance(options, dict) or set(options) - {"input_dir", "k"}:
            raise ValueError(f"datasets.{measurement} 僅接受 input_dir 與 k。")
        directory = options.get("input_dir")
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(f"datasets.{measurement}.input_dir 必須是非空的路徑字串。")
        k = options.get("k")
        if k is not None:
            positive_integer(k, f"datasets.{measurement}.k")
        sources.append(IMFDatasetConfig(measurement, (path.parent / directory).resolve(), k))
    stems = [re.sub(r"[^a-z0-9]", "", source.measurement.lower()) for source in sources]
    if any(not stem for stem in stems) or len(set(stems)) != len(stems):
        raise ValueError("測項代碼必須可轉為非空且不重複的檔名。")
    return IMFWindowConfig(sliding, tuple(sources))


def load_station_imfs(
    dataset: IMFDatasetConfig, reference: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load and pad one dataset, following the reference tensor's station order."""
    paths = sorted(dataset.input_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"{dataset.input_dir} 中找不到測站 IMF NPZ。")
    station_ids = reference["station_ids"].astype(str).tolist()
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("參考 tensor 的 station_ids 不可重複。")
    timestamps = reference["timestamps"]
    stations = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            required = {"imfs", "station_id", "station_name", "measurement", "timestamps"}
            if not required.issubset(data.files):
                raise ValueError(f"{path} 缺少欄位：{', '.join(sorted(required - set(data.files)))}")
            for key in ("station_id", "station_name", "measurement"):
                if data[key].shape != ():
                    raise ValueError(f"{path} 的 {key} 必須是單一值。")
            station_id = str(data["station_id"].item())
            if station_id not in station_ids:
                continue
            if station_id in stations:
                raise ValueError(f"{dataset.measurement} 有重複測站：{station_id}")
            if str(data["measurement"].item()) != dataset.measurement:
                raise ValueError(f"{path} 的測項與 {dataset.measurement} 不符。")
            imfs = data["imfs"]
            if imfs.ndim != 2 or imfs.shape[1] != len(timestamps):
                raise ValueError(f"{path} 的 imfs 必須是 (k, {len(timestamps)})，目前為 {imfs.shape}。")
            if not (np.issubdtype(imfs.dtype, np.integer)
                    or np.issubdtype(imfs.dtype, np.floating)) or not np.isfinite(imfs).all():
                raise ValueError(f"{path} 的 imfs 必須是有限實數陣列。")
            if not np.array_equal(data["timestamps"].astype(str), timestamps.astype(str)):
                raise ValueError(f"{path} 的時間軸與參考 tensor 不一致。")
            name = str(data["station_name"].item())
            stations[station_id] = (imfs, name, path)
    missing = [station_id for station_id in station_ids if station_id not in stations]
    if missing:
        raise ValueError(f"{dataset.measurement} 缺少測站 IMF：{', '.join(missing)}")
    ordered = [stations[station_id] for station_id in station_ids]
    counts = np.asarray([imfs.shape[0] for imfs, _, _ in ordered], dtype=np.int64)
    k = int(counts.max()) if dataset.k is None else positive_integer(dataset.k, "k")
    if k < 1:
        raise ValueError(f"{dataset.measurement} 沒有可用的 IMF；可指定正整數 k 補零。")
    dtype = np.result_type(*[imfs.dtype for imfs, _, _ in ordered])
    combined = np.zeros((len(station_ids), k, len(timestamps)), dtype=dtype)
    for index, (imfs, _, _) in enumerate(ordered):
        kept = min(k, imfs.shape[0])
        combined[index, :kept] = imfs[:kept]
    names = np.asarray([name for _, name, _ in ordered])
    if "station_names" in reference and not np.array_equal(names, reference["station_names"].astype(str)):
        raise ValueError(f"{dataset.measurement} 的測站名稱與參考 tensor 不一致。")
    metadata = {
        "station_ids": np.asarray(station_ids), "station_names": names,
        "timestamps": timestamps, "original_imf_counts": counts,
        "imf_mask": np.arange(k)[None, :] < counts[:, None],
        "source_files": np.asarray([str(path.resolve()) for _, _, path in ordered]),
    }
    if "counties" in reference:
        metadata["counties"] = reference["counties"]
    return combined, metadata


def make_imf_windows(imfs: np.ndarray, tau: int) -> np.ndarray:
    """Return independent numeric windows (T-tau+1, N, k, tau)."""
    positive_integer(tau, "tau")
    if imfs.ndim != 3 or any(size == 0 for size in imfs.shape):
        raise ValueError("合併 IMF 必須是非空的 (N, k, T) 張量。")
    if imfs.shape[-1] < tau:
        raise ValueError(f"時間步不足：T={imfs.shape[-1]}，tau={tau}。")
    windows = np.lib.stride_tricks.sliding_window_view(imfs, tau, axis=-1)
    return windows.transpose(2, 0, 1, 3).copy()


def generate_samples(config: IMFWindowConfig) -> list[Path]:
    _values, reference = load_tensor(config.sliding.input_path)
    positive_integer(config.sliding.tau, "tau")
    if len(reference["timestamps"]) < config.sliding.tau:
        raise ValueError("時間步不足，無法建立 IMF 滑動視窗。")
    available_codes = reference["measurement_codes"].astype(str).tolist()
    for dataset in config.datasets:
        if dataset.measurement not in available_codes:
            raise ValueError(f"參考 tensor 中沒有 {dataset.measurement} 測項。")
    # Check both independent datasets before writing either output.
    prepared = [(dataset, *load_station_imfs(dataset, reference)) for dataset in config.datasets]
    config.sliding.output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dataset, combined, metadata in prepared:
        samples = make_imf_windows(combined, config.sliding.tau)
        starts = np.arange(len(samples), dtype=np.int64)
        stem = re.sub(r"[^a-z0-9]", "", dataset.measurement.lower())
        path = config.sliding.output_dir / f"imf_samples_{stem}_tau{config.sliding.tau}.npz"
        np.savez_compressed(
            path, samples=samples, tau=np.asarray(config.sliding.tau),
            k=np.asarray(combined.shape[1]),
            imf_source_mode=np.asarray("full_series"),
            decomposition_history_steps=np.asarray(len(metadata["timestamps"])),
            axis_order=np.asarray(["window", "station", "imf", "time"]),
            measurement_code=np.asarray(dataset.measurement),
            input_start_indices=starts, input_end_indices=starts + config.sliding.tau - 1,
            reference_tensor=np.asarray(str(config.sliding.input_path.resolve())),
            **metadata,
        )
        print(f"{path}: samples={samples.shape}, original_imf_counts={metadata['original_imf_counts'].tolist()}")
        paths.append(path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="合併各測站 IMF 的滑動視窗，SO2 與 PM2.5 各自輸出資料集。")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"外部 JSON 參數檔；預設：{DEFAULT_CONFIG}")
    parser.add_argument("--retrospective", action="store_true",
                        help="確認只產生含未來資訊的年度 IMF 回顧資料，不用於預測。")
    args = parser.parse_args()
    if not args.retrospective:
        parser.error(
            "年度 IMF 切窗會洩漏未來資訊。正式預測請執行 "
            "python -m GenerateIMF.make_causal_imf_samples；"
            "若只做回顧分析，請加 --retrospective。"
        )
    try:
        generate_samples(load_config(args.config))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
