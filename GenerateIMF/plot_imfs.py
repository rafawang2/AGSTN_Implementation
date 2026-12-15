"""Plot one station/window from causal IMF samples with its original X."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


DEFAULT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLES_DIR = DEFAULT_ROOT.parent / "DataPreprocess" / "data" / "air_quality" / "samples"
MEASUREMENTS = {"PM2.5": ("pm25", "µg/m³"), "SO2": ("so2", "ppb")}
COLORS = ("#21618C", "#148F77", "#B9770E", "#7D3C98")


@dataclass(frozen=True)
class WindowPlotData:
    measurement: str
    station_name: str
    station_id: str
    window: int
    start_index: int
    times: pd.DatetimeIndex
    original: np.ndarray
    imfs: np.ndarray
    residue: np.ndarray
    actual_imf_count: int


def configure_font() -> None:
    """Choose an installed Chinese font for station names and chart titles."""

    available = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft JhengHei", "Noto Sans CJK TC", "Microsoft YaHei"):
        if family in available:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams["axes.unicode_minus"] = False


def find_imf_file(samples_dir: Path, measurement: str | None, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"找不到 IMF 檔案：{explicit}")
        return explicit
    if measurement is None:
        raise ValueError("請指定 --measurement，或直接提供 --imf-file。")
    matches = sorted(samples_dir.glob(f"imf_samples_{measurement}_tau*_k*.npz"))
    if len(matches) != 1:
        raise ValueError(
            f"在 {samples_dir} 找到 {len(matches)} 個 {measurement} IMF 檔案；"
            "請用 --imf-file 指定一個檔案。"
        )
    return matches[0]


def find_original_file(imf_file: Path, measurement: str, tau: int, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"找不到原始 X 檔案：{explicit}")
        return explicit
    code = MEASUREMENTS[measurement][0]
    matches = sorted(imf_file.parent.glob(f"air_quality_tensor_*_{code}_tau{tau}_delta1.npz"))
    if len(matches) != 1:
        raise ValueError(
            f"在 {imf_file.parent} 找到 {len(matches)} 個 {measurement} tau={tau} 的 delta1 原始檔；"
            "請用 --original-file 指定一個檔案。"
        )
    return matches[0]


def _required(archive: np.lib.npyio.NpzFile, keys: set[str], path: Path) -> None:
    missing = keys - set(archive.files)
    if missing:
        raise ValueError(f"{path} 缺少欄位：{sorted(missing)}")


def load_window(
    imf_file: Path,
    original_file: Path,
    station: str,
    window: int,
    measurement_code: str | None = None,
) -> WindowPlotData:
    """Match the chosen IMF row to the original X by its input start index."""

    with np.load(imf_file, allow_pickle=False) as imf, np.load(original_file, allow_pickle=False) as raw:
        _required(imf, {
            "samples", "residue", "original_imf_counts", "imf_mask", "imf_source_mode",
            "measurement_code", "tau", "k", "station_ids", "station_names",
            "timestamps", "input_start_indices", "input_end_indices",
        }, imf_file)
        _required(raw, {
            "X", "measurement_code", "tau", "station_ids", "station_names",
            "timestamps", "input_start_indices",
        }, original_file)
        if imf["imf_source_mode"].item() != "causal_window":
            raise ValueError(f"{imf_file} 不是逐視窗因果 IMF；請重新執行 make_causal_imf_samples。")

        measurement = str(imf["measurement_code"].item())
        if measurement not in MEASUREMENTS:
            raise ValueError(f"不支援的測項：{measurement}")
        if measurement_code is not None and measurement != measurement_code:
            raise ValueError(f"{imf_file} 的測項是 {measurement}，與指定的 {measurement_code} 不符。")
        tau = int(imf["tau"])
        k = int(imf["k"])
        if tau < 1 or k < 1:
            raise ValueError(f"{imf_file} 的 tau 或 k 無效。")
        samples = imf["samples"]
        if samples.ndim != 4 or samples.shape[2:] != (k, tau):
            raise ValueError(f"{imf_file} 的 samples 應為 (window, station, {k}, {tau})。")
        total_windows, total_stations = samples.shape[:2]
        if window < 0 or window >= total_windows:
            raise IndexError(f"window 必須介於 0 到 {total_windows - 1}；目前是 {window}。")

        station_ids = np.asarray(imf["station_ids"], dtype=str)
        station_names = np.asarray(imf["station_names"], dtype=str)
        if station_ids.shape != (total_stations,) or station_names.shape != (total_stations,):
            raise ValueError(f"{imf_file} 的測站欄位與 samples 不一致。")
        positions = np.flatnonzero((station_ids == station) | (station_names == station))
        if len(positions) != 1:
            choices = "、".join(f"{name} ({sid})" for name, sid in zip(station_names, station_ids))
            raise ValueError(f"找不到唯一的測站 {station!r}；可選：{choices}")
        station_index = int(positions[0])

        starts = imf["input_start_indices"]
        ends = imf["input_end_indices"]
        counts = imf["original_imf_counts"]
        mask = imf["imf_mask"]
        residue = imf["residue"]
        if (starts.shape != (total_windows,) or ends.shape != (total_windows,)
                or counts.shape != (total_windows, total_stations)
                or mask.shape != (total_windows, total_stations, k)
                or residue.shape != (total_windows, total_stations, tau)):
            raise ValueError(f"{imf_file} 的視窗附屬欄位形狀不一致。")
        start = int(starts[window])
        if start < 0 or int(ends[window]) != start + tau - 1:
            raise ValueError(f"{imf_file} 的 window {window} 起訖索引不一致。")
        count = int(counts[window, station_index])
        if count < 0 or not np.array_equal(mask[window, station_index], np.arange(k) < count):
            raise ValueError(f"{imf_file} 的 window {window} IMF 數量或 mask 不一致。")

        raw_x = raw["X"]
        if raw_x.ndim != 3 or raw_x.shape[1:] != (total_stations, tau):
            raise ValueError(f"{original_file} 的 X 與 IMF 維度不一致。")
        if (str(raw["measurement_code"].item()) != measurement or int(raw["tau"]) != tau
                or not np.array_equal(raw["station_ids"], station_ids)
                or not np.array_equal(raw["station_names"], station_names)
                or not np.array_equal(raw["timestamps"], imf["timestamps"])):
            raise ValueError(f"{original_file} 的測項、tau、測站或時間軸與 IMF 不一致。")
        raw_starts = raw["input_start_indices"]
        if raw_starts.shape != (raw_x.shape[0],):
            raise ValueError(f"{original_file} 的 input_start_indices 形狀不一致。")
        matches = np.flatnonzero(raw_starts == start)
        if len(matches) != 1:
            raise ValueError(f"{original_file} 找不到唯一對應 start index {start} 的 X window。")
        raw_row = int(matches[0])

        stamps = imf["timestamps"]
        if stamps.ndim != 1 or start + tau > len(stamps):
            raise ValueError(f"{imf_file} 的時間軸不足以涵蓋 window {window}。")
        times = pd.to_datetime(stamps[start:start + tau], utc=True).tz_convert("Asia/Taipei")
        if not times.is_monotonic_increasing or times.has_duplicates:
            raise ValueError(f"{imf_file} 的 window {window} 時間戳未依序排列。")
        original = np.asarray(raw_x[raw_row, station_index], dtype=np.float64)
        components = np.asarray(samples[window, station_index], dtype=np.float64)
        remainder = np.asarray(residue[window, station_index], dtype=np.float64)

    if not (np.isfinite(original).all() and np.isfinite(components).all()
            and np.isfinite(remainder).all()):
        raise ValueError("所選 window 包含 NaN 或無限值。")
    if not np.allclose(components.sum(axis=0) + remainder, original, rtol=0, atol=1e-4):
        raise ValueError("所選 IMF + residue 無法重建原始 X；請檢查來源檔案是否對齊。")
    if not np.allclose(components[min(count, k):], 0, rtol=0, atol=1e-7):
        raise ValueError("標示為補零的 IMF 含有非零值。")
    return WindowPlotData(
        measurement=measurement,
        station_name=str(station_names[station_index]),
        station_id=str(station_ids[station_index]),
        window=window,
        start_index=start,
        times=times,
        original=original,
        imfs=components,
        residue=remainder,
        actual_imf_count=count,
    )


def plot_window(data: WindowPlotData, output: Path, *, dpi: int = 160) -> Path:
    """Save one composite figure: original X, all stored IMF slots, residue."""

    unit = MEASUREMENTS[data.measurement][1]
    panels = len(data.imfs) + 2
    fig, axes = plt.subplots(
        panels, 1, sharex=True, figsize=(12, 1.95 * panels + 1.2),
        layout="constrained",
    )
    series = [("原始 X", data.original, "#1B4F72", False)]
    series += [
        (f"IMF {i + 1}" + ("（補零）" if i >= data.actual_imf_count else ""),
         values, COLORS[i % len(COLORS)], i >= data.actual_imf_count)
        for i, values in enumerate(data.imfs)
    ]
    series.append(("Residue", data.residue, "#A04000", False))
    for ax, (label, values, color, padded) in zip(axes, series):
        ax.plot(data.times, values, marker="o", markersize=4, linewidth=1.6,
                color=color, alpha=0.45 if padded else 1)
        if label.startswith("IMF"):
            ax.axhline(0, color="#64748B", linewidth=0.7)
        ax.set_ylabel(f"{label}\n({unit})", fontsize=10)
        ax.grid(color="#CBD5DF", linewidth=0.5, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9)
        ax.margins(x=0.03)
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=1, tz=data.times.tz))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M", tz=data.times.tz))
    axes[-1].set_xlabel("時間（臺灣時間）", fontsize=10)
    start_time = data.times[0].strftime("%Y-%m-%d %H:%M")
    end_time = data.times[-1].strftime("%Y-%m-%d %H:%M")
    fig.suptitle(
        f"{data.measurement}｜{data.station_name}站 ({data.station_id})｜window {data.window}\n"
        f"{start_time}–{end_time}｜實際 IMF {data.actual_imf_count} 個",
        fontsize=14,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--measurement", choices=("pm25", "so2"),
                        help="測項；未給 --imf-file 時必填")
    parser.add_argument("--imf-file", type=Path, help="直接指定 imf_samples_*.npz")
    parser.add_argument("--original-file", type=Path,
                        help="直接指定原始 X NPZ；預設尋找同資料夾的 delta1 檔")
    parser.add_argument("--station", required=True, help="測站名稱或 ID，例如 美濃 或 47")
    parser.add_argument("--window", required=True, type=int, help="IMF samples 的 0 起算 row 編號")
    parser.add_argument("--output", type=Path, help="輸出 PNG 路徑")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT / "plots" / "window_imfs")
    parser.add_argument("--dpi", type=int, default=160)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi < 72:
        raise ValueError("--dpi 必須至少為 72。")
    imf_file = find_imf_file(args.samples_dir, args.measurement, args.imf_file)
    with np.load(imf_file, allow_pickle=False) as archive:
        _required(archive, {"measurement_code", "tau"}, imf_file)
        measurement = str(archive["measurement_code"].item())
        tau = int(archive["tau"])
    if measurement not in MEASUREMENTS:
        raise ValueError(f"不支援的測項：{measurement}")
    original_file = find_original_file(imf_file, measurement, tau, args.original_file)
    expected_code = {"pm25": "PM2.5", "so2": "SO2"}.get(args.measurement)
    data = load_window(imf_file, original_file, args.station, args.window, expected_code)
    if args.output is not None:
        output = args.output
    else:
        code = MEASUREMENTS[data.measurement][0]
        output = (args.output_root / code /
                  f"{data.station_name}_{data.station_id}_window{data.window:04d}_tau{len(data.times)}_k{len(data.imfs)}.png")
    configure_font()
    plot_window(data, output, dpi=args.dpi)
    print(json.dumps({
        "output": str(output.resolve()),
        "measurement": data.measurement,
        "station": data.station_name,
        "station_id": data.station_id,
        "window": data.window,
        "input_start_index": data.start_index,
        "actual_imfs": data.actual_imf_count,
        "stored_imfs": len(data.imfs),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
