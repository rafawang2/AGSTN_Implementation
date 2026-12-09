"""Plot a tensor produced by ``make_air_quality_tensor.py``.

The script accepts both the combined tensor
``(measurement, station, time)`` and a split measurement tensor
``(station, time)``.  It creates one PNG per selected measurement, with one
line for each selected station.

Examples (run from the workspace root)::

    python DataPreprocess/scripts/plot_air_quality_tensor.py \
        --input DataPreprocess/data/air_quality/processed/air_quality_tensor_2025.npz

    python DataPreprocess/scripts/plot_air_quality_tensor.py \
        --input DataPreprocess/data/air_quality/processed/air_quality_tensor_2025_pm25.npz \
        --station-id 50 --output-dir DataPreprocess/outputs/tensor_plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/air_quality/processed/air_quality_tensor_2025.npz"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/tensor_plots"
MEASUREMENT_COLORS = {"SO2": "#7b2cbf", "PM2.5": "#d55e00"}
MEASUREMENT_UNITS = {"SO2": "ppb", "PM2.5": "μg/m³"}


def normalise_station_id(value: object) -> str:
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+", text):
        return str(int(text))
    return text


def scalar_text(value: object) -> str:
    """Convert NumPy scalar/string values to ordinary text."""

    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return str(value)


def load_tensor(path: Path) -> dict[str, object]:
    """Load either a combined or split tensor and normalise its metadata."""

    if not path.is_file():
        raise FileNotFoundError(f"找不到 NPZ 檔案：{path}")

    with np.load(path, allow_pickle=False) as bundle:
        files = set(bundle.files)
        if "values" not in files:
            raise ValueError(f"{path.name} 缺少 values 陣列。")

        values = np.asarray(bundle["values"], dtype=float)
        if values.ndim == 3:
            if values.shape[0] < 1:
                raise ValueError("combined tensor 沒有任何測項。")
            codes = [scalar_text(value) for value in bundle.get(
                "measurement_codes", np.arange(values.shape[0])
            )]
            names = [scalar_text(value) for value in bundle.get(
                "measurement_names", codes
            )]
            values = values
            axis_order = ["measurement", "station", "time"]
        elif values.ndim == 2:
            code = scalar_text(bundle.get("measurement_code", path.stem))
            name = scalar_text(bundle.get("measurement_name", code))
            codes = [code]
            names = [name]
            values = values[np.newaxis, ...]
            axis_order = ["measurement", "station", "time"]
        else:
            raise ValueError(
                f"{path.name} 的 values 維度為 {values.ndim}；預期 2D 或 3D。"
            )

        if "station_ids" not in files:
            raise ValueError(f"{path.name} 缺少 station_ids 陣列。")
        station_ids = [normalise_station_id(value) for value in bundle["station_ids"]]
        station_names = [scalar_text(value) for value in bundle.get(
            "station_names", station_ids
        )]
        if len(station_ids) != values.shape[1] or len(station_names) != values.shape[1]:
            raise ValueError(f"{path.name} 的測站標籤數量與 values shape 不一致。")
        if len(codes) != values.shape[0] or len(names) != values.shape[0]:
            raise ValueError(f"{path.name} 的測項標籤數量與 values shape 不一致。")

        if "timestamps" not in files:
            raise ValueError(f"{path.name} 缺少 timestamps 陣列。")
        timestamps = pd.DatetimeIndex(
            pd.to_datetime([scalar_text(value) for value in bundle["timestamps"]], utc=True)
        ).tz_convert("Asia/Taipei")
        if len(timestamps) != values.shape[2]:
            raise ValueError(f"{path.name} 的 timestamps 數量與 values shape 不一致。")

    return {
        "values": values,
        "codes": codes,
        "names": names,
        "station_ids": station_ids,
        "station_names": station_names,
        "timestamps": timestamps,
        "axis_order": axis_order,
    }


def parse_station_ids(value: str) -> list[str]:
    ids = [normalise_station_id(item) for item in re.split(r"[,\s]+", value) if item.strip()]
    if not ids:
        raise argparse.ArgumentTypeError("測站 ID 不可為空。")
    return ids


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft JhengHei",
                "Microsoft YaHei",
                "Noto Sans CJK TC",
                "SimHei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": 180,
        }
    )


def safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "tensor"


def plot_tensor(
    data: dict[str, object],
    *,
    input_path: Path,
    output_dir: Path,
    selected_measurements: list[str] | None = None,
    selected_stations: list[str] | None = None,
) -> list[Path]:
    values = data["values"]
    codes = data["codes"]
    names = data["names"]
    station_ids = data["station_ids"]
    station_names = data["station_names"]
    timestamps = data["timestamps"]
    assert isinstance(values, np.ndarray)
    assert isinstance(codes, list) and isinstance(names, list)
    assert isinstance(station_ids, list) and isinstance(station_names, list)
    assert isinstance(timestamps, pd.DatetimeIndex)

    code_positions = {code.casefold(): position for position, code in enumerate(codes)}
    if selected_measurements:
        requested_codes = [code for code in selected_measurements]
        missing = [code for code in requested_codes if code.casefold() not in code_positions]
        if missing:
            raise ValueError(
                "NPZ 沒有指定測項：" + ", ".join(missing) +
                f"；可用測項：{', '.join(codes)}"
            )
        measurement_positions = [code_positions[code.casefold()] for code in requested_codes]
    else:
        measurement_positions = list(range(len(codes)))

    station_positions = list(range(len(station_ids)))
    if selected_stations:
        station_lookup = {station_id: position for position, station_id in enumerate(station_ids)}
        missing = [station_id for station_id in selected_stations if station_id not in station_lookup]
        if missing:
            raise ValueError(
                "NPZ 沒有指定測站：" + ", ".join(missing) +
                f"；可用測站：{', '.join(station_ids)}"
            )
        station_positions = [station_lookup[station_id] for station_id in selected_stations]

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for measurement_position in measurement_positions:
        code = codes[measurement_position]
        display_name = names[measurement_position]
        unit = MEASUREMENT_UNITS.get(code, "")
        fig, ax = plt.subplots(figsize=(15, 5.5), constrained_layout=True)
        for station_position in station_positions:
            series = values[measurement_position, station_position]
            ax.plot(
                timestamps,
                series,
                linewidth=0.8,
                label=f"{station_ids[station_position]} {station_names[station_position]}",
            )
        ax.set_title(f"{display_name} ({code}) — {input_path.name}")
        ax.set_xlabel("時間（Asia/Taipei）")
        ax.set_ylabel(f"{code} ({unit})" if unit else code)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        locator = mdates.AutoDateLocator(minticks=6, maxticks=14)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        output_path = output_dir / f"{safe_filename(input_path.stem)}_{safe_filename(code)}.png"
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        outputs.append(output_path)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"要繪製的 NPZ 檔案；預設：{DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"PNG 輸出資料夾；預設：{DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--measurement",
        nargs="+",
        help="只繪製指定測項，例如 --measurement SO2 或 --measurement PM2.5。預設全部繪製。",
    )
    parser.add_argument(
        "--station-id",
        action="append",
        type=parse_station_ids,
        dest="station_groups",
        help="只繪製指定測站；可重複指定，也可用逗號分隔，例如 --station-id 47,50。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_plot_style()
    data = load_tensor(args.input)
    selected_stations = None
    if args.station_groups:
        selected_stations = [station_id for group in args.station_groups for station_id in group]
        if len(set(selected_stations)) != len(selected_stations):
            raise ValueError("--station-id 不可包含重複的測站 ID。")
    outputs = plot_tensor(
        data,
        input_path=args.input,
        output_dir=args.output_dir,
        selected_measurements=args.measurement,
        selected_stations=selected_stations,
    )
    values = data["values"]
    assert isinstance(values, np.ndarray)
    print(f"讀取：{args.input}")
    print(f"tensor shape（統一為 measurement, station, time）：{values.shape}")
    print(f"輸出圖檔：{len(outputs)} 個")
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
