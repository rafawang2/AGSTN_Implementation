"""Plot each station's original annual PM2.5 and SO2 NPZ time series."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .decompose_air_quality import DEFAULT_DATA_DIR, load_year
from .plot_imfs import configure_font


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "plots"
MEASUREMENTS = {
    "pm25": ("PM2.5", "µg/m³", "PM25_Original", "#21618C"),
    "so2": ("SO2", "ppb", "SO2_Original", "#B9770E"),
}


def plot_station(
    signal: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    station_name: str,
    measurement: str,
    unit: str,
    color: str,
    output: Path,
    dpi: int = 160,
) -> None:
    """Save one full-year station series without changing its sampled values."""

    fig, ax = plt.subplots(figsize=(14, 5.2), layout="constrained")
    ax.plot(times, signal, color=color, linewidth=0.6, alpha=0.9)
    ax.set_title(f"{measurement}｜{station_name}站｜原始數列", fontsize=15)
    ax.set_ylabel(f"濃度（{unit}）", fontsize=11)
    ax.set_xlabel("時間（臺灣時間）", fontsize=10)
    ax.xaxis.set_major_locator(
        mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11), tz=times.tz)
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m", tz=times.tz))
    ax.grid(axis="both", color="#CBD5DF", linewidth=0.5, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.margins(x=0)
    if np.min(signal) >= 0:
        ax.set_ylim(bottom=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--measurement", choices=("all", *MEASUREMENTS), default="all")
    parser.add_argument("--station", help="Only plot one station name or ID, for example 美濃 or 47")
    parser.add_argument("--dpi", type=int, default=160)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72.")
    configure_font()

    keys = MEASUREMENTS if args.measurement == "all" else (args.measurement,)
    total = 0
    for key in keys:
        measurement, unit, folder, color = MEASUREMENTS[key]
        source = args.data_dir / f"air_quality_tensor_2025_{key}.npz"
        values, stamps, station_ids, station_names = load_year(source)
        times = pd.to_datetime(stamps, utc=True).tz_convert("Asia/Taipei")

        selected = [
            index for index, (station_id, station_name) in enumerate(zip(station_ids, station_names))
            if args.station is None or args.station in (station_id, station_name)
        ]
        if not selected:
            raise ValueError(f"Station {args.station!r} is not present in {source}.")

        for index in selected:
            output = args.output_root / folder / f"{station_names[index]}_Original.png"
            plot_station(
                values[index],
                times,
                station_name=station_names[index],
                measurement=measurement,
                unit=unit,
                color=color,
                output=output,
                dpi=args.dpi,
            )
            total += 1
            print(
                json.dumps(
                    {"measurement": measurement, "station_id": station_ids[index],
                     "station_name": station_names[index], "output": str(output.resolve())},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    print(json.dumps({"figures_written": total}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

