"""Plot the saved air-quality IMFs, three stacked components per PNG."""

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
from matplotlib import font_manager


DEFAULT_ROOT = Path(__file__).resolve().parent
MEASUREMENTS = {
    "pm25": ("PM25_IMF", "PM2.5", "µg/m³"),
    "so2": ("SO2_IMF", "SO2", "ppb"),
}
COLORS = ("#21618C", "#148F77", "#B9770E")


def configure_font() -> None:
    """Choose an installed Chinese font for station names and chart titles."""

    available = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft JhengHei", "Noto Sans CJK TC", "Microsoft YaHei"):
        if family in available:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_station(path: Path) -> tuple[np.ndarray, pd.DatetimeIndex, str, str, int]:
    """Read one NPZ and validate the arrays needed by the plotter."""

    with np.load(path, allow_pickle=False) as archive:
        required = {"imfs", "timestamps", "station_name", "measurement"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path} is missing keys: {sorted(missing)}")
        imfs = np.asarray(archive["imfs"], dtype=np.float64)
        stamps = np.asarray(archive["timestamps"], dtype=str)
        station = str(archive["station_name"])
        measurement = str(archive["measurement"])
        count = int(archive["available_imfs"]) if "available_imfs" in archive else len(imfs)

    if imfs.ndim != 2 or imfs.shape[1] == 0:
        raise ValueError(f"{path} must contain a 2D nonempty IMF matrix.")
    if stamps.shape != (imfs.shape[1],):
        raise ValueError(f"{path} has a timestamp length different from the IMF length.")
    if count < 0 or count > imfs.shape[0]:
        raise ValueError(f"{path} has an invalid available_imfs count: {count}.")
    if not np.isfinite(imfs[:count]).all():
        raise ValueError(f"{path} contains NaN or infinite IMF values.")
    times = pd.to_datetime(stamps, utc=True).tz_convert("Asia/Taipei")
    if not times.is_monotonic_increasing or times.has_duplicates:
        raise ValueError(f"{path} has unordered or duplicate timestamps.")
    return imfs[:count], times, station, measurement, count


def plot_station(path: Path, output_dir: Path, *, dpi: int = 160) -> list[Path]:
    """Save IMF 1–3, 4–6, ... from one station as separate PNG images."""

    imfs, times, station, measurement, count = load_station(path)
    if count == 0:
        return []
    if measurement == "PM2.5":
        unit = "µg/m³"
    elif measurement == "SO2":
        unit = "ppb"
    else:
        raise ValueError(f"Unsupported measurement {measurement!r} in {path}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = []
    for start in range(0, count, 3):
        stop = min(start + 3, count)
        fig, axes = plt.subplots(
            stop - start,
            1,
            sharex=True,
            figsize=(14, 2.65 * (stop - start) + 1.25),
            layout="constrained",
        )
        axes = np.atleast_1d(axes)
        for panel, index in enumerate(range(start, stop)):
            ax = axes[panel]
            ax.plot(times, imfs[index], color=COLORS[panel], linewidth=0.5, alpha=0.85)
            ax.axhline(0, color="#555555", linewidth=0.7)
            ax.set_ylabel(f"IMF {index + 1}\n({unit})", fontsize=10)
            ax.grid(axis="both", color="#CBD5DF", linewidth=0.5, alpha=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="both", labelsize=9)
            ax.margins(x=0)

        axes[-1].xaxis.set_major_locator(
            mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11), tz=times.tz)
        )
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m", tz=times.tz))
        axes[-1].set_xlabel("時間（臺灣時間）", fontsize=10)
        fig.suptitle(f"{measurement}｜{station}站｜IMF {start + 1:02d}–{stop:02d}", fontsize=15)
        output = output_dir / f"{station}_IMF_{start + 1:02d}-{stop:02d}.png"
        try:
            fig.savefig(output, dpi=dpi, facecolor="white")
        finally:
            plt.close(fig)
        output_files.append(output)
    return output_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT / "plots")
    parser.add_argument("--measurement", choices=("all", *MEASUREMENTS), default="all")
    parser.add_argument("--station", help="Only plot this station name, for example 美濃")
    parser.add_argument("--dpi", type=int, default=160)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi < 72:
        raise ValueError("--dpi must be at least 72.")
    configure_font()

    selected = MEASUREMENTS if args.measurement == "all" else {args.measurement: MEASUREMENTS[args.measurement]}
    total = 0
    for directory, measurement, _ in selected.values():
        source_dir = args.input_root / directory
        sources = sorted(source_dir.glob("*_IMF.npz"))
        if args.station:
            sources = [path for path in sources if path.stem == f"{args.station}_IMF"]
        if not sources:
            raise FileNotFoundError(f"No IMF NPZ files found for {measurement} in {source_dir}.")

        for source in sources:
            output_dir = args.output_root / directory
            files = plot_station(source, output_dir, dpi=args.dpi)
            total += len(files)
            print(
                json.dumps(
                    {"measurement": measurement, "station": source.stem.removesuffix("_IMF"),
                     "figures": len(files), "output_dir": str(output_dir.resolve())},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    print(json.dumps({"figures_written": total}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

