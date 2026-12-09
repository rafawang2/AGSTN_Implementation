"""Create monthly, per-station air-quality comparison and distribution plots.

Input files default to the reshaped monthly hourly CSVs in data/monthly_output.
Use --repaired to plot the linear/IDW-repaired CSVs in
data/monthly_output_linear_idw and save them to a separate output folder.
The original AQX_P_15 daily-wide files are also supported when explicitly
selected with --input-dir. Each station folder contains a separate hourly
line chart for each retained pollutant, one histogram/boxplot
figure per retained pollutant, and a montage of
all station figures.

Run from the project root:

    python scripts/plot_monthly_station_quality.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from preprocess_config import (
    MEASUREMENTS as CONFIG_MEASUREMENTS, MONTHLY_COLUMNS, REPAIRED_MONTHLY_DIR,
    add_config_argument, filter_station_frame, load_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "monthly_output"
EVALUATION_ROOT = PROJECT_ROOT / "outputs" / "air_quality_evaluation"
DEFAULT_OUTPUT_DIR = EVALUATION_ROOT / "original" / "monthly_quality"
DEFAULT_REPAIRED_INPUT_DIR = REPAIRED_MONTHLY_DIR
DEFAULT_REPAIRED_OUTPUT_DIR = EVALUATION_ROOT / "final_repaired" / "monthly_quality"

RAW_MONTH_IN_FILENAME = re.compile(r"\((\d{4}-\d{2})\)\.csv$", re.IGNORECASE)
SELECTED_MONTH_IN_FILENAME = re.compile(
    r"air_quality_hourly_selected_(\d{4}-\d{2})\.csv$", re.IGNORECASE
)
HOUR_COLUMN = re.compile(r"^monitorvalue(\d{2})$", re.IGNORECASE)

# AQX_P_15 measurement codes and display labels.
MEASUREMENTS = dict(CONFIG_MEASUREMENTS)
POLLUTANTS = ("SO2", "PM2.5")
RAW_REQUIRED_COLUMNS = {
    "siteid",
    "sitename",
    "itemengname",
    "itemname",
    "itemunit",
    "monitordate",
}
SELECTED_METRIC_COLUMNS = MONTHLY_COLUMNS
SELECTED_BASE_COLUMNS = {
    "site_id",
    "site_name",
    "monitor_date",
    "hour",
}
# The reshaped CSV omits ItemUnit. These are the corresponding units observed
# in the AQX_P_15 source metadata for the selected measurement codes.
SELECTED_UNITS = {
    "SO2": "ppb",
    "PM2.5": "μg/m3",
}

POLLUTANT_COLORS = {
    "SO2": "#7b2cbf",
    "PM2.5": "#d55e00",
}


def configure_plot_style() -> None:
    """Set a readable static-figure style and common Chinese font fallbacks."""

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
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
        }
    )


def find_monthly_files(input_dir: Path) -> list[tuple[str, Path]]:
    """Find and sort selected-hourly or original raw monthly CSV files."""

    if not input_dir.is_dir():
        raise FileNotFoundError(f"找不到輸入資料夾：{input_dir}")

    monthly_files: list[tuple[str, Path]] = []
    for path in input_dir.glob("*.csv"):
        match = SELECTED_MONTH_IN_FILENAME.search(path.name)
        if match is None:
            match = RAW_MONTH_IN_FILENAME.search(path.name)
        if match:
            monthly_files.append((match.group(1), path))

    monthly_files.sort(key=lambda item: item[0])
    if not monthly_files:
        raise FileNotFoundError(
            f"在 {input_dir} 找不到 air_quality_hourly_selected_YYYY-MM.csv "
            "或檔名以 (YYYY-MM).csv 結尾的月資料檔"
        )
    month_counts: dict[str, int] = {}
    for found_month, _ in monthly_files:
        month_counts[found_month] = month_counts.get(found_month, 0) + 1
    duplicate_months = sorted(
        month for month, count in month_counts.items() if count > 1
    )
    if duplicate_months:
        raise ValueError(
            "輸入資料夾中同一月份有多個符合檔名的 CSV，請分開資料夾或指定單一格式："
            + ", ".join(duplicate_months)
        )
    return monthly_files


def read_month(path: Path, month: str) -> tuple[pd.DataFrame, list[str], str]:
    """Read either a selected hourly file or an original daily-wide AQX file."""

    df = pd.read_csv(
        path,
        dtype="string",
        encoding="utf-8-sig",
        keep_default_na=False,
        low_memory=False,
    )
    df.columns = [str(column).strip().lower() for column in df.columns]

    if SELECTED_BASE_COLUMNS.issubset(df.columns):
        available_metrics = {
            code: column
            for code, column in SELECTED_METRIC_COLUMNS.items()
            if column in df.columns
        }
        if not available_metrics:
            raise ValueError(
                "找到整理後逐時 CSV 的基本欄位，但沒有任何支援的測項欄位；"
                f"至少需包含以下其中之一：{', '.join(SELECTED_METRIC_COLUMNS.values())}"
            )
        missing_metrics = sorted(
            set(SELECTED_METRIC_COLUMNS.values()) - set(available_metrics.values())
        )
        if missing_metrics:
            print(
                f"資訊：{path.name} 缺少測項欄位 {', '.join(missing_metrics)}；"
                "只處理此檔實際提供的測項。"
            )

        df["siteid"] = df["site_id"].astype("string").str.strip()
        df["sitename"] = df["site_name"].astype("string").str.strip()
        df["monitordate"] = pd.to_datetime(df["monitor_date"], errors="coerce")
        df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
        valid_hour = df["hour"].between(0, 23) & df["hour"].mod(1).eq(0)
        df = df.loc[
            df["siteid"].notna()
            & df["siteid"].ne("")
            & df["monitordate"].notna()
            & valid_hour
            & df["monitordate"].dt.strftime("%Y-%m").eq(month)
        ].copy()
        df["timestamp"] = df["monitordate"].dt.normalize() + pd.to_timedelta(
            df["hour"].astype(int), unit="h"
        )
        return df, [], "selected_hourly"

    missing = sorted(RAW_REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            "CSV 欄位不符合整理後逐時檔或原始 AQX_P_15 格式；"
            f"原始格式缺少欄位：{', '.join(missing)}"
        )

    hour_by_number: dict[int, str] = {}
    for column in df.columns:
        match = HOUR_COLUMN.fullmatch(column)
        if match:
            hour_by_number[int(match.group(1))] = column
    if set(hour_by_number) != set(range(24)):
        missing_hours = sorted(set(range(24)) - set(hour_by_number))
        raise ValueError(f"24 個小時欄位不完整，缺少小時：{missing_hours}")
    hour_columns = [hour_by_number[hour] for hour in range(24)]

    df["siteid"] = df["siteid"].astype("string").str.strip()
    df["sitename"] = df["sitename"].astype("string").str.strip()
    df["itemengname"] = df["itemengname"].astype("string").str.strip().str.upper()
    df["monitordate"] = pd.to_datetime(df["monitordate"], errors="coerce")

    df = df.loc[
        df["itemengname"].isin(MEASUREMENTS)
        & df["siteid"].notna()
        & df["siteid"].ne("")
    ].copy()
    df = df.loc[df["monitordate"].dt.strftime("%Y-%m").eq(month)].copy()
    return df, hour_columns, "raw_daily"


def normalise_site_id(value: Any) -> str:
    text = str(value).strip()
    try:
        return str(int(text))
    except (TypeError, ValueError):
        return text or "unknown"


def safe_folder_name(value: str) -> str:
    """Remove characters that Windows does not allow in a directory name."""

    safe = re.sub(r'[<>:"/\\|?*]', "_", str(value)).strip(" .")
    return safe[:60] or "unknown_station"


def station_label(station_rows: pd.DataFrame, site_id: str) -> str:
    names = station_rows["sitename"].astype("string").str.strip()
    names = names.loc[names.ne("") & names.notna()]
    if names.empty:
        return f"測站 {site_id}"
    return str(names.mode().iloc[0])


def measurement_metadata(
    station_rows: pd.DataFrame,
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Return display labels, source units, and metrics with conflicting units."""

    labels: dict[str, str] = {}
    units: dict[str, str] = {}
    conflicting_units: set[str] = set()

    for code, rows in station_rows.groupby("itemengname", sort=False):
        names = rows["itemname"].astype("string").str.strip()
        names = names.loc[names.ne("") & names.notna()]
        labels[code] = str(names.mode().iloc[0]) if not names.empty else MEASUREMENTS[code]

        source_units = sorted(
            {
                str(value).strip()
                for value in rows["itemunit"].dropna().tolist()
                if str(value).strip()
            }
        )
        if len(source_units) > 1:
            conflicting_units.add(code)
            units[code] = " / ".join(source_units)
        else:
            units[code] = source_units[0] if source_units else "單位未提供"

    return labels, units, conflicting_units


def prepare_hourly_data(
    station_rows: pd.DataFrame,
    hour_columns: list[str],
    month: str,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str], set[str]]:
    """Reshape one station's daily rows into hourly columns by measurement."""

    rows = station_rows.copy()
    deduplicated = rows.drop_duplicates()
    removed_exact_duplicates = len(rows) - len(deduplicated)
    if removed_exact_duplicates:
        duplicate_site_id = str(rows["siteid"].iloc[0]) if not rows.empty else "unknown"
        print(
            f"資訊：{month} site_id={duplicate_site_id} "
            f"已移除 {removed_exact_duplicates} 筆完全相同的原始列。",
            file=sys.stderr,
        )
    rows = deduplicated

    duplicate_mask = rows.duplicated(["itemengname", "monitordate"], keep=False)
    if duplicate_mask.any():
        duplicate_examples = (
            rows.loc[duplicate_mask, ["itemengname", "monitordate"]]
            .drop_duplicates()
            .head(5)
            .astype(str)
            .to_dict("records")
        )
        raise ValueError(
            "同一測站、測項、日期有重複來源列；為避免平均掩蓋重複資料，"
            f"略過此站。例：{duplicate_examples}"
        )

    labels, units, conflicting_units = measurement_metadata(rows)
    melted = rows.melt(
        id_vars=["itemengname", "monitordate"],
        value_vars=hour_columns,
        var_name="hour_column",
        value_name="raw_value",
    )
    hour_numbers = melted["hour_column"].str.extract(r"(\d{2})$")[0].astype(int)
    melted["timestamp"] = melted["monitordate"] + pd.to_timedelta(hour_numbers, unit="h")

    raw_values = melted["raw_value"].astype("string").str.strip().str.casefold()
    raw_values = raw_values.mask(raw_values.isin(["", "x"]))
    melted["value"] = pd.to_numeric(raw_values, errors="coerce")

    # Direction is circular. Values outside 0..360 stay out of the compass
    # plots and are reported, rather than being silently wrapped by modulo.
    hourly = melted.pivot(index="timestamp", columns="itemengname", values="value")
    hourly = hourly.sort_index()
    month_period = pd.Period(month, freq="M")
    expected_hours = pd.date_range(
        month_period.start_time,
        month_period.end_time.floor("h"),
        freq="h",
    )
    # Reindexing makes missing dates/hours explicit. Matplotlib then leaves
    # visible breaks instead of connecting observations across a data gap.
    hourly = hourly.reindex(expected_hours)
    return hourly, labels, units, conflicting_units


def prepare_selected_hourly_data(
    station_rows: pd.DataFrame,
    month: str,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str], set[str]]:
    """Prepare the selected CSV's one-row-per-station-hour structure."""

    rows = station_rows.copy()
    duplicate_mask = rows.duplicated("timestamp", keep=False)
    if duplicate_mask.any():
        duplicate_examples = (
            rows.loc[duplicate_mask, ["timestamp"]]
            .drop_duplicates()
            .head(5)["timestamp"]
            .astype(str)
            .tolist()
        )
        raise ValueError(
            "同一測站、時間戳有重複逐時列；為避免任意選值，略過此站。"
            f"例：{duplicate_examples}"
        )

    hourly = pd.DataFrame(index=pd.DatetimeIndex(rows["timestamp"], name="timestamp"))
    available_metrics = {
        code: column
        for code, column in SELECTED_METRIC_COLUMNS.items()
        if column in rows.columns
    }
    for code, column in available_metrics.items():
        raw_values = rows[column].astype("string").str.strip().str.casefold()
        raw_values = raw_values.mask(raw_values.isin(["", "x"]))
        hourly[code] = pd.to_numeric(raw_values, errors="coerce").to_numpy()
    hourly = hourly.sort_index()

    month_period = pd.Period(month, freq="M")
    expected_hours = pd.date_range(
        month_period.start_time,
        month_period.end_time.floor("h"),
        freq="h",
    )
    hourly = hourly.reindex(expected_hours)
    labels = {code: MEASUREMENTS[code] for code in available_metrics}
    units = {code: SELECTED_UNITS[code] for code in available_metrics}
    return hourly, labels, units, set()


def prepare_hourly_validity_mask(
    station_rows: pd.DataFrame,
    hour_columns: list[str],
    month: str,
    input_format: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build a unique-hour availability mask without merging chart values."""

    if input_format == "selected_hourly":
        rows = station_rows.copy()
        available_metrics = {
            code: column
            for code, column in SELECTED_METRIC_COLUMNS.items()
            if column in rows.columns
        }
        active_codes = list(available_metrics)
        duplicate_rows_by_code = {code: 0 for code in active_codes}
        duplicate_mask = rows.duplicated("timestamp", keep="first")
        duplicate_count = int(duplicate_mask.sum())
        duplicate_rows_by_code = {
            code: duplicate_count for code in active_codes
        }

        valid_by_hour = pd.DataFrame(index=pd.DatetimeIndex(rows["timestamp"]))
        for code, column in available_metrics.items():
            raw_values = rows[column].astype("string").str.strip().str.casefold()
            raw_values = raw_values.mask(raw_values.isin(["", "x"]))
            valid_by_hour[code] = pd.to_numeric(
                raw_values, errors="coerce"
            ).notna().to_numpy()
        valid_by_hour = valid_by_hour.groupby(level=0, sort=False).any()
    else:
        rows = station_rows.copy()
        active_codes = list(MEASUREMENTS)
        duplicate_rows_by_code = {code: 0 for code in active_codes}
        duplicate_mask = rows.duplicated(
            ["itemengname", "monitordate"], keep="first"
        )
        duplicate_counts = rows.loc[duplicate_mask, "itemengname"].value_counts()
        duplicate_rows_by_code = {
            code: int(duplicate_counts.get(code, 0)) for code in MEASUREMENTS
        }

        melted = rows.melt(
            id_vars=["itemengname", "monitordate"],
            value_vars=hour_columns,
            var_name="hour_column",
            value_name="raw_value",
        )
        hour_numbers = (
            melted["hour_column"].str.extract(r"(\d{2})$")[0].astype(int)
        )
        melted["timestamp"] = melted["monitordate"] + pd.to_timedelta(
            hour_numbers, unit="h"
        )
        raw_values = melted["raw_value"].astype("string").str.strip().str.casefold()
        raw_values = raw_values.mask(raw_values.isin(["", "x"]))
        melted["is_valid"] = pd.to_numeric(raw_values, errors="coerce").notna()
        valid_by_hour = melted.pivot_table(
            index="timestamp",
            columns="itemengname",
            values="is_valid",
            aggfunc="max",
            fill_value=False,
        )

    month_period = pd.Period(month, freq="M")
    expected_hours = pd.date_range(
        month_period.start_time,
        month_period.end_time.floor("h"),
        freq="h",
    )
    valid_by_hour = valid_by_hour.reindex(
        index=expected_hours,
        columns=active_codes,
        fill_value=False,
    )
    valid_by_hour = valid_by_hour.fillna(False).astype(bool)
    return valid_by_hour, duplicate_rows_by_code


def missing_run_stats(is_valid: pd.Series) -> tuple[int, int]:
    """Count missing-hour runs and return the longest run length."""

    missing = ~is_valid.to_numpy(dtype=bool)
    edges = np.diff(np.r_[False, missing, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    run_lengths = ends - starts
    longest_run = int(run_lengths.max()) if run_lengths.size else 0
    return int(len(run_lengths)), longest_run


def build_completeness_summary(
    valid_by_hour: pd.DataFrame,
    month: str,
    station_name: str,
    site_id: str,
    labels: dict[str, str],
    units: dict[str, str],
    duplicate_rows_by_code: dict[str, int],
) -> pd.DataFrame:
    """Summarise monthly completeness for each station measurement."""

    expected_hours = len(valid_by_hour.index)
    records: list[dict[str, Any]] = []
    for code in valid_by_hour.columns:
        is_valid = valid_by_hour[code]
        valid_hours = int(is_valid.sum())
        gap_count, longest_gap = missing_run_stats(is_valid)
        records.append(
            {
                "月份": month,
                "site_id": site_id,
                "測站": station_name,
                "測項代碼": code,
                "測項": labels.get(code, MEASUREMENTS[code]),
                "單位": units.get(code, ""),
                "預期小時數": expected_hours,
                "有效小時數": valid_hours,
                "缺測小時數": expected_hours - valid_hours,
                "完整率(%)": round(valid_hours / expected_hours * 100, 2)
                if expected_hours
                else np.nan,
                "缺測時段數": gap_count,
                "最長連續缺測(小時)": longest_gap,
                "重複來源列數": duplicate_rows_by_code.get(code, 0),
                "分母假設": "測站與測項整月每小時均應有觀測",
            }
        )
    return pd.DataFrame.from_records(records)


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_station_montage(
    line_paths: list[Path],
    distribution_paths: list[Path],
    output_path: Path,
    month: str,
    station_name: str,
    site_id: str,
) -> None:
    """Tile the station's line and distribution figures."""

    if not line_paths and not distribution_paths:
        return

    distribution_columns = 3
    line_rows = 1 if line_paths else 0
    distribution_rows = (
        len(distribution_paths) + distribution_columns - 1
    ) // distribution_columns

    montage_width = 21.0
    line_tile_height = (montage_width / 2) * (5.0 / 12.0)
    distribution_tile_width = montage_width / distribution_columns
    distribution_tile_height = distribution_tile_width * (4.8 / 11.0)
    figure_height = (
        0.65
        + line_rows * line_tile_height
        + distribution_rows * distribution_tile_height
    )
    fig = plt.figure(figsize=(montage_width, figure_height))
    height_ratios = ([line_tile_height] if line_rows else []) + [
        distribution_tile_height
    ] * distribution_rows
    grid = fig.add_gridspec(
        line_rows + distribution_rows,
        6,
        height_ratios=height_ratios,
        left=0.015,
        right=0.985,
        bottom=0.01,
        top=1.0 - 0.42 / figure_height,
        wspace=0.03,
        hspace=0.08,
    )

    for index, image_path in enumerate(line_paths):
        column_start = index * 3 if len(line_paths) > 1 else 0
        column_end = column_start + 3 if len(line_paths) > 1 else 6
        axis = fig.add_subplot(grid[0, column_start:column_end])
        axis.imshow(plt.imread(image_path))
        axis.set_axis_off()

    for index, image_path in enumerate(distribution_paths):
        axis = fig.add_subplot(
            grid[
                line_rows + index // distribution_columns,
                2 * (index % distribution_columns):2 * (index % distribution_columns + 1),
            ]
        )
        axis.imshow(plt.imread(image_path))
        axis.set_axis_off()

    fig.suptitle(
        f"{month}｜{station_name} (site_id={site_id}) 圖表總覽",
        fontsize=16,
        y=1.0 - 0.08 / figure_height,
    )
    save_figure(fig, output_path)


def format_month_day_tick(value: float, _position: int) -> str:
    """Format a date tick without leading zeroes, such as 1/1."""

    tick_date = mdates.num2date(value)
    return f"{tick_date.month}/{tick_date.day}"


def plot_pollutant_series(
    hourly: pd.DataFrame,
    code: str,
    label: str,
    unit: str,
    month: str,
    station_name: str,
    site_id: str,
    output_path: Path,
) -> None:
    """Plot one pollutant's hourly values in its original measurement unit."""

    fig, axis = plt.subplots(figsize=(12, 5))
    if code in hourly.columns:
        series = hourly[code]
        axis.plot(
            series.index,
            series.values,
            color=POLLUTANT_COLORS[code],
            linewidth=1.0,
        )

    axis.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axis.xaxis.set_major_formatter(FuncFormatter(format_month_day_tick))
    if not hourly.index.empty:
        axis.set_xlim(hourly.index.min(), hourly.index.max())
    axis.tick_params(axis="x", labelrotation=45)
    axis.set_title(f"{month}|{station_name} (site_id={site_id}) | {label}")
    axis.set_xlabel("日期 (來源當地時間)")
    axis.set_ylabel(f"{label} ({unit})" if unit else label)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_path)


def circular_direction_deviation(values: np.ndarray) -> tuple[np.ndarray, float | None, int]:
    """Return signed angular deviations from the circular mean and bad count."""

    finite = values[np.isfinite(values)]
    valid = finite[(finite >= 0) & (finite <= 360)]
    outside_count = int(len(finite) - len(valid))
    if not len(valid):
        return np.array([], dtype=float), None, outside_count

    radians = np.deg2rad(np.mod(valid, 360.0))
    mean_sin = float(np.sin(radians).mean())
    mean_cos = float(np.cos(radians).mean())
    resultant_length = float(np.hypot(mean_sin, mean_cos))
    if resultant_length < 1e-8:
        return np.array([], dtype=float), None, outside_count

    center = float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0)
    deviations = (valid - center + 180.0) % 360.0 - 180.0
    return deviations, center, outside_count


def plot_measurement_distribution(
    hourly: pd.DataFrame,
    code: str,
    label: str,
    unit: str,
    month: str,
    station_name: str,
    site_id: str,
    output_path: Path,
) -> None:
    """Save one figure per metric with its histogram and boxplot side by side."""

    values = (
        hourly[code].dropna().to_numpy(dtype=float)
        if code in hourly.columns
        else np.array([], dtype=float)
    )
    measurement_axis_label = f"{label} ({unit})" if unit else label
    is_direction = code == "WIND_DIREC"
    fig = plt.figure(figsize=(11, 4.8))
    if not len(values):
        hist_axis, box_axis = fig.subplots(1, 2)
        for axis, title in ((hist_axis, "直方圖"), (box_axis, "箱型圖")):
            axis.set_title(title)
            axis.set_xticks([])
            axis.set_yticks([])
        fig.suptitle(f"{month}|{station_name} (site_id={site_id}) | {label}")
        fig.tight_layout(rect=(0, 0.06, 1, 0.93))
        save_figure(fig, output_path)
        return

    if is_direction:
        direction_values = values[(values >= 0) & (values <= 360)]
        hist_axis = fig.add_subplot(1, 2, 1, projection="polar")
        box_axis = fig.add_subplot(1, 2, 2)

        if len(direction_values):
            bins = np.linspace(0.0, 2.0 * np.pi, 17)
            angles = np.deg2rad(np.mod(direction_values, 360.0))
            counts, edges = np.histogram(angles, bins=bins)
            centers = (edges[:-1] + edges[1:]) / 2.0
            hist_axis.bar(
                centers,
                counts,
                width=np.diff(edges),
                align="center",
                color="#0072b2",
                alpha=0.8,
                edgecolor="white",
            )
            hist_axis.set_theta_zero_location("N")
            hist_axis.set_theta_direction(-1)
            hist_axis.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
            hist_axis.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
            hist_axis.set_title("風向頻率", pad=18)
        else:
            hist_axis.set_title("風向頻率", pad=18)
            hist_axis.set_xticks([])
            hist_axis.set_yticks([])

        deviations, center, _ = circular_direction_deviation(values)
        if center is not None and len(deviations):
            box_axis.boxplot(deviations, vert=False, showfliers=True, patch_artist=True,
                             boxprops={"facecolor": "#8ecae6", "alpha": 0.8})
            box_axis.axvline(0, color="#555555", linewidth=0.8)
            box_axis.set_xlabel("相對圓形平均的角度偏差(°)")
            box_axis.set_yticks([])
            box_axis.set_title("箱型圖")
            box_axis.grid(axis="x", alpha=0.25)
        else:
            box_axis.set_title("箱型圖")
            box_axis.set_xticks([])
            box_axis.set_yticks([])
    else:
        hist_axis, box_axis = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 1]})
        hist_axis.hist(values, bins="auto", color="#4c78a8", alpha=0.82, edgecolor="white")
        hist_axis.set_title("直方圖")
        hist_axis.set_xlabel(measurement_axis_label)
        hist_axis.set_ylabel("筆數")
        hist_axis.grid(axis="y", alpha=0.2)

        box_axis.boxplot(
            values,
            vert=False,
            showfliers=True,
            patch_artist=True,
            boxprops={"facecolor": "#8ecae6", "alpha": 0.8},
        )
        box_axis.set_title("箱型圖")
        box_axis.set_xlabel(measurement_axis_label)
        box_axis.set_yticks([])
        box_axis.grid(axis="x", alpha=0.25)

    fig.suptitle(f"{month}|{station_name} (site_id={site_id}) | {label}")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    save_figure(fig, output_path)


def process_station(
    station_rows: pd.DataFrame,
    site_id: str,
    month: str,
    hour_columns: list[str],
    input_format: str,
    output_month_dir: Path,
) -> int:
    """Create one station's completeness report and figures."""

    station_name = station_label(station_rows, site_id)
    folder_name = f"site_{safe_folder_name(normalise_site_id(site_id))}_{safe_folder_name(station_name)}"
    station_dir = output_month_dir / folder_name
    distributions_dir = station_dir / "distributions"

    valid_by_hour, duplicate_rows_by_code = prepare_hourly_validity_mask(
        station_rows, hour_columns, month, input_format
    )
    if input_format == "selected_hourly":
        active_codes = [
            code
            for code, column in SELECTED_METRIC_COLUMNS.items()
            if column in station_rows.columns
        ]
        report_labels = {code: MEASUREMENTS[code] for code in active_codes}
        report_units = {code: SELECTED_UNITS[code] for code in active_codes}
    else:
        report_labels, report_units, _ = measurement_metadata(station_rows)

    station_dir.mkdir(parents=True, exist_ok=True)
    completeness_summary = build_completeness_summary(
        valid_by_hour,
        month,
        station_name,
        site_id,
        report_labels,
        report_units,
        duplicate_rows_by_code,
    )
    completeness_summary.to_csv(
        station_dir / "completeness_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    saved = 0

    try:
        if input_format == "selected_hourly":
            hourly, labels, units, conflicting_units = prepare_selected_hourly_data(
                station_rows, month
            )
        else:
            hourly, labels, units, conflicting_units = prepare_hourly_data(
                station_rows, hour_columns, month
            )
    except ValueError as error:
        print(
            f"略過 {month} site_id={site_id} 的其他圖表；完整度報表已輸出：{error}",
            file=sys.stderr,
        )
        return saved

    for code in sorted(conflicting_units):
        print(
            f"警告：{month} site_id={site_id} 的 {code} 單位不一致，相關圖表略過。",
            file=sys.stderr,
        )

    line_paths: list[Path] = []
    for code in POLLUTANTS:
        if code not in hourly.columns or code in conflicting_units:
            continue
        line_path = station_dir / f"{code.lower()}_hourly_line.png"
        plot_pollutant_series(
            hourly,
            code,
            labels.get(code, MEASUREMENTS[code]),
            units.get(code, ""),
            month,
            station_name,
            site_id,
            line_path,
        )
        line_paths.append(line_path)
        saved += 1

    # Save each measurement's histogram and boxplot together in its own figure.
    distribution_paths: list[Path] = []
    for code in MEASUREMENTS:
        if code not in hourly.columns:
            continue
        if code in conflicting_units:
            continue
        distribution_path = (
            distributions_dir
            / f"{safe_folder_name(code.lower())}_histogram_boxplot.png"
        )
        plot_measurement_distribution(
            hourly,
            code,
            labels.get(code, MEASUREMENTS[code]),
            units.get(code, ""),
            month,
            station_name,
            site_id,
            distribution_path,
        )
        distribution_paths.append(distribution_path)
        saved += 1

    if line_paths or distribution_paths:
        create_station_montage(
            line_paths,
            distribution_paths,
            station_dir / "station_all_charts_montage.png",
            month,
            station_name,
            site_id,
        )
        saved += 1
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument(
        "--repaired",
        action="store_true",
        help=(
            "改用短期線性插值、長期 IDW 修復資料夾，並將圖表存到獨立輸出資料夾。"
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="輸入資料夾；未指定時依 --repaired 選擇原始或修復資料夾。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="輸出資料夾；未指定時依 --repaired 選擇不同輸出資料夾。",
    )
    parser.add_argument(
        "--month",
        help="只處理指定月份 (YYYY-MM) ，例如 2025-01；預設處理所有月份。",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    args.input_dir = args.input_dir or (
        DEFAULT_REPAIRED_INPUT_DIR if args.repaired else DEFAULT_INPUT_DIR
    )
    args.output_dir = args.output_dir or (
        DEFAULT_REPAIRED_OUTPUT_DIR if args.repaired else DEFAULT_OUTPUT_DIR
    )

    if args.month and not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", args.month):
        parser.error("--month 必須使用有效的 YYYY-MM 格式，例如 2025-01")

    configure_plot_style()
    try:
        monthly_files = find_monthly_files(args.input_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if args.month:
        monthly_files = [entry for entry in monthly_files if entry[0] == args.month]
        if not monthly_files:
            parser.error(f"在 {args.input_dir} 找不到 {args.month} 的月資料 CSV")

    print(f"找到 {len(monthly_files)} 個月份 CSV。")
    total_stations = 0
    total_figures = 0
    failed_months = 0

    for month, path in monthly_files:
        try:
            month_df, hour_columns, input_format = read_month(path, month)
            month_df = filter_station_frame(month_df, config, "siteid")
        except (OSError, ValueError, pd.errors.ParserError) as error:
            failed_months += 1
            print(f"略過 {path.name}：{error}", file=sys.stderr)
            continue

        output_month_dir = args.output_dir / month
        station_count = 0
        figure_count = 0
        for raw_site_id, station_rows in month_df.groupby("siteid", sort=False):
            site_id = str(raw_site_id)
            try:
                figure_count += process_station(
                    station_rows,
                    site_id,
                    month,
                    hour_columns,
                    input_format,
                    output_month_dir,
                )
                station_count += 1
            except (ValueError, KeyError) as error:
                print(
                    f"略過 {month} site_id={site_id}：{error}",
                    file=sys.stderr,
                )

        total_stations += station_count
        total_figures += figure_count
        print(f"{month}: 完成 {station_count} 個測站，儲存 {figure_count} 張圖。")

    print(
        f"處理完成：{total_stations} 個測站月份、{total_figures} 張圖；"
        f"無法讀取的月份 CSV 共 {failed_months} 個。"
    )
    return 1 if failed_months == len(monthly_files) else 0


if __name__ == "__main__":
    raise SystemExit(main())
