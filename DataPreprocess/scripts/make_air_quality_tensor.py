"""Convert final hourly monthly CSVs into SO2 and PM2.5 tensors.

The output axis order is::

    (measurement, station, time)

With the default options in this project, the result is::

    2 measurements x configured stations x (365 days x 24 hours)
    = (2, N, 8760)

The measurements are SO2 and PM2.5. Missing or invalid observations are
represented by NaN. By default the script reads monthly_output AFTER official
annual observations have been recovered by backfill_official_air_quality.py.
Explicit raw AQX_P_15 inputs are still supported for compatibility.

Example::

    python scripts/make_air_quality_tensor.py

The combined tensor is saved as a compressed NumPy ``.npz`` file for
backwards compatibility.  The preferred final outputs are one compressed
``.npz`` file per measurement, with shape ``(station, time)``; one wide-format
CSV is also written for each measurement.  A companion JSON file records the
axis order, measurement names, station names and timestamps.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from preprocess_config import (
    MEASUREMENTS, MONTHLY_COLUMNS, PreprocessConfig, add_config_argument,
    load_config, select_station_ids,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/monthly_output"
DEFAULT_METADATA = PROJECT_ROOT / "data/air_quality/raw/aqx_p_07.csv"
DEFAULT_METADATA_FALLBACK = PROJECT_ROOT / "data/AQX_P_07_Resource/aqx_p_07.csv"
DEFAULT_START_DATE = dt.date(2025, 1, 1)
DEFAULT_END_DATE = dt.date(2025, 12, 31)
DEFAULT_OUTPUT = PROJECT_ROOT / (
    "data/air_quality/processed/air_quality_tensor_2025.npz"
)

MEASUREMENT_FILE_STEMS = MONTHLY_COLUMNS
MEASUREMENT_INDEX = {
    source_code.casefold(): index
    for index, (source_code, _display_name) in enumerate(MEASUREMENTS)
}

DATE_PATTERN = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")


def normalise_key(value: Any) -> str:
    """Make CSV field names comparable across casing and punctuation."""

    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def normalise_site_id(value: Any) -> str:
    """Normalise numeric station IDs so metadata and observations can join."""

    text = "" if value is None else str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[+-]?\d+", text):
        return str(int(text))
    return text


def station_sort_key(site_id: str) -> tuple[int, int | str, str]:
    """Sort numeric station IDs numerically, then non-numeric IDs."""

    try:
        return (0, int(site_id), site_id)
    except ValueError:
        return (1, site_id, site_id)


def parse_date(value: Any) -> dt.date | None:
    """Parse YYYY-MM-DD or YYYY/MM/DD values from the source CSV."""

    match = DATE_PATTERN.search("" if value is None else str(value))
    if not match:
        return None
    try:
        return dt.date(
            int(match.group(1)), int(match.group(2)), int(match.group(3))
        )
    except ValueError:
        return None


def parse_float(value: Any) -> float | None:
    """Convert a source cell to float; return None for missing values."""

    text = "" if value is None else str(value).strip()
    if not text or text.casefold() in {
        "x",
        "-",
        "na",
        "n/a",
        "nan",
        "null",
    }:
        return None
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def parse_cli_date(value: str) -> dt.date:
    parsed = parse_date(value)
    if parsed is None:
        raise argparse.ArgumentTypeError(
            f"日期格式錯誤：{value!r}，請使用 YYYY-MM-DD。"
        )
    return parsed


def resolve_metadata_path(path: Path) -> Path:
    """Use the downloaded metadata first, with the project resource as fallback."""

    if path.is_file():
        return path
    if path == DEFAULT_METADATA and DEFAULT_METADATA_FALLBACK.is_file():
        return DEFAULT_METADATA_FALLBACK
    return path


def load_station_metadata(path: Path) -> dict[str, dict[str, str]]:
    """Load station metadata needed to select and label configured stations."""

    path = resolve_metadata_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 AQX_P_07 測站資料：{path}")

    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"AQX_P_07 CSV 沒有欄位標題：{path}")

        fields = {normalise_key(name): name for name in reader.fieldnames}
        required = {"siteid", "sitename", "county"}
        missing = sorted(required - set(fields))
        if missing:
            raise ValueError(
                f"{path.name} 缺少必要欄位：{', '.join(missing)}"
            )

        metadata: dict[str, dict[str, str]] = {}
        for row in reader:
            site_id = normalise_site_id(row.get(fields["siteid"], ""))
            if not site_id:
                continue
            metadata[site_id] = {
                "site_name": str(row.get(fields["sitename"], "")).strip(),
                "county": str(row.get(fields["county"], "")).strip(),
            }

    if not metadata:
        raise ValueError(f"AQX_P_07 沒有可用的測站資料：{path}")
    return metadata


def parse_station_ids(value: str) -> list[str]:
    """Parse comma- or whitespace-separated station IDs."""

    ids = [normalise_site_id(item) for item in re.split(r"[,\s]+", value)]
    ids = [site_id for site_id in ids if site_id]
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError("--station-ids 不可包含重複的測站 ID。")
    return ids


def select_stations(
    metadata: dict[str, dict[str, str]],
    *,
    county: str | None,
    station_ids_text: str | None,
    config: PreprocessConfig,
) -> list[str]:
    """Select any nonempty configured subset, sorted by station ID."""
    return select_station_ids(
        metadata, config, county=county,
        station_ids=parse_station_ids(station_ids_text) if station_ids_text is not None else None,
    )


def find_raw_files(input_dir: Path) -> list[Path]:
    """Return CSV files that look like raw AQX_P_15 daily-wide files."""

    if not input_dir.is_dir():
        raise FileNotFoundError(f"找不到 raw data 資料夾：{input_dir}")

    candidates: list[Path] = []
    for path in sorted(input_dir.glob("*.csv")):
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream), [])
        header_keys = {normalise_key(name) for name in header}
        if {
            "siteid",
            "itemengname",
            "monitordate",
            "monitorvalue00",
        }.issubset(header_keys):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"{input_dir} 中找不到 AQX_P_15 raw CSV。"
            "檔案應包含 siteid、itemengname、monitordate、monitorvalue00。"
        )
    return candidates


def build_time_axis(
    start_date: dt.date, end_date: dt.date
) -> tuple[list[tuple[str, int]], list[str]]:
    """Build all local Asia/Taipei hourly keys and ISO timestamp labels."""

    if start_date > end_date:
        raise ValueError("--start-date 不可晚於 --end-date。")

    keys: list[tuple[str, int]] = []
    labels: list[str] = []
    current = start_date
    while current <= end_date:
        date_text = current.isoformat()
        for hour in range(24):
            keys.append((date_text, hour))
            labels.append(f"{date_text}T{hour:02d}:00:00+08:00")
        current += dt.timedelta(days=1)
    return keys, labels


def build_tensor(
    input_files: list[Path],
    station_ids: list[str],
    *,
    start_date: dt.date,
    end_date: dt.date,
) -> tuple[np.ndarray, dict[str, int]]:
    """Read raw files and return values with shape (2, N, hours)."""

    time_keys, _timestamps = build_time_axis(start_date, end_date)
    time_index = {key: index for index, key in enumerate(time_keys)}
    station_index = {site_id: index for index, site_id in enumerate(station_ids)}

    values = np.full(
        (len(MEASUREMENTS), len(station_ids), len(time_keys)),
        np.nan,
        dtype=np.float32,
    )
    filled = np.zeros(values.shape, dtype=bool)
    stats = {
        "source_files": 0,
        "source_rows_used": 0,
        "valid_values": 0,
        "duplicate_values": 0,
        "conflicting_values": 0,
    }

    required_value_fields = [f"monitorvalue{hour:02d}" for hour in range(24)]
    for path in input_files:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                continue
            field_map = {
                normalise_key(name): name for name in reader.fieldnames
            }
            required = {
                "siteid",
                "itemengname",
                "monitordate",
                *required_value_fields,
            }
            missing = sorted(required - set(field_map))
            if missing:
                raise ValueError(
                    f"{path.name} 缺少必要欄位：{', '.join(missing)}"
                )

            stats["source_files"] += 1
            for row in reader:
                site_id = normalise_site_id(row.get(field_map["siteid"], ""))
                station_position = station_index.get(site_id)
                if station_position is None:
                    continue

                item_code = str(
                    row.get(field_map["itemengname"], "")
                ).strip()
                measurement_position = MEASUREMENT_INDEX.get(item_code.casefold())
                if measurement_position is None:
                    continue

                monitor_date = parse_date(
                    row.get(field_map["monitordate"], "")
                )
                if monitor_date is None or not (
                    start_date <= monitor_date <= end_date
                ):
                    continue

                date_text = monitor_date.isoformat()
                stats["source_rows_used"] += 1
                for hour in range(24):
                    time_position = time_index[(date_text, hour)]
                    number = parse_float(
                        row.get(field_map[f"monitorvalue{hour:02d}"], "")
                    )
                    if number is None:
                        continue

                    if filled[
                        measurement_position, station_position, time_position
                    ]:
                        stats["duplicate_values"] += 1
                        current = values[
                            measurement_position,
                            station_position,
                            time_position,
                        ]
                        if not np.isclose(float(current), number):
                            stats["conflicting_values"] += 1
                        # Keep the first value to make duplicate handling
                        # deterministic.
                        continue

                    values[
                        measurement_position,
                        station_position,
                        time_position,
                    ] = number
                    filled[
                        measurement_position,
                        station_position,
                        time_position,
                    ] = True
                    stats["valid_values"] += 1

    if stats["source_files"] == 0:
        raise ValueError("沒有讀取到符合格式的 AQX_P_15 raw CSV。")
    if stats["valid_values"] == 0:
        raise ValueError("指定日期、測站與測項沒有可用的觀測值。")
    return values, stats


def find_monthly_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("air_quality_hourly_selected_????-??.csv"))
    if not files:
        raise FileNotFoundError(f"{input_dir} 中找不到逐時月 CSV；請先整理月資料並回補官方觀測。")
    return files


def build_monthly_tensor(
    input_files: list[Path], station_ids: list[str], *,
    start_date: dt.date, end_date: dt.date,
) -> tuple[np.ndarray, dict[str, int]]:
    """Use recovered monthly observations instead of bypassing the backfill."""
    time_keys, _ = build_time_axis(start_date, end_date)
    time_index = {key: index for index, key in enumerate(time_keys)}
    station_index = {sid: index for index, sid in enumerate(station_ids)}
    values = np.full((len(MEASUREMENTS), len(station_ids), len(time_keys)), np.nan, dtype=np.float32)
    stats = {"source_files": 0, "source_rows_used": 0, "valid_values": 0,
             "duplicate_values": 0, "conflicting_values": 0}
    seen: set[tuple[str, str, int]] = set()
    local_tz = dt.timezone(dt.timedelta(hours=8))
    for path in input_files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise ValueError(f"{path} 沒有 CSV 標題。")
            fields = {normalise_key(name): name for name in reader.fieldnames}
            required = {"siteid", "timestamplocal", *MONTHLY_COLUMNS.values()}
            if not required.issubset(fields):
                raise ValueError(f"{path} 缺少 site_id、timestamp_local、so2、pm25 欄位。")
            stats["source_files"] += 1
            for row in reader:
                sid = normalise_site_id(row[fields["siteid"]])
                if sid not in station_index:
                    continue
                try:
                    timestamp = dt.datetime.fromisoformat(row[fields["timestamplocal"]].replace("Z", "+00:00"))
                    timestamp = timestamp.replace(tzinfo=local_tz) if timestamp.tzinfo is None else timestamp.astimezone(local_tz)
                except ValueError as error:
                    raise ValueError(f"{path}:{reader.line_num} 的 timestamp_local 無效。") from error
                if timestamp.minute or timestamp.second or timestamp.microsecond:
                    raise ValueError(f"{path}:{reader.line_num} 必須是整點逐時觀測。")
                if not start_date <= timestamp.date() <= end_date:
                    continue
                date_text, hour = timestamp.date().isoformat(), timestamp.hour
                key = sid, date_text, hour
                if key in seen:
                    raise ValueError(f"逐時月資料有重複測站／時間：{key}")
                seen.add(key)
                stats["source_rows_used"] += 1
                for m, (code, _) in enumerate(MEASUREMENTS):
                    number = parse_float(row[fields[MONTHLY_COLUMNS[code]]])
                    if number is not None:
                        values[m, station_index[sid], time_index[(date_text, hour)]] = number
                        stats["valid_values"] += 1
    if stats["valid_values"] == 0:
        raise ValueError("指定日期、測站與測項沒有可用的月資料觀測值。")
    return values, stats


def save_tensor(
    output_path: Path,
    values: np.ndarray,
    *,
    station_ids: list[str],
    station_metadata: dict[str, dict[str, str]],
    timestamps: list[str],
    start_date: dt.date,
    end_date: dt.date,
    county: str | None,
    stats: dict[str, int],
    measurement_csv_files: dict[str, str],
    measurement_tensor_files: dict[str, str] | None = None,
    source: dict[str, Any] | None = None,
) -> Path:
    """Save the tensor and a JSON sidecar describing all axes."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    measurement_codes = [code for code, _display_name in MEASUREMENTS]
    measurement_names = [name for _code, name in MEASUREMENTS]

    np.savez_compressed(
        output_path,
        values=values,
        measurement_codes=np.asarray(measurement_codes),
        measurement_names=np.asarray(measurement_names),
        station_ids=np.asarray(station_ids),
        station_names=np.asarray(
            [station_metadata[site_id]["site_name"] for site_id in station_ids]
        ),
        counties=np.asarray(
            [station_metadata[site_id]["county"] for site_id in station_ids]
        ),
        timestamps=np.asarray(timestamps),
    )

    sidecar = output_path.with_suffix(".json")
    description = {
        "axis_order": ["measurement", "station", "time"],
        "shape": list(values.shape),
        "measurement_codes": measurement_codes,
        "measurement_names": measurement_names,
        "station_ids": station_ids,
        "station_names": [
            station_metadata[site_id]["site_name"] for site_id in station_ids
        ],
        "county": county,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hours": len(timestamps),
        "timestamps": timestamps,
        "timezone": "Asia/Taipei (+08:00)",
        "missing_values": "NaN",
        "measurement_csv_files": measurement_csv_files,
        "measurement_tensor_files": measurement_tensor_files or {},
        "stats": stats,
        "source": source,
    }
    sidecar.write_text(
        json.dumps(description, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sidecar


def save_measurement_tensors(
    output_path: Path,
    values: np.ndarray,
    *,
    station_ids: list[str],
    station_metadata: dict[str, dict[str, str]],
    timestamps: list[str],
    start_date: dt.date,
    end_date: dt.date,
    county: str | None,
    stats: dict[str, int],
    source: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Save one final two-dimensional NPZ tensor for each measurement.

    The combined ``(measurement, station, time)`` file remains useful to
    existing consumers, but downstream forecasting code can load the split
    files directly.  Every split file uses the unambiguous axis order
    ``(station, time)`` and therefore has the requested ``N x 8760`` shape
    for a complete 2025 run.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    station_names = [station_metadata[sid]["site_name"] for sid in station_ids]
    counties = [station_metadata[sid]["county"] for sid in station_ids]
    paths: dict[str, Path] = {}
    for measurement_position, (code, display_name) in enumerate(MEASUREMENTS):
        file_stem = MEASUREMENT_FILE_STEMS[code]
        path = output_path.with_name(f"{output_path.stem}_{file_stem}.npz")
        split_values = np.asarray(values[measurement_position], dtype=np.float32)
        np.savez_compressed(
            path,
            values=split_values,
            measurement_code=np.asarray(code),
            measurement_name=np.asarray(display_name),
            station_ids=np.asarray(station_ids),
            station_names=np.asarray(station_names),
            counties=np.asarray(counties),
            timestamps=np.asarray(timestamps),
        )
        description = {
            "axis_order": ["station", "time"],
            "shape": list(split_values.shape),
            "measurement_code": code,
            "measurement_name": display_name,
            "station_ids": station_ids,
            "station_names": station_names,
            "counties": counties,
            "county": county,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hours": len(timestamps),
            "timestamps": timestamps,
            "timezone": "Asia/Taipei (+08:00)",
            "missing_values": "NaN",
            "stats": stats,
            "source": source,
            "combined_tensor": output_path.name,
        }
        path.with_suffix(".json").write_text(
            json.dumps(description, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths[code] = path
    return paths


def save_measurement_csvs(
    output_path: Path,
    values: np.ndarray,
    *,
    station_ids: list[str],
    station_metadata: dict[str, dict[str, str]],
    timestamps: list[str],
) -> dict[str, Path]:
    """Write one wide-format CSV for each measurement.

    Each file has one row per station.  The time axis is represented by
    timestamp_1_value ... timestamp_8760_value columns, so every measurement
    CSV contains N data rows and 8760 hourly value columns with the default
    settings.  The actual timestamp represented by each column is stored in
    the companion JSON metadata.
    Missing tensor values are written as empty CSV cells.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_paths: dict[str, Path] = {}
    header = ["site_id", "site_name", "county"] + [
        f"timestamp_{time_position + 1}_value"
        for time_position in range(len(timestamps))
    ]

    for measurement_position, (code, _display_name) in enumerate(MEASUREMENTS):
        file_stem = MEASUREMENT_FILE_STEMS[code]
        csv_path = output_path.with_name(
            f"{output_path.stem}_{file_stem}.csv"
        )
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)

            for station_position, site_id in enumerate(station_ids):
                station_info = station_metadata[site_id]
                row = [
                    site_id,
                    station_info["site_name"],
                    station_info["county"],
                ]
                for time_position in range(len(timestamps)):
                    number = values[
                        measurement_position,
                        station_position,
                        time_position,
                    ]
                    # The tensor uses float32 for compact storage.  Six
                    # significant digits remove binary floating-point display
                    # artefacts while retaining the precision of the source.
                    value = "" if np.isnan(number) else format(float(number), ".6g")
                    row.append(value)
                writer.writerow(row)

        csv_paths[code] = csv_path

    return csv_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="將已完成修復且確認零缺值的逐時月 CSV 轉成 SO2／PM2.5 tensors。"
    )
    add_config_argument(parser)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"逐時月 CSV 資料夾；預設：{DEFAULT_INPUT_DIR}",
    )
    parser.add_argument("--input-format", choices=("auto", "monthly", "raw"), default="auto",
                        help="預設辨識逐時月 CSV；舊的 AQX_P_15 raw 格式也可明確指定。")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help=f"AQX_P_07 測站資料；預設：{DEFAULT_METADATA}",
    )
    parser.add_argument(
        "--county",
        help="覆寫參數檔的縣市限制。",
    )
    parser.add_argument(
        "--station-ids",
        help=(
            "覆寫參數檔的測站 ID，以逗號或空白分隔；可指定任意數量。"
        ),
    )
    parser.add_argument(
        "--start-date",
        type=parse_cli_date,
        default=DEFAULT_START_DATE,
        help=f"起始日期；預設：{DEFAULT_START_DATE}",
    )
    parser.add_argument(
        "--end-date",
        type=parse_cli_date,
        default=DEFAULT_END_DATE,
        help=f"結束日期；預設：{DEFAULT_END_DATE}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"輸出的 NPZ 檔案；預設：{DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="要求輸入已完成修復；有任何 SO2／PM2.5 缺值時直接失敗。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    args.county = args.county or config.county
    if args.start_date > args.end_date:
        raise ValueError("--start-date 不可晚於 --end-date。")

    metadata = load_station_metadata(args.metadata)
    station_ids = select_stations(
        metadata,
        county=args.county,
        station_ids_text=args.station_ids,
        config=config,
    )
    input_format = args.input_format
    if input_format == "auto":
        input_format = "monthly" if list(args.input_dir.glob("air_quality_hourly_selected_????-??.csv")) else "raw"
    input_files = (find_monthly_files if input_format == "monthly" else find_raw_files)(args.input_dir)
    _time_keys, timestamps = build_time_axis(args.start_date, args.end_date)

    values, stats = (build_monthly_tensor if input_format == "monthly" else build_tensor)(
        input_files,
        station_ids,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    missing_count = int(np.count_nonzero(~np.isfinite(values)))
    if args.require_complete and missing_count:
        raise ValueError(
            f"--require-complete 要求零缺值，但目前仍有 {missing_count:,} 格缺值；"
            "請先完成官方回補、線性插值與 IDW 修復。"
        )
    source = {
        "format": input_format,
        "input_dir": str(args.input_dir.resolve()),
        "files": [
            {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in input_files
        ],
    }
    measurement_tensor_paths = save_measurement_tensors(
        args.output,
        values,
        station_ids=station_ids,
        station_metadata=metadata,
        timestamps=timestamps,
        start_date=args.start_date,
        end_date=args.end_date,
        county=args.county,
        stats=stats,
        source=source,
    )
    measurement_csv_paths = save_measurement_csvs(
        args.output,
        values,
        station_ids=station_ids,
        station_metadata=metadata,
        timestamps=timestamps,
    )
    sidecar = save_tensor(
        args.output,
        values,
        station_ids=station_ids,
        station_metadata=metadata,
        timestamps=timestamps,
        start_date=args.start_date,
        end_date=args.end_date,
        county=args.county,
        stats=stats,
        measurement_csv_files={
            code: path.name for code, path in measurement_csv_paths.items()
        },
        measurement_tensor_files={
            code: path.name for code, path in measurement_tensor_paths.items()
        },
        source=source,
    )

    print(f"輸入格式：{input_format}（monthly 會保留官方年度觀測回補結果）")
    print(f"輸入檔案：{stats['source_files']} 個")
    print(f"測項：{len(MEASUREMENTS)} 個")
    print(f"測站：{len(station_ids)} 個（{args.county}）")
    print(f"時間：{args.start_date} ~ {args.end_date}，共 {len(timestamps)} 小時")
    print(f"combined tensor shape：{values.shape}")
    print(f"有效值：{stats['valid_values']:,}；缺值：{missing_count:,}")
    if stats["conflicting_values"]:
        print(
            f"警告：發現 {stats['conflicting_values']:,} 筆衝突重複值，已保留第一筆。"
        )
    print(f"NPZ 輸出：{args.output}")
    for measurement_position, (code, _display_name) in enumerate(MEASUREMENTS):
        path = measurement_tensor_paths[code]
        print(f"{code} tensor 輸出：{path}（shape={values[measurement_position].shape}）")
    for code, path in measurement_csv_paths.items():
        print(f"{code} CSV 輸出：{path}")
    print(f"Metadata 輸出：{sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
