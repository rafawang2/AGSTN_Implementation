"""Validate reshaped monthly rows before official recovery and repair.

The raw MOENV archive may legitimately omit station-hour rows. Those missing
rows are reported as recoverable source gaps and do not stop the pipeline;
structural errors (wrong stations, duplicate station/timestamps, malformed
timestamps or unexpected columns) stop it before any official backfill.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from make_air_quality_tensor import parse_float
from preprocess_config import (
    MONTHLY_COLUMNS, OUTPUT_COLUMNS, ROOT, add_config_argument, load_config,
    normalize_station_id, select_station_ids, station_sort_key,
)
from reshape_moenv_air_quality import load_station_metadata


DEFAULT_INPUT_DIR = ROOT / "data/monthly_output"
DEFAULT_REPORT_DIR = ROOT / "outputs/air_quality_monthly_check"
MONTH_FILE = re.compile(r"^air_quality_hourly_selected_(\d{4}-\d{2})\.csv$")
LOCAL_TZ = dt.timezone(dt.timedelta(hours=8))
SUMMARY_COLUMNS = [
    "month", "expected_rows", "actual_rows", "missing_rows", "unexpected_rows",
    "duplicate_keys", "stations_found", "expected_so2_values", "missing_so2_values",
    "expected_pm25_values", "missing_pm25_values", "status",
]


def month_range(start: dt.date, end: dt.date) -> list[str]:
    current = start.replace(day=1)
    last = end.replace(day=1)
    months = []
    while current <= last:
        months.append(current.strftime("%Y-%m"))
        current = (current.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return months


def month_dates(month: str, start: dt.date, end: dt.date) -> list[dt.date]:
    first = dt.date.fromisoformat(f"{month}-01")
    next_month = (first.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    last = next_month - dt.timedelta(days=1)
    begin, finish = max(first, start), min(last, end)
    if begin > finish:
        return []
    return [begin + dt.timedelta(days=offset) for offset in range((finish - begin).days + 1)]


def expected_keys(month: str, station_ids: list[str], start: dt.date, end: dt.date) -> set[tuple[str, str]]:
    return {
        (sid, f"{date.isoformat()}T{hour:02d}:00:00+08:00")
        for date in month_dates(month, start, end)
        for hour in range(24)
        for sid in station_ids
    }


def parse_timestamp(raw: str, path: Path, line: int) -> str:
    try:
        timestamp = dt.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        timestamp = timestamp.replace(tzinfo=LOCAL_TZ) if timestamp.tzinfo is None else timestamp.astimezone(LOCAL_TZ)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}:{line} 的 timestamp_local 無法解析：{raw!r}") from error
    if timestamp.minute or timestamp.second or timestamp.microsecond:
        raise ValueError(f"{path}:{line} 的 timestamp_local 不是整點：{raw!r}")
    return timestamp.isoformat()


def validate_month_file(
    path: Path, month: str, station_ids: list[str], start: dt.date, end: dt.date,
) -> tuple[dict[str, Any], set[tuple[str, str]]]:
    expected = expected_keys(month, station_ids, start, end)
    actual: set[tuple[str, str]] = set()
    duplicate_keys = 0
    stations: set[str] = set()
    missing_values = {code: 0 for code in MONTHLY_COLUMNS}
    value_counts = {code: 0 for code in MONTHLY_COLUMNS}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if fields != OUTPUT_COLUMNS:
            missing = sorted(set(OUTPUT_COLUMNS) - set(fields))
            extra = sorted(set(fields) - set(OUTPUT_COLUMNS))
            details = []
            if missing:
                details.append("缺少欄位：" + ", ".join(missing))
            if extra:
                details.append("多出欄位：" + ", ".join(extra))
            raise ValueError(f"{path.name} 欄位不符合整理後格式（{'；'.join(details) or '順序錯誤'}）。")
        for row in reader:
            sid = normalize_station_id(row["site_id"])
            if sid not in station_ids:
                raise ValueError(f"{path}:{reader.line_num} 出現未設定的測站 ID：{sid!r}")
            timestamp = parse_timestamp(row["timestamp_local"], path, reader.line_num)
            date_text = row["monitor_date"].strip()
            try:
                hour = int(row["hour"])
                parsed_date = dt.date.fromisoformat(date_text)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num} 的 monitor_date/hour 無法解析。") from error
            expected_timestamp = f"{date_text}T{hour:02d}:00:00+08:00"
            key = (sid, timestamp)
            if parsed_date.strftime("%Y-%m") != month or not 0 <= hour <= 23 or timestamp != expected_timestamp:
                raise ValueError(f"{path}:{reader.line_num} 的日期、月份、hour 與 timestamp_local 不一致。")
            if key in actual:
                duplicate_keys += 1
            actual.add(key)
            stations.add(sid)
            for code, column in MONTHLY_COLUMNS.items():
                if parse_float(row[column]) is None:
                    missing_values[code] += 1
                else:
                    value_counts[code] += 1
    unexpected = actual - expected
    missing_rows = expected - actual
    # A missing station-hour row represents one missing cell for each kept
    # measurement, in addition to blank/non-numeric cells in rows that exist.
    for code in MONTHLY_COLUMNS:
        missing_values[code] += len(missing_rows)
    if duplicate_keys:
        raise ValueError(f"{path.name} 有 {duplicate_keys} 個重複的測站／時間鍵。")
    if unexpected:
        preview = ", ".join(f"{sid}/{timestamp}" for sid, timestamp in sorted(unexpected)[:3])
        raise ValueError(f"{path.name} 有超出檢查期間的資料列：{preview}")
    summary = {
        "month": month, "expected_rows": len(expected), "actual_rows": len(actual),
        "missing_rows": len(missing_rows), "unexpected_rows": len(unexpected),
        "duplicate_keys": duplicate_keys, "stations_found": len(stations),
        "expected_so2_values": len(expected), "missing_so2_values": missing_values["SO2"],
        "expected_pm25_values": len(expected), "missing_pm25_values": missing_values["PM2.5"],
        "status": "OK" if not missing_rows and not any(missing_values.values()) else "SOURCE_GAPS",
    }
    return summary, missing_rows


def validate_monthly_directory(
    input_dir: Path, metadata_path: Path, config_path: Path,
    start: dt.date, end: dt.date, report_dir: Path,
) -> dict[str, Any]:
    config = load_config(config_path)
    metadata = load_station_metadata(metadata_path)
    station_ids = select_station_ids(metadata, config)
    expected_months = month_range(start, end)
    files = {match.group(1): path for path in input_dir.glob("*.csv") if (match := MONTH_FILE.fullmatch(path.name))}
    missing_files = [month for month in expected_months if month not in files]
    if missing_files:
        raise FileNotFoundError("缺少逐時月 CSV：" + ", ".join(missing_files))
    summaries = []
    missing_rows = []
    for month in expected_months:
        summary, rows = validate_month_file(files[month], month, station_ids, start, end)
        summaries.append(summary)
        missing_rows.extend({"month": month, "site_id": sid, "timestamp_local": timestamp} for sid, timestamp in sorted(rows))
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "monthly_count_check.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader(); writer.writerows(summaries)
    with (report_dir / "missing_source_rows.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["month", "site_id", "timestamp_local"], lineterminator="\n")
        writer.writeheader(); writer.writerows(missing_rows)
    result = {
        "status": "OK" if all(row["status"] == "OK" for row in summaries) else "SOURCE_GAPS",
        "input_dir": str(input_dir.resolve()), "station_ids": station_ids,
        "measurements": list(MONTHLY_COLUMNS), "months": summaries,
        "missing_source_rows": len(missing_rows),
    }
    (report_dir / "monthly_count_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/air_quality/raw/aqx_p_07.csv")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--start-date", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    parser.add_argument("--end-date", type=dt.date.fromisoformat, default=dt.date(2025, 12, 31))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.start_date > args.end_date:
        raise SystemExit("--start-date 不可晚於 --end-date。")
    try:
        result = validate_monthly_directory(args.input_dir, args.metadata, args.config, args.start_date, args.end_date, args.report_dir)
    except (OSError, ValueError) as error:
        print(f"ERROR: 月資料檢查失敗：{error}")
        return 1
    print(f"月資料檢查：{result['status']}；測站 {len(result['station_ids'])} 個；測項：SO2、PM2.5")
    for row in result["months"]:
        print(f"  {row['month']}: {row['actual_rows']:,}/{row['expected_rows']:,} 列；"
              f"缺少列 {row['missing_rows']:,}；SO2 缺值 {row['missing_so2_values']:,}；"
              f"PM2.5 缺值 {row['missing_pm25_values']:,}；{row['status']}")
    missing_cells = sum(row["missing_so2_values"] + row["missing_pm25_values"] for row in result["months"])
    if result["missing_source_rows"]:
        print(f"原始資料缺少 {result['missing_source_rows']:,} 個測站／小時列，將交由官方資料回補。")
    else:
        print("測站／小時資料列數完整。")
    if missing_cells:
        print(f"目前仍有 {missing_cells:,} 個 SO2／PM2.5 缺值格，官方回補後再由線性插值與 IDW 修復。")
    else:
        print("SO2／PM2.5 數值格完整。")
    print(f"檢查報表：{args.report_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
