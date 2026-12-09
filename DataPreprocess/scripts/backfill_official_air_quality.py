"""Recover missing monthly observations from official annual station CSVs.

Only SO2/PM2.5 cells without a finite number are filled. Existing numeric
observations (including anomalies handled by the next stage) are retained.
Official quality flags and negative concentrations never become observations.
Missing station-hour rows are added on a complete local calendar-month grid.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from make_air_quality_tensor import parse_float
from preprocess_config import (
    MONTHLY_COLUMNS, OUTPUT_COLUMNS, ROOT, PreprocessConfig,
    add_config_argument, load_config, normalize_station_id, select_station_ids,
    station_sort_key,
)
from reshape_moenv_air_quality import (
    load_station_metadata, make_output_row, parse_monitor_date,
)


DEFAULT_MONTHLY_DIR = ROOT / "data/monthly_output"
DEFAULT_OFFICIAL_DIR = ROOT / "data/高屏空品區_2025_官方缺值"
DEFAULT_REPORT_DIR = ROOT / "outputs/air_quality_official_backfill"
MONTH_FILE = re.compile(r"^air_quality_hourly_selected_(\d{4}-\d{2})\.csv$")
LOCAL_TZ = dt.timezone(dt.timedelta(hours=8))
LOG_COLUMNS = [
    "site_id", "site_name", "measurement", "timestamp_local", "original_value",
    "official_value", "action", "source_file", "source_row",
]
REJECTED_COLUMNS = [
    "site_id", "measurement", "timestamp_local", "raw_value", "reason",
    "source_file", "source_row",
]
SUMMARY_COLUMNS = [
    "month", "measurement", "expected_cells", "missing_before", "official_filled",
    "missing_after", "added_station_hour_rows",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_official_observations(
    official_dir: Path, metadata: dict[str, dict[str, str]],
    station_ids: list[str], months: set[str],
) -> tuple[dict[tuple[str, str, int, str], dict[str, Any]], list[dict], list[dict], set[str]]:
    """Join the annual Chinese station names to configured AQX_P_07 IDs."""
    files = sorted(official_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"官方資料夾內沒有 CSV：{official_dir}")
    name_to_id: dict[str, str] = {}
    for sid in station_ids:
        name = metadata[sid]["site_name"].strip()
        if not name or name in name_to_id:
            raise ValueError("所選測站的中文名稱必須非空且唯一，才能對照官方年度檔。")
        name_to_id[name] = sid
    observations: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    rejected, sources = [], []
    matched_stations: set[str] = set()
    required = {"測站", "日期", "測項", *[f"{hour:02d}" for hour in range(24)]}
    for path in files:
        source_path = str(path.resolve())
        blob = path.read_bytes()
        for encoding in ("utf-8-sig", "cp950"):
            try:
                content = blob.decode(encoding)
                break
            except UnicodeDecodeError:
                if encoding == "cp950":
                    raise ValueError(f"無法以 UTF-8 或 CP950 讀取官方 CSV：{path}")
        reader = csv.DictReader(io.StringIO(content, newline=""))
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} 缺少官方年度檔欄位：測站、日期、測項、00–23。")
        matched_rows = 0
        for row in reader:
            sid = name_to_id.get(row["測站"].strip())
            code = row["測項"].strip().upper()
            if sid is None or code not in MONTHLY_COLUMNS:
                continue
            date = parse_monitor_date(row["日期"])
            if not date:
                raise ValueError(f"{path}:{reader.line_num} 的日期無法解析：{row['日期']!r}")
            if date[:7] not in months:
                continue
            matched_rows += 1
            matched_stations.add(sid)
            for hour in range(24):
                raw_value = row[f"{hour:02d}"].strip()
                number = parse_float(raw_value)
                origin = {"source_file": source_path, "source_row": reader.line_num}
                if number is None or number < 0:
                    rejected.append({
                        "site_id": sid, "measurement": code,
                        "timestamp_local": f"{date}T{hour:02d}:00:00+08:00",
                        "raw_value": raw_value,
                        "reason": "negative_concentration" if number is not None else "missing_or_quality_flag",
                        **origin,
                    })
                    continue
                key = (sid, date, hour, code)
                existing = observations.get(key)
                if existing is not None and existing["number"] != number:
                    raise ValueError(f"官方檔出現衝突的重複觀測：{key}；{existing['source_file']} 與 {path}")
                observations.setdefault(key, {"value": raw_value, "number": number, **origin})
        sources.append({
            "path": source_path, "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob), "encoding": encoding, "matched_daily_rows": matched_rows,
        })
    if not matched_stations:
        raise ValueError("官方 CSV 沒有符合所選測站、月份及 SO2/PM2.5 的資料。")
    return observations, rejected, sources, matched_stations


def plan_month(
    path: Path, month: str, metadata: dict[str, dict[str, str]],
    station_ids: list[str], observations: dict[tuple[str, str, int, str], dict[str, Any]],
) -> tuple[list[str], list[dict[str, str]], list[dict], list[dict], bool]:
    """Validate the input and prepare a complete month without changing files."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(OUTPUT_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"{path} 缺少逐時月資料必要欄位，請先執行 reshape_moenv_air_quality.py。")
        fieldnames = reader.fieldnames
        rows: dict[tuple[str, str, int], dict[str, str]] = {}
        for row in reader:
            sid = normalize_station_id(row["site_id"])
            date = parse_monitor_date(row["monitor_date"])
            try:
                hour = int(row["hour"])
                timestamp = dt.datetime.fromisoformat(row["timestamp_local"].replace("Z", "+00:00"))
                timestamp = timestamp.replace(tzinfo=LOCAL_TZ) if timestamp.tzinfo is None else timestamp.astimezone(LOCAL_TZ)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{reader.line_num} 的時間欄位無效。") from error
            if (not sid or date[:7] != month or not 0 <= hour <= 23
                    or timestamp.isoformat() != f"{date}T{hour:02d}:00:00+08:00"):
                raise ValueError(f"{path}:{reader.line_num} 的月份、日期、小時與 timestamp_local 不一致。")
            key = sid, date, hour
            if key in rows:
                raise ValueError(f"{path} 有重複的測站／時間：{key}")
            rows[key] = row

    start = dt.date.fromisoformat(f"{month}-01")
    stop = (start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    counts: dict[str, Counter] = {code: Counter() for code in MONTHLY_COLUMNS}
    logs = []
    added_rows = 0
    for sid in station_ids:
        date = start
        while date < stop:
            date_text = date.isoformat()
            for hour in range(24):
                key = sid, date_text, hour
                row_was_missing = key not in rows
                if row_was_missing:
                    rows[key] = make_output_row(sid, date_text, hour, metadata[sid])
                    added_rows += 1
                row = rows[key]
                for code, column in MONTHLY_COLUMNS.items():
                    counts[code]["expected_cells"] += 1
                    if parse_float(row[column]) is not None:
                        continue  # Keep existing values, including negatives for anomaly handling.
                    counts[code]["missing_before"] += 1
                    source = observations.get((*key, code))
                    if source is None:
                        counts[code]["missing_after"] += 1
                        continue
                    logs.append({
                        "site_id": sid, "site_name": metadata[sid]["site_name"],
                        "measurement": code, "timestamp_local": row["timestamp_local"],
                        "original_value": row[column], "official_value": source["value"],
                        "action": "added_missing_row" if row_was_missing else "filled_missing_value",
                        "source_file": source["source_file"], "source_row": source["source_row"],
                    })
                    row[column] = source["value"]
                    counts[code]["official_filled"] += 1
            date += dt.timedelta(days=1)
    summaries = [{
        "month": month, "measurement": code,
        **{key: counts[code][key] for key in SUMMARY_COLUMNS[2:-1]},
        "added_station_hour_rows": added_rows,
    } for code in MONTHLY_COLUMNS]
    ordered = [rows[key] for key in sorted(rows, key=lambda key: (station_sort_key(key[0]), key[1], key[2]))]
    return fieldnames, ordered, logs, summaries, bool(logs or added_rows)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)


def backfill_monthly_files(
    *, monthly_dir: Path, official_dir: Path, metadata_path: Path,
    config: PreprocessConfig, report_dir: Path, output_dir: Path | None = None,
) -> dict[str, Any]:
    metadata = load_station_metadata(metadata_path)
    station_ids = select_station_ids(metadata, config)
    files = [(path, match.group(1)) for path in sorted(monthly_dir.glob("*.csv"))
             if (match := MONTH_FILE.fullmatch(path.name))]
    if not files:
        raise FileNotFoundError(f"找不到逐時月 CSV：{monthly_dir}")
    observations, rejected, sources, matched = read_official_observations(
        official_dir, metadata, station_ids, {month for _, month in files},
    )
    # Validate every month before writing anything back to monthly_output.
    plans = [(path, plan_month(path, month, metadata, station_ids, observations)) for path, month in files]
    output_dir = monthly_dir if output_dir is None else output_dir
    in_place = output_dir.resolve() == monthly_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = report_dir / "runs" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    logs = [row for _, plan in plans for row in plan[2]]
    summaries = [row for _, plan in plans for row in plan[3]]
    write_csv(run_dir / "backfill_log.csv", LOG_COLUMNS, logs)
    write_csv(run_dir / "rejected_official_values.csv", REJECTED_COLUMNS, rejected)
    write_csv(run_dir / "backfill_summary.csv", SUMMARY_COLUMNS, summaries)
    monthly_files = []
    with tempfile.TemporaryDirectory(prefix=".official_backfill_", dir=output_dir) as temporary:
        staged_files = []
        for path, (columns, rows, _, _, changed) in plans:
            target = output_dir / path.name
            before_hash = sha256(path)
            staged = Path(temporary) / path.name
            if changed or not in_place:
                write_csv(staged, columns, rows)
                staged_files.append((staged, target))
                after_hash = sha256(staged)
                if in_place:
                    backup = run_dir / "monthly_before" / path.name
                    backup.parent.mkdir(exist_ok=True)
                    shutil.copy2(path, backup)
            else:
                after_hash = before_hash
            monthly_files.append({
                "input": str(path.resolve()), "output": str(target.resolve()),
                "before_sha256": before_hash, "after_sha256": after_hash, "changed": changed,
            })
        manifest = {
            "status": "prepared", "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "station_ids": station_ids, "measurements": list(MONTHLY_COLUMNS),
            "official_dir": str(official_dir.resolve()), "official_source_files": sources,
            "stations_without_official_rows": sorted(set(station_ids) - matched, key=station_sort_key),
            "policy": "Fill only non-finite/missing monthly cells; keep existing numeric observations; reject official quality flags and negative concentrations",
            "filled_cells": len(logs), "missing_before": sum(row["missing_before"] for row in summaries),
            "missing_after": sum(row["missing_after"] for row in summaries),
            "monthly_files": monthly_files,
        }
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        for staged, target in staged_files:
            staged.replace(target)
        manifest["status"] = "complete"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"run_dir": str(run_dir.resolve()), **{key: manifest[key] for key in (
        "filled_cells", "missing_before", "missing_after", "stations_without_official_rows",
    )}}
    (report_dir / "latest_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--monthly-dir", type=Path, default=DEFAULT_MONTHLY_DIR)
    parser.add_argument("--official-dir", type=Path, default=DEFAULT_OFFICIAL_DIR)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/air_quality/raw/aqx_p_07.csv")
    parser.add_argument("--output-dir", type=Path, help="另存到其他目錄；預設直接回補 --monthly-dir。")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = backfill_monthly_files(
        monthly_dir=args.monthly_dir, official_dir=args.official_dir, metadata_path=args.metadata,
        config=load_config(args.config), report_dir=args.report_dir, output_dir=args.output_dir,
    )
    print(f"官方觀測回補：{result['filled_cells']:,} 格")
    print(f"缺值：{result['missing_before']:,} → {result['missing_after']:,}；剩餘缺值交由線性插值與 IDW。")
    if result["stations_without_official_rows"]:
        print("官方檔未涵蓋的所選測站：" + ", ".join(result["stations_without_official_rows"]))
    print(f"來源、回補紀錄與修改前備份：{result['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
