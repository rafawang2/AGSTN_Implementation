"""Reshape MOENV AQX_P_15 monthly CSV files into hourly feature data.

The source files contain one row per station, item and date, with 24 hourly
columns (monitorvalue00 ... monitorvalue23).  This script:

1. reads all monthly AQX_P_15 CSV files from the input directory;
2. joins AQX_P_07 county and TWD97 coordinate metadata by station ID;
3. keeps only stations selected in the external JSON configuration;
4. keeps SO2 and PM2.5;
5. keeps station, time and location columns alongside the two measurements;
6. reshapes the 24 hourly columns into one row per station/date/hour; and
7. writes one UTF-8-SIG CSV per month, sorted by station ID, date and hour.

Example:

    python scripts/reshape_moenv_air_quality.py

"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from preprocess_config import (
    MONTHLY_COLUMNS, OUTPUT_COLUMNS, add_config_argument, load_config,
    select_station_ids,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/air_quality/raw/aqx_p_15"
DEFAULT_METADATA = PROJECT_ROOT / "data/air_quality/raw/aqx_p_07.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/monthly_output"
ITEM_TO_OUTPUT = MONTHLY_COLUMNS

MONTH_IN_FILENAME = re.compile(r"\((\d{4}-\d{2})\)\.csv$", re.IGNORECASE)
MONTHLY_OUTPUT_FILENAME = re.compile(
    r"^air_quality_hourly_selected(?:_\d{4}-\d{2})?\.csv$",
    re.IGNORECASE,
)


def normalise_key(value: Any) -> str:
    """Normalise a field name for case-insensitive CSV access."""

    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def get_field(record: dict[str, Any], *names: str) -> Any:
    """Return the first matching field from a row, ignoring case/punctuation."""

    indexed = {normalise_key(key): value for key, value in record.items()}
    for name in names:
        value = indexed.get(normalise_key(name))
        if value is not None:
            return value
    return None


def as_text(value: Any) -> str:
    """Return a stripped string while preserving zero-like values."""

    return "" if value is None else str(value).strip()


def normalise_site_id(value: Any) -> str:
    """Normalise numeric station IDs so AQX_P_07 and AQX_P_15 can join."""

    text = as_text(value)
    if not text:
        return ""
    if re.fullmatch(r"[+-]?\d+", text):
        return str(int(text))
    return text


def load_station_metadata(path: Path) -> dict[str, dict[str, str]]:
    """Load county and TWD97 coordinates from the AQX_P_07 CSV."""

    if not path.is_file():
        raise FileNotFoundError(f"找不到 AQX_P_07 測站資料：{path}")

    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"AQX_P_07 CSV 沒有欄位標題：{path}")

        required = {"siteid", "county", "twd97lon", "twd97lat"}
        actual = {normalise_key(name) for name in reader.fieldnames}
        missing = sorted(required - actual)
        if missing:
            raise ValueError(
                f"{path.name} 缺少必要欄位：{', '.join(missing)}"
            )

        metadata: dict[str, dict[str, str]] = {}
        for record in reader:
            site_id = normalise_site_id(
                get_field(record, "siteid", "site_id", "site")
            )
            if not site_id:
                continue

            metadata[site_id] = {
                "site_name": as_text(
                    get_field(record, "sitename", "site_name")
                ),
                "county": as_text(get_field(record, "county")),
                "twd97_lon": as_text(
                    get_field(record, "twd97lon", "longitude", "lon")
                ),
                "twd97_lat": as_text(
                    get_field(record, "twd97lat", "latitude", "lat")
                ),
            }

    if not metadata:
        raise ValueError(f"AQX_P_07 沒有可用的測站資料：{path}")
    return metadata


def parse_monitor_date(value: Any) -> str:
    """Convert a source date to ISO YYYY-MM-DD."""

    raw = as_text(value)
    if not raw:
        return ""

    # The source normally contains YYYY-MM-DD, but accepting slash dates makes
    # the transformation a little more tolerant of historical exports.
    match = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", raw)
    if not match:
        return ""

    year, month, day = (int(part) for part in match.groups())
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return ""


def station_sort_key(site_id: str) -> tuple[int, int | str, str]:
    """Sort numeric site IDs numerically and non-numeric IDs after them."""

    text = as_text(site_id)
    try:
        return (0, int(text), text)
    except ValueError:
        return (1, text, text)


def date_hour_sort_key(row: dict[str, str]) -> tuple[str, int]:
    return (row["monitor_date"], int(row["hour"]))


def input_file_sort_key(path: Path) -> tuple[int, str]:
    match = MONTH_IN_FILENAME.search(path.name)
    if match:
        return (0, match.group(1))
    return (1, path.name)


def find_input_files(input_dir: Path) -> list[Path]:
    """Find monthly AQX_P_15 CSV inputs and ignore generated output files."""

    files = [
        path
        for path in input_dir.glob("*.csv")
        if not MONTHLY_OUTPUT_FILENAME.match(path.name)
    ]
    return sorted(files, key=input_file_sort_key)


def add_value(
    cell: dict[str, str],
    variable: str,
    value: str,
    stats: dict[str, int],
) -> None:
    """Add a value to a pivot cell and report duplicate/conflicting inputs."""

    if variable not in cell:
        cell[variable] = value
        return

    stats["duplicate_values"] += 1
    existing = cell[variable]
    if not existing and value:
        cell[variable] = value
    elif existing and value and existing != value:
        stats["conflicting_values"] += 1


def make_output_row(
    site_id: str,
    monitor_date: str,
    hour: int,
    cell: dict[str, str],
) -> dict[str, str]:
    row = {
        "site_id": site_id,
        "site_name": cell.get("site_name", ""),
        "county": cell.get("county", ""),
        "twd97_lon": cell.get("twd97_lon", ""),
        "twd97_lat": cell.get("twd97_lat", ""),
        "monitor_date": monitor_date,
        "hour": str(hour),
        "timestamp_local": f"{monitor_date}T{hour:02d}:00:00+08:00",
    }
    for column in OUTPUT_COLUMNS[8:]:
        row[column] = cell.get(column, "")
    return row


def process_month_file(
    path: Path,
    station_metadata: dict[str, dict[str, str]],
    selected_station_ids: set[str],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, int]]:
    """Process one source file, keeping only one month in memory."""

    stats = {
        "source_rows": 0,
        "selected_rows": 0,
        "invalid_dates": 0,
        "duplicate_values": 0,
        "conflicting_values": 0,
        "output_rows": 0,
        "metadata_unmatched_sites": 0,
    }

    # Key: (site_id, date, hour), value: selected variables for that point.
    hourly_cells: dict[tuple[str, str, int], dict[str, str]] = {}
    missing_metadata_sites: set[str] = set()

    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 沒有欄位標題：{path}")

        required = {"siteid", "itemengname", "monitordate"}
        actual = {normalise_key(name) for name in reader.fieldnames}
        missing = sorted(required - actual)
        if missing:
            raise ValueError(f"{path.name} 缺少必要欄位：{', '.join(missing)}")

        for source_row in reader:
            stats["source_rows"] += 1
            site_id = normalise_site_id(get_field(source_row, "siteid", "site_id", "site"))
            item_code = as_text(get_field(source_row, "itemengname")).upper()
            if site_id not in selected_station_ids or item_code not in ITEM_TO_OUTPUT:
                continue

            site_info = station_metadata.get(normalise_site_id(site_id))
            if site_info is None:
                missing_metadata_sites.add(site_id)
                site_info = {}
            monitor_date = parse_monitor_date(
                get_field(source_row, "monitordate", "monitor_date", "date")
            )
            if not monitor_date:
                stats["invalid_dates"] += 1
                continue

            variable = ITEM_TO_OUTPUT[item_code]
            stats["selected_rows"] += 1

            for hour in range(24):
                key = (site_id, monitor_date, hour)
                cell = hourly_cells.setdefault(
                    key,
                    {
                        # Use AQX_P_07 as the authoritative source for the
                        # Chinese station name.  Some AQX_P_15 raw files use
                        # the English station name in their sitename field.
                        "site_name": site_info.get("site_name", "")
                        or as_text(
                            get_field(source_row, "sitename", "site_name")
                        ),
                        "county": site_info.get("county", ""),
                        "twd97_lon": site_info.get("twd97_lon", ""),
                        "twd97_lat": site_info.get("twd97_lat", ""),
                    },
                )
                raw_value = as_text(source_row.get(f"monitorvalue{hour:02d}"))
                add_value(cell, variable, raw_value, stats)

    stats["metadata_unmatched_sites"] = len(missing_metadata_sites)

    rows_by_site: dict[str, list[dict[str, str]]] = defaultdict(list)
    for (site_id, monitor_date, hour), cell in hourly_cells.items():
        rows_by_site[site_id].append(
            make_output_row(site_id, monitor_date, hour, cell)
        )

    for site_id, rows in rows_by_site.items():
        rows.sort(key=date_hour_sort_key)
        stats["output_rows"] += len(rows)

    return dict(rows_by_site), stats


def append_station_rows(
    temp_dir: Path,
    station_paths: dict[str, Path],
    rows_by_site: dict[str, list[dict[str, str]]],
) -> None:
    """Append monthly rows to one temporary file per station."""

    for site_id in sorted(rows_by_site, key=station_sort_key):
        temp_path = station_paths.get(site_id)
        if temp_path is None:
            temp_path = temp_dir / f"station_{len(station_paths):05d}.csv"
            station_paths[site_id] = temp_path

        first_write = not temp_path.exists()
        with temp_path.open(
            "a", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=OUTPUT_COLUMNS,
                extrasaction="ignore",
                lineterminator="\n",
            )
            if first_write:
                writer.writeheader()
            writer.writerows(rows_by_site[site_id])


def write_monthly_outputs(
    output_dir: Path,
    station_paths: dict[str, Path],
    expected_months: list[str],
) -> tuple[int, dict[str, Path]]:
    """Write one CSV per month in station/date/hour order."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_rows = 0
    output_paths: dict[str, Path] = {}
    streams: dict[str, Any] = {}
    writers: dict[str, csv.DictWriter] = {}

    def ensure_month_writer(month: str) -> csv.DictWriter:
        writer = writers.get(month)
        if writer is not None:
            return writer

        output_path = output_dir / f"air_quality_hourly_selected_{month}.csv"
        stream = output_path.open("w", newline="", encoding="utf-8-sig")
        writer = csv.DictWriter(
            stream,
            fieldnames=OUTPUT_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        output_paths[month] = output_path
        streams[month] = stream
        writers[month] = writer
        return writer

    try:
        for month in sorted(set(expected_months)):
            ensure_month_writer(month)

        for site_id in sorted(station_paths, key=station_sort_key):
            with station_paths[site_id].open(
                "r", newline="", encoding="utf-8-sig"
            ) as station_stream:
                rows = list(csv.DictReader(station_stream))
            rows.sort(key=date_hour_sort_key)

            for row in rows:
                month = row["monitor_date"][:7]
                if not re.fullmatch(r"\d{4}-\d{2}", month):
                    continue
                ensure_month_writer(month).writerow(row)
                output_rows += 1
    finally:
        for stream in streams.values():
            stream.close()

    return output_rows, output_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reshape MOENV AQX_P_15 daily-wide CSV files into hourly features."
    )
    add_config_argument(parser)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"AQX_P_15 monthly CSV directory; default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help=f"AQX_P_07 station metadata CSV; default: {DEFAULT_METADATA}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory for monthly output CSVs; default: "
            f"{DEFAULT_OUTPUT_DIR}"
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        config = load_config(args.config)
        if not args.input_dir.is_dir():
            raise FileNotFoundError(f"找不到輸入資料夾：{args.input_dir}")

        input_files = find_input_files(args.input_dir)
        if not input_files:
            raise FileNotFoundError(f"{args.input_dir} 中找不到月資料 CSV。")

        print(f"Input files: {len(input_files):,}")
        station_metadata = load_station_metadata(args.metadata)
        selected_station_ids = set(select_station_ids(station_metadata, config))
        print(f"Station metadata: {len(station_metadata):,} stations")

        expected_months = [
            match.group(1)
            for path in input_files
            for match in [MONTH_IN_FILENAME.search(path.name)]
            if match
        ]

        total_stats = defaultdict(int)
        station_paths: dict[str, Path] = {}

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="moenv_hourly_", dir=args.output_dir
        ) as temp_name:
            temp_dir = Path(temp_name)
            for input_path in input_files:
                print(f"Processing: {input_path.name}")
                rows_by_site, stats = process_month_file(
                    input_path,
                    station_metadata,
                    selected_station_ids,
                )
                append_station_rows(temp_dir, station_paths, rows_by_site)
                for key, value in stats.items():
                    total_stats[key] += value
                print(
                    f"  source rows={stats['source_rows']:,}, "
                    f"selected rows={stats['selected_rows']:,}, "
                    f"hourly rows={stats['output_rows']:,}"
                )

            output_rows, output_paths = write_monthly_outputs(
                args.output_dir,
                station_paths,
                expected_months,
            )

        print("\nCompleted.")
        print(f"  Stations:       {len(station_paths):,}")
        print(f"  Source rows:    {total_stats['source_rows']:,}")
        print(f"  Selected rows:  {total_stats['selected_rows']:,}")
        print(f"  Hourly rows:    {output_rows:,}")
        print(f"  Monthly files:  {len(output_paths):,}")
        print(f"  Output dir:     {args.output_dir.resolve()}")
        print("  Next: validate_monthly_output.py -> backfill_official_air_quality.py -> repair_air_quality.py -> run_evaluations.py -> make_air_quality_tensor.py")

        if total_stats["metadata_unmatched_sites"]:
            print(
                "  Warning: "
                f"{total_stats['metadata_unmatched_sites']:,} station IDs "
                "were not found in AQX_P_07; their location fields are blank.",
                file=sys.stderr,
            )

        if total_stats["invalid_dates"]:
            print(
                f"  Warning: skipped {total_stats['invalid_dates']:,} rows with invalid dates.",
                file=sys.stderr,
            )
        if total_stats["conflicting_values"]:
            print(
                "  Warning: found "
                f"{total_stats['conflicting_values']:,} conflicting duplicate values; "
                "the first non-empty value was retained.",
                file=sys.stderr,
            )
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
