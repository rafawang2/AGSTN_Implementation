"""Report unresolved hourly missing values in repaired monthly CSV files.

The report scans monthly selected-hourly CSVs, normalises the two supported
measurements (SO2 and PM2.5), and joins every observed month to a complete
hourly grid.  This means that both an empty measurement cell and a completely
missing station-hour row are reported.  Consecutive missing timestamps are
compressed into intervals, including intervals that cross a month boundary.

Example::

    python DataPreprocess/scripts/report_remaining_missing.py

The default reports are written to
``DataPreprocess/outputs/air_quality_evaluation/final_repaired/missing``:

* ``missing_cells.csv`` contains one row per missing station/measurement/hour.
* ``missing_intervals.csv`` contains compressed continuous missing intervals.
* ``missing_summary.csv`` contains totals and the longest interval per station
  and measurement.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "monthly_output_linear_idw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "air_quality_evaluation" / "final_repaired" / "missing"
TIMEZONE = "Asia/Taipei"
MONTH_RE = re.compile(r"(?<!\d)(\d{4})[-_](0[1-9]|1[0-2])(?!\d)")

MEASUREMENTS = {
    "SO2": "so2",
    "PM2.5": "pm25",
}
BASE_COLUMNS = {"site_id", "site_name", "timestamp_local"}

MISSING_CELL_COLUMNS = [
    "site_id",
    "site_name",
    "測項",
    "timestamp_local",
    "月份",
    "缺失來源",
    "來源檔案",
]
MISSING_INTERVAL_COLUMNS = [
    "site_id",
    "site_name",
    "測項",
    "開始時間",
    "結束時間",
    "開始月份",
    "結束月份",
    "連續缺失小時數",
    "連續缺失天數",
    "缺失來源",
    "來源檔案",
]
SUMMARY_COLUMNS = [
    "site_id",
    "site_name",
    "測項",
    "缺失總小時數",
    "缺失區段數",
    "最長連續缺失小時數",
    "最長連續缺失天數",
    "第一次缺失時間",
    "最後一次缺失時間",
]


def normalize_site_id(value: object) -> str:
    """Keep station IDs stable when CSV readers infer numeric values."""

    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def first_non_empty(values: pd.Series) -> str:
    """Return the first non-empty textual value in a grouped column."""

    for value in values:
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def numeric_values(raw_values: pd.Series) -> pd.Series:
    """Convert blank, x, non-numeric and non-finite values to NaN."""

    text = raw_values.astype("string").str.strip().str.casefold()
    text = text.mask(text.isin(["", "x", "na", "n/a", "nan", "null", "none"]))
    values = pd.to_numeric(text, errors="coerce").astype(float)
    values = values.mask(~np.isfinite(values))
    return values


def parse_timestamp_values(raw_values: pd.Series, path: Path) -> pd.Series:
    """Parse timestamps and return timezone-aware Asia/Taipei timestamps."""

    parsed = pd.to_datetime(raw_values, errors="coerce", utc=True)
    invalid = parsed.isna()
    if invalid.any():
        rows = (invalid[invalid].index.to_series() + 2).astype(str).tolist()
        preview = ", ".join(rows[:5])
        suffix = "" if len(rows) <= 5 else f" 等 {len(rows)} 列"
        raise ValueError(f"{path} 的 timestamp_local 無法解析（CSV 列 {preview}{suffix}）。")
    return parsed.dt.tz_convert(TIMEZONE)


def month_from_filename(path: Path) -> str | None:
    match = MONTH_RE.search(path.stem)
    return f"{match.group(1)}-{match.group(2)}" if match else None


def valid_month(month: str) -> str:
    try:
        return str(pd.Period(month, freq="M"))
    except ValueError as error:
        raise ValueError(f"無效的月份：{month}") from error


def month_hours(month: str) -> pd.DatetimeIndex:
    """Return the expected local hourly timestamps for one calendar month."""

    start = pd.Timestamp(f"{month}-01", tz=TIMEZONE)
    return pd.date_range(start, periods=start.days_in_month * 24, freq="h")


def unique_join(values: Iterable[object]) -> str:
    items = sorted({str(value) for value in values if pd.notna(value) and str(value)})
    return ";".join(items)


def read_monthly_files(
    input_dir: Path,
    measurement_codes: list[str],
) -> tuple[pd.DataFrame, list[str], dict[str, dict[str, str]], list[Path]]:
    """Read and de-duplicate source rows from all monthly CSVs."""

    files = sorted(input_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"找不到 CSV 檔案：{input_dir}")

    required = BASE_COLUMNS | {MEASUREMENTS[code] for code in measurement_codes}
    rows: list[pd.DataFrame] = []
    months: set[str] = set()
    station_metadata: dict[str, dict[str, str]] = {}

    for path in files:
        frame = pd.read_csv(path, dtype={"site_id": "string"})
        missing_columns = sorted(required - set(frame.columns))
        if missing_columns:
            raise ValueError(f"{path} 缺少必要欄位：{', '.join(missing_columns)}")
        if frame.empty:
            raise ValueError(f"{path} 沒有資料列。")

        frame = frame.copy()
        frame["site_id"] = frame["site_id"].map(normalize_site_id)
        if frame["site_id"].eq("").any():
            raise ValueError(f"{path} 有空白 site_id。")
        frame["timestamp_local"] = parse_timestamp_values(frame["timestamp_local"], path)

        file_month = month_from_filename(path)
        timestamp_months = frame["timestamp_local"].dt.strftime("%Y-%m").map(valid_month)
        if file_month is not None:
            file_month = valid_month(file_month)
            if not timestamp_months.eq(file_month).all():
                bad_months = ", ".join(sorted(timestamp_months.loc[~timestamp_months.eq(file_month)].unique()))
                raise ValueError(f"{path} 的檔名月份為 {file_month}，但資料含有其他月份：{bad_months}")
            frame["月份"] = file_month
            months.add(file_month)
        else:
            frame["月份"] = timestamp_months
            months.update(timestamp_months.unique().tolist())

        for code in measurement_codes:
            column = MEASUREMENTS[code]
            frame[column] = numeric_values(frame[column])

        for site_id, group in frame.groupby("site_id", sort=False):
            station_metadata.setdefault(
                site_id,
                {"site_name": first_non_empty(group["site_name"]), "county": first_non_empty(group.get("county", pd.Series(dtype=object)))},
            )

        frame["來源檔案"] = path.name
        frame["來源列數"] = 1
        rows.append(frame[["月份", "site_id", "site_name", "timestamp_local", "來源檔案", "來源列數", *[MEASUREMENTS[code] for code in measurement_codes]]])

    raw = pd.concat(rows, ignore_index=True)
    key_columns = ["月份", "site_id", "timestamp_local"]
    if not raw.duplicated(key_columns).any():
        return raw, sorted(months), station_metadata, files

    aggregation: dict[str, object] = {
        "site_name": first_non_empty,
        "來源檔案": unique_join,
        "來源列數": "sum",
    }
    for code in measurement_codes:
        aggregation[MEASUREMENTS[code]] = first_non_null
    observations = raw.groupby(key_columns, as_index=False, sort=True).agg(aggregation)
    observations["來源列數"] = observations["來源列數"].astype(int)
    return observations, sorted(months), station_metadata, files


def first_non_null(values: pd.Series) -> float:
    valid = values.dropna()
    return float(valid.iloc[0]) if not valid.empty else math.nan


def build_expected_grid(
    observations: pd.DataFrame,
    months: list[str],
    station_metadata: dict[str, dict[str, str]],
) -> pd.DataFrame:
    """Build all station-hour keys for every month represented by the input."""

    station_ids = sorted(station_metadata)
    records: list[dict[str, object]] = []
    for month in months:
        for site_id in station_ids:
            metadata = station_metadata[site_id]
            for timestamp in month_hours(month):
                records.append(
                    {
                        "月份": month,
                        "site_id": site_id,
                        "site_name": metadata["site_name"],
                        "timestamp_local": timestamp,
                    }
                )

    expected = pd.DataFrame.from_records(records)
    merged = expected.merge(
        observations,
        on=["月份", "site_id", "timestamp_local"],
        how="left",
        suffixes=("", "_來源"),
        validate="one_to_one",
    )
    merged["site_name"] = merged["site_name"].where(
        merged["site_name"].astype("string").str.strip().ne(""), merged["site_name_來源"]
    )
    merged["列存在"] = merged["來源列數"].notna()
    merged["來源列數"] = merged["來源列數"].fillna(0).astype(int)
    merged["來源檔案"] = merged["來源檔案"].fillna("")
    return merged.drop(columns=["site_name_來源"])


def make_missing_cells(
    merged: pd.DataFrame,
    measurement_codes: list[str],
) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for code in measurement_codes:
        column = MEASUREMENTS[code]
        missing = merged[column].isna()
        if not missing.any():
            continue
        detail = merged.loc[missing, ["site_id", "site_name", "timestamp_local", "月份", "列存在", "來源檔案"]].copy()
        detail["測項"] = code
        detail["缺失來源"] = np.where(detail["列存在"], "欄位值缺失", "整筆小時資料列缺失")
        records.append(detail[MISSING_CELL_COLUMNS[:-1] + ["來源檔案"]])

    if not records:
        return pd.DataFrame(columns=MISSING_CELL_COLUMNS)
    return pd.concat(records, ignore_index=True)[MISSING_CELL_COLUMNS].sort_values(
        ["site_id", "測項", "timestamp_local"], kind="stable"
    ).reset_index(drop=True)


def make_missing_intervals(missing_cells: pd.DataFrame) -> pd.DataFrame:
    if missing_cells.empty:
        return pd.DataFrame(columns=MISSING_INTERVAL_COLUMNS)

    rows: list[dict[str, object]] = []
    for (site_id, site_name, code), group in missing_cells.groupby(
        ["site_id", "site_name", "測項"], sort=True
    ):
        group = group.sort_values("timestamp_local", kind="stable").reset_index(drop=True)
        split = group["timestamp_local"].diff().ne(pd.Timedelta(hours=1))
        group["區段"] = split.cumsum()
        for _, run in group.groupby("區段", sort=True):
            hours = len(run)
            start = run["timestamp_local"].iloc[0]
            end = run["timestamp_local"].iloc[-1]
            rows.append(
                {
                    "site_id": site_id,
                    "site_name": site_name,
                    "測項": code,
                    "開始時間": start,
                    "結束時間": end,
                    "開始月份": start.strftime("%Y-%m"),
                    "結束月份": end.strftime("%Y-%m"),
                    "連續缺失小時數": hours,
                    "連續缺失天數": hours / 24,
                    "缺失來源": "、".join(sorted(run["缺失來源"].unique())),
                    "來源檔案": unique_join(run["來源檔案"]),
                }
            )

    return pd.DataFrame(rows, columns=MISSING_INTERVAL_COLUMNS).sort_values(
        ["開始時間", "site_id", "測項"], kind="stable"
    ).reset_index(drop=True)


def make_missing_summary(intervals: pd.DataFrame) -> pd.DataFrame:
    if intervals.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    summary = intervals.groupby(["site_id", "site_name", "測項"], as_index=False).agg(
        缺失總小時數=("連續缺失小時數", "sum"),
        缺失區段數=("連續缺失小時數", "size"),
        最長連續缺失小時數=("連續缺失小時數", "max"),
        第一次缺失時間=("開始時間", "min"),
        最後一次缺失時間=("結束時間", "max"),
    )
    summary["最長連續缺失天數"] = summary["最長連續缺失小時數"] / 24
    return summary[SUMMARY_COLUMNS].sort_values(["site_id", "測項"], kind="stable").reset_index(drop=True)


def write_reports(
    missing_cells: pd.DataFrame,
    intervals: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    missing_cells.to_csv(output_dir / "missing_cells.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(output_dir / "missing_intervals.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "missing_summary.csv", index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="月 CSV 資料夾。")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="報表輸出資料夾。")
    parser.add_argument(
        "--measurement",
        dest="measurements",
        choices=list(MEASUREMENTS),
        nargs="+",
        default=list(MEASUREMENTS),
        help="要檢查的測項；預設為 SO2 與 PM2.5。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    observations, months, station_metadata, files = read_monthly_files(args.input_dir, args.measurements)
    merged = build_expected_grid(observations, months, station_metadata)
    missing_cells = make_missing_cells(merged, args.measurements)
    intervals = make_missing_intervals(missing_cells)
    summary = make_missing_summary(intervals)
    write_reports(missing_cells, intervals, summary, args.output_dir)

    print(f"掃描 CSV：{len(files)} 個；月份：{', '.join(months)}；測站：{len(station_metadata)} 個")
    print(f"缺值格數：{len(missing_cells):,}；缺值區段：{len(intervals):,}")
    if intervals.empty:
        print("未發現剩餘缺值。")
    else:
        display_columns = ["site_id", "site_name", "測項", "開始時間", "結束時間", "連續缺失小時數", "缺失來源"]
        print("\n缺值區段：")
        print(intervals[display_columns].to_string(index=False))
    print(f"\n報表已輸出至：{args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
