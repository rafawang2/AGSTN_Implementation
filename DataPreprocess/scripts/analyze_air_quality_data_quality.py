"""Create EDA summaries and data-quality review plots for monthly AQX_P_15 CSVs.

The script reports missing source hours, missing/non-numeric values, duplicate
source keys, physical-range review candidates, and robust statistical outliers.
Flags are review aids; source values are never deleted or changed.
Use --repaired to analyze the linear/IDW-repaired CSVs and write results to a separate
output folder.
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

from preprocess_config import add_config_argument, filter_station_frame, load_config
from plot_monthly_station_quality import (
    DEFAULT_INPUT_DIR,
    DEFAULT_REPAIRED_INPUT_DIR,
    MEASUREMENTS,
    SELECTED_METRIC_COLUMNS,
    SELECTED_UNITS,
    configure_plot_style,
    find_monthly_files,
    format_month_day_tick,
    measurement_metadata,
    normalise_site_id,
    plot_measurement_distribution,
    read_month,
    safe_folder_name,
    station_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_ROOT = PROJECT_ROOT / "outputs" / "air_quality_evaluation"
DEFAULT_OUTPUT_DIR = EVALUATION_ROOT / "original" / "data_quality"
DEFAULT_REPAIRED_OUTPUT_DIR = EVALUATION_ROOT / "final_repaired" / "data_quality"
MAD_Z_THRESHOLD = 6.0
ISSUE_COLUMNS = [
    "月份",
    "site_id",
    "測站",
    "測項",
    "問題類型",
    "開始時間",
    "結束時間",
    "影響小時數",
    "觀測值",
    "說明",
]


def numeric_values(raw_values: pd.Series) -> pd.Series:
    """Convert blank/x/non-numeric entries to NaN without treating them as zero."""

    text = raw_values.astype("string").str.strip().str.casefold()
    text = text.mask(text.isin(["", "x"]))
    return pd.to_numeric(text, errors="coerce")


def new_station_matrices(
    month: str,
    measurement_codes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    month_period = pd.Period(month, freq="M")
    hours = pd.date_range(
        month_period.start_time,
        month_period.end_time.floor("h"),
        freq="h",
        name="timestamp",
    )
    values = pd.DataFrame(
        np.nan, index=hours, columns=measurement_codes, dtype=float
    )
    source_present = pd.DataFrame(
        False, index=hours, columns=measurement_codes, dtype=bool
    )
    duplicate_conflict = source_present.copy()
    return values, source_present, duplicate_conflict


def make_duplicate_issue(
    month: str,
    site_id: str,
    station_name: str,
    measurement: str,
    key_time: pd.Timestamp,
    duplicate_count: int,
    conflict_details: str,
) -> dict[str, Any]:
    return {
        "月份": month,
        "site_id": site_id,
        "測站": station_name,
        "測項": measurement,
        "問題類型": "重複來源鍵",
        "開始時間": key_time,
        "結束時間": key_time,
        "影響小時數": 1,
        "觀測值": duplicate_count,
        "說明": (
            f"同鍵多出 {duplicate_count} 列；"
            + (
                f"相異有效值：{conflict_details}"
                if conflict_details
                else "未發現相異的有效數字；重複列仍需核對"
            )
        ),
    }


def prepare_station_month(
    station_rows: pd.DataFrame,
    hour_columns: list[str],
    month: str,
    input_format: str,
    site_id: str,
    station_name: str,
    measurement_codes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Return numeric hourly values, source-row presence, conflicts, and duplicate issues."""

    values, source_present, duplicate_conflict = new_station_matrices(
        month, measurement_codes
    )
    duplicate_issues: list[dict[str, Any]] = []

    if input_format == "selected_hourly":
        rows = station_rows.copy()
        for timestamp, group in rows.groupby("timestamp", sort=True):
            timestamp = pd.Timestamp(timestamp)
            if timestamp not in values.index:
                continue

            source_present.loc[timestamp, :] = True
            conflicting_codes: list[str] = []
            for code in measurement_codes:
                column = SELECTED_METRIC_COLUMNS[code]
                parsed = numeric_values(group[column]).dropna().unique()
                if len(parsed) > 1:
                    duplicate_conflict.at[timestamp, code] = True
                    conflicting_codes.append(code)
                elif len(parsed) == 1:
                    values.at[timestamp, code] = float(parsed[0])

            if len(group) > 1:
                duplicate_issues.append(
                    make_duplicate_issue(
                        month,
                        site_id,
                        station_name,
                        "全部測項",
                        timestamp,
                        len(group) - 1,
                        ", ".join(conflicting_codes),
                    )
                )
    else:
        rows = station_rows.copy()
        for code, code_rows in rows.groupby("itemengname", sort=False):
            if code not in measurement_codes:
                continue
            for monitor_date, group in code_rows.groupby("monitordate", sort=True):
                day = pd.Timestamp(monitor_date).normalize()
                conflicting_hours: list[str] = []
                for hour, column in enumerate(hour_columns):
                    timestamp = day + pd.to_timedelta(hour, unit="h")
                    if timestamp not in values.index:
                        continue

                    source_present.at[timestamp, code] = True
                    parsed = numeric_values(group[column]).dropna().unique()
                    if len(parsed) > 1:
                        duplicate_conflict.at[timestamp, code] = True
                        conflicting_hours.append(f"{hour:02d}")
                    elif len(parsed) == 1:
                        values.at[timestamp, code] = float(parsed[0])

                if len(group) > 1:
                    duplicate_issues.append(
                        make_duplicate_issue(
                            month,
                            site_id,
                            station_name,
                            code,
                            day,
                            len(group) - 1,
                            "小時 " + ", ".join(conflicting_hours)
                            if conflicting_hours
                            else "",
                        )
                    )

    return values, source_present, duplicate_conflict, duplicate_issues


def append_mask_intervals(
    issues: list[dict[str, Any]],
    mask: pd.Series,
    month: str,
    site_id: str,
    station_name: str,
    code: str,
    issue_type: str,
    description: str,
) -> None:
    """Compress consecutive hourly flags into readable event intervals."""

    timestamps = mask.index[mask.to_numpy(dtype=bool)]
    if timestamps.empty:
        return

    split_points = np.flatnonzero(np.diff(timestamps.asi8) != pd.Timedelta(hours=1).value) + 1
    for run in np.split(timestamps, split_points):
        if not len(run):
            continue
        issues.append(
            {
                "月份": month,
                "site_id": site_id,
                "測站": station_name,
                "測項": code,
                "問題類型": issue_type,
                "開始時間": run[0],
                "結束時間": run[-1],
                "影響小時數": len(run),
                "觀測值": np.nan,
                "說明": description,
            }
        )


def domain_review_mask(code: str, series: pd.Series) -> tuple[pd.Series, str] | None:
    """Return conservative physical-range review candidates for supported metrics."""

    if code == "RH":
        return (series.lt(0) | series.gt(100), "相對濕度應介於 0–100%")
    if code in {"WIND_SPEED", "RAINFALL"}:
        return (series.lt(0), "風速／雨量出現負值")
    if code == "WIND_DIREC":
        return (series.lt(0) | series.gt(360), "風向超出 0–360 度")
    if code in {"SO2", "PM2.5"}:
        return (series.lt(0), "污染物負值待查；先確認來源是否以負值代表特殊代碼")
    return None


def robust_outlier_mask(series: pd.Series, threshold: float) -> tuple[pd.Series, pd.Series]:
    """Flag extreme values by station/metric median absolute deviation."""

    scores = pd.Series(np.nan, index=series.index, dtype=float)
    observed = series.dropna()
    if len(observed) < 48:
        return scores.abs().gt(threshold).fillna(False), scores

    center = float(observed.median())
    mad = float((observed - center).abs().median())
    if mad <= 0:
        return scores.abs().gt(threshold).fillna(False), scores

    scores.loc[observed.index] = 0.67448975 * (observed - center) / mad
    return scores.abs().gt(threshold).fillna(False), scores


def add_point_issues(
    issues: list[dict[str, Any]],
    mask: pd.Series,
    series: pd.Series,
    month: str,
    site_id: str,
    station_name: str,
    code: str,
    issue_type: str,
    description: str,
    scores: pd.Series | None = None,
) -> None:
    for timestamp in series.index[mask.to_numpy(dtype=bool)]:
        details = description
        if scores is not None and pd.notna(scores.at[timestamp]):
            details += f"；robust z={scores.at[timestamp]:.2f}"
        issues.append(
            {
                "月份": month,
                "site_id": site_id,
                "測站": station_name,
                "測項": code,
                "問題類型": issue_type,
                "開始時間": timestamp,
                "結束時間": timestamp,
                "影響小時數": 1,
                "觀測值": series.at[timestamp],
                "說明": details,
            }
        )


def plot_anomaly_series(
    values: pd.DataFrame,
    code: str,
    labels: dict[str, str],
    units: dict[str, str],
    domain_mask: pd.Series,
    outlier_mask: pd.Series,
    month: str,
    station_name: str,
    site_id: str,
    output_path: Path,
) -> None:
    series = values[code]
    fig, axis = plt.subplots(figsize=(13, 4.8))
    if code == "WIND_DIREC":
        axis.scatter(
            series.index,
            series,
            color="#2878b5",
            s=9,
            label="觀測值",
        )
    else:
        axis.plot(series.index, series, color="#2878b5", linewidth=0.9, label="觀測值")
    if domain_mask.any():
        axis.scatter(
            series.index[domain_mask],
            series[domain_mask],
            color="#d62728",
            marker="x",
            s=34,
            label="範圍待查",
            zorder=3,
        )
    if outlier_mask.any():
        axis.scatter(
            series.index[outlier_mask],
            series[outlier_mask],
            color="#ff9f1c",
            marker="^",
            s=34,
            label="MAD 離群候選",
            zorder=3,
        )
    axis.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axis.xaxis.set_major_formatter(FuncFormatter(format_month_day_tick))
    axis.tick_params(axis="x", labelrotation=45)
    axis.set_xlim(series.index.min(), series.index.max())
    axis.set_title(f"{month} | {station_name} (site_id={site_id}) | {labels.get(code, code)}")
    axis.set_xlabel("日期")
    axis.set_ylabel(f"{labels.get(code, code)} ({units.get(code, '')})")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def station_summary_rows(
    values: pd.DataFrame,
    source_present: pd.DataFrame,
    conflicts: pd.DataFrame,
    month: str,
    site_id: str,
    station_name: str,
    units: dict[str, str],
    measurement_codes: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    expected = len(values.index)
    for code in measurement_codes:
        series = values[code]
        observed = series.dropna().to_numpy(dtype=float)
        valid_count = len(observed)
        record_hours = int(source_present[code].sum())
        conflict_hours = int(conflicts[code].sum())
        item: dict[str, Any] = {
            "月份": month,
            "site_id": site_id,
            "測站": station_name,
            "測項代碼": code,
            "單位": units.get(code, ""),
            "預期小時數": expected,
            "來源列涵蓋小時數": record_hours,
            "有效數值小時數": valid_count,
            "缺少來源列小時數": expected - record_hours,
            "來源列有值缺失小時數": int(
                (source_present[code] & series.isna() & ~conflicts[code]).sum()
            ),
            "重複衝突小時數": conflict_hours,
            "有效率(%)": round(valid_count / expected * 100, 2) if expected else np.nan,
            "平均": np.nan,
            "中位數": np.nan,
            "標準差": np.nan,
            "最小值": np.nan,
            "Q1": np.nan,
            "Q3": np.nan,
            "最大值": np.nan,
            "風向圓形平均(度)": np.nan,
        }
        if code == "WIND_DIREC":
            directions = observed[(observed >= 0) & (observed <= 360)]
            if len(directions):
                radians = np.deg2rad(np.mod(directions, 360.0))
                mean_sin = float(np.sin(radians).mean())
                mean_cos = float(np.cos(radians).mean())
                if np.hypot(mean_sin, mean_cos) >= 1e-8:
                    item["風向圓形平均(度)"] = float(
                        np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0
                    )
        elif valid_count:
            item.update(
                {
                    "平均": float(np.mean(observed)),
                    "中位數": float(np.median(observed)),
                    "標準差": float(np.std(observed, ddof=1)) if valid_count > 1 else 0.0,
                    "最小值": float(np.min(observed)),
                    "Q1": float(np.quantile(observed, 0.25)),
                    "Q3": float(np.quantile(observed, 0.75)),
                    "最大值": float(np.max(observed)),
                }
            )
        records.append(item)
    return records


def analyze_station(
    station_rows: pd.DataFrame,
    site_id: str,
    month: str,
    hour_columns: list[str],
    input_format: str,
    output_dir: Path,
    mad_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    site_id = normalise_site_id(site_id)
    name = station_label(station_rows, site_id)
    if input_format == "selected_hourly":
        measurement_codes = [
            code
            for code, column in SELECTED_METRIC_COLUMNS.items()
            if column in station_rows.columns
        ]
    else:
        # Preserve raw AQX_P_15 completeness checks for every supported code.
        measurement_codes = list(MEASUREMENTS)

    values, source_present, conflicts, duplicate_issues = prepare_station_month(
        station_rows,
        hour_columns,
        month,
        input_format,
        site_id,
        name,
        measurement_codes,
    )

    if input_format == "selected_hourly":
        labels = {code: MEASUREMENTS[code] for code in measurement_codes}
        units = {code: SELECTED_UNITS[code] for code in measurement_codes}
        conflicting_units: set[str] = set()
    else:
        labels, units, conflicting_units = measurement_metadata(station_rows)

    station_folder = f"site_{safe_folder_name(site_id)}_{safe_folder_name(name)}"
    monthly_dir = output_dir / month
    summary = station_summary_rows(
        values,
        source_present,
        conflicts,
        month,
        site_id,
        name,
        units,
        measurement_codes,
    )
    issues: list[dict[str, Any]] = list(duplicate_issues)
    anomaly_dir = monthly_dir / "anomaly_candidates" / station_folder

    for code in measurement_codes:
        series = values[code]
        append_mask_intervals(
            issues,
            ~source_present[code],
            month,
            site_id,
            name,
            code,
            "缺少來源時間列",
            "該測站／測項在預期小時沒有來源列。",
        )
        append_mask_intervals(
            issues,
            source_present[code] & series.isna() & ~conflicts[code],
            month,
            site_id,
            name,
            code,
            "來源列有缺值",
            "來源列存在，但值為空白、x 或無法轉成數字。",
        )
        append_mask_intervals(
            issues,
            conflicts[code],
            month,
            site_id,
            name,
            code,
            "重複值衝突",
            "同一來源鍵出現不同數值；該小時未納入描述統計。",
        )

        domain_result = domain_review_mask(code, series)
        if domain_result is None:
            domain_mask = pd.Series(False, index=series.index)
            domain_description = ""
        else:
            domain_mask, domain_description = domain_result
            domain_mask = domain_mask.fillna(False)
            issue_type = (
                "負值代碼待核對"
                if code in {"SO2", "PM2.5"}
                else "物理範圍違規候選"
            )
            add_point_issues(
                issues,
                domain_mask,
                series,
                month,
                site_id,
                name,
                code,
                issue_type,
                domain_description,
            )

        if code == "WIND_DIREC" or code in conflicting_units:
            outlier_mask = pd.Series(False, index=series.index)
            scores = pd.Series(np.nan, index=series.index, dtype=float)
        else:
            outlier_mask, scores = robust_outlier_mask(series, mad_threshold)
            add_point_issues(
                issues,
                outlier_mask,
                series,
                month,
                site_id,
                name,
                code,
                "MAD 統計離群候選",
                f"相對該站該測項中位數的 robust z 超過 {mad_threshold:g}；可能是真實事件，需人工查核。",
                scores,
            )

        if domain_mask.any() or outlier_mask.any():
            plot_anomaly_series(
                values,
                code,
                labels,
                units,
                domain_mask,
                outlier_mask,
                month,
                name,
                site_id,
                anomaly_dir / f"{safe_folder_name(code.lower())}_review.png",
            )

        if code not in conflicting_units:
            plot_measurement_distribution(
                values,
                code,
                labels.get(code, MEASUREMENTS[code]),
                units.get(code, ""),
                month,
                name,
                site_id,
                monthly_dir
                / "distributions"
                / station_folder
                / f"{safe_folder_name(code.lower())}_histogram_boxplot.png",
            )

    return summary, issues, {
        "月份": month,
        "檔案列數": len(station_rows),
        "site_id": site_id,
        "測站": name,
        "輸入格式": input_format,
        "預期小時數": len(values.index),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument(
        "--repaired",
        action="store_true",
        help=(
            "改用短期線性插值、長期 IDW 修復資料夾，並將分析結果存到獨立輸出資料夾。"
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
    parser.add_argument("--month", help="只處理指定月份，例如 2026-08。")
    parser.add_argument(
        "--mad-threshold",
        type=float,
        default=MAD_Z_THRESHOLD,
        help="MAD 候選離群值 robust z 門檻；預設 6。",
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
        parser.error("--month 必須使用 YYYY-MM 格式，例如 2026-08")
    if args.mad_threshold <= 0:
        parser.error("--mad-threshold 必須大於 0")

    configure_plot_style()
    try:
        monthly_files = find_monthly_files(args.input_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if args.month:
        monthly_files = [entry for entry in monthly_files if entry[0] == args.month]
        if not monthly_files:
            parser.error(f"在 {args.input_dir} 找不到 {args.month} 的月資料 CSV")

    all_summaries: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []
    all_station_overview: list[dict[str, Any]] = []
    monthly_overview: list[dict[str, Any]] = []

    for month, path in monthly_files:
        try:
            month_df, hour_columns, input_format = read_month(path, month)
            month_df = filter_station_frame(month_df, config, "siteid")
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print(f"略過 {path.name}：{error}", file=sys.stderr)
            continue

        station_ids = month_df["siteid"].map(normalise_site_id).nunique()
        monthly_overview.append(
            {
                "月份": month,
                "檔名": path.name,
                "輸入格式": input_format,
                "篩選後來源列數": len(month_df),
                "測站數": station_ids,
            }
        )

        for raw_site_id, station_rows in month_df.groupby("siteid", sort=False):
            summary, issues, station_info = analyze_station(
                station_rows,
                raw_site_id,
                month,
                hour_columns,
                input_format,
                args.output_dir,
                args.mad_threshold,
            )
            all_summaries.extend(summary)
            all_issues.extend(issues)
            all_station_overview.append(station_info)
        print(f"已分析 {month}：{path.name}")

    if not monthly_overview:
        parser.error("沒有成功讀取任何月份 CSV。")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(monthly_overview).to_csv(
        args.output_dir / "eda_monthly_overview.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_station_overview).to_csv(
        args.output_dir / "eda_station_overview.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_summaries).to_csv(
        args.output_dir / "eda_station_measurement_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    issue_frame = pd.DataFrame.from_records(all_issues, columns=ISSUE_COLUMNS)
    issue_frame.to_csv(
        args.output_dir / "data_quality_issue_events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if issue_frame.empty:
        issue_summary = pd.DataFrame(
            columns=["月份", "site_id", "測站", "測項", "問題類型", "事件數", "影響小時數"]
        )
    else:
        issue_summary = (
            issue_frame.groupby(
                ["月份", "site_id", "測站", "測項", "問題類型"],
                dropna=False,
            )
            .agg(事件數=("問題類型", "size"), 影響小時數=("影響小時數", "sum"))
            .reset_index()
        )
    issue_summary.to_csv(
        args.output_dir / "data_quality_issue_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"輸出資料夾：{args.output_dir}")
    print(f"疑似品質事件數：{len(issue_frame)}；請人工確認後再判定為資料問題。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
