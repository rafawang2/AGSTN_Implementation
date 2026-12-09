"""Compare completeness before and after the air-quality repair pipeline.

The denominator is a fixed hourly station grid. The report separates retained
observations, linear/IDW fills, replacements for flagged anomalies, and
remaining missing values so that row deletion cannot inflate completeness.

Run from the project directory:
    python scripts/plot_repair_completeness_comparison.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess_config import (
    MEASUREMENTS, MONTHLY_COLUMNS, REPAIRED_MONTHLY_DIR, REPAIR_REPORT_DIR,
    add_config_argument, filter_station_frame, load_config,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "monthly_output"
DEFAULT_REPAIRED_DIR = REPAIRED_MONTHLY_DIR
DEFAULT_REPAIR_LOG = REPAIR_REPORT_DIR / "repair_log.csv"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "air_quality_evaluation" / "comparison"

METRICS = {code: (MONTHLY_COLUMNS[code], label) for code, label in MEASUREMENTS}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--repaired-dir", type=Path, default=DEFAULT_REPAIRED_DIR)
    parser.add_argument("--repair-log", type=Path, default=DEFAULT_REPAIR_LOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def normalize_site_id(value: object) -> str:
    text = str(value).strip()
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def parse_timestamp(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    parsed = parsed.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    if parsed.isna().any():
        raise ValueError(f"遇到 {int(parsed.isna().sum())} 筆無法解析的時間")
    return parsed.dt.floor("h")


def load_monthly_directory(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("air_quality_hourly_selected_*.csv"))
    if not files:
        raise FileNotFoundError(f"找不到月資料 CSV：{path}")
    frames = [pd.read_csv(file, encoding="utf-8-sig", low_memory=False) for file in files]
    frame = pd.concat(frames, ignore_index=True)
    required = {"site_id", "timestamp_local", *[column for column, _ in METRICS.values()]}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} 缺少必要欄位：{', '.join(missing)}")

    frame["site_id"] = frame["site_id"].map(normalize_site_id)
    frame["timestamp"] = parse_timestamp(frame["timestamp_local"])
    for column, _ in METRICS.values():
        values = pd.to_numeric(frame[column], errors="coerce").astype(float)
        frame[column] = values.where(np.isfinite(values), np.nan)
    if frame.duplicated(["site_id", "timestamp"]).any():
        raise ValueError(f"{path} 有重複的測站／時間鍵")
    return frame.sort_values(["site_id", "timestamp"]).reset_index(drop=True)


def build_summaries(
    raw: pd.DataFrame,
    repaired: pd.DataFrame,
    repair_log_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = pd.read_csv(repair_log_path, encoding="utf-8-sig", low_memory=False)
    required_log = {"measurement", "station_id", "timestamp", "status", "method", "original_status"}
    missing = sorted(required_log - set(log.columns))
    if missing:
        raise ValueError(f"修復紀錄缺少必要欄位：{', '.join(missing)}")
    log["station_id"] = log["station_id"].map(normalize_site_id)
    log = log[log["station_id"].isin(set(raw["site_id"]) | set(repaired["site_id"]))].copy()
    log["timestamp"] = parse_timestamp(log["timestamp"])

    station_ids = sorted(
        set(raw["site_id"]) | set(repaired["site_id"]),
        key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value),
    )
    timestamps = pd.date_range(
        repaired["timestamp"].min(),
        repaired["timestamp"].max(),
        freq="h",
    )
    expected_index = pd.MultiIndex.from_product(
        [station_ids, timestamps], names=["site_id", "timestamp"]
    )
    expected = pd.DataFrame(index=expected_index).reset_index()
    expected["month"] = expected["timestamp"].dt.strftime("%Y-%m")

    raw_indexed = raw.set_index(["site_id", "timestamp"])
    repaired_indexed = repaired.set_index(["site_id", "timestamp"])
    log["month"] = log["timestamp"].dt.strftime("%Y-%m")

    monthly_rows: list[dict[str, object]] = []
    for measurement, (column, label) in METRICS.items():
        raw_values = raw_indexed[column].reindex(expected_index)
        repaired_values = repaired_indexed[column].reindex(expected_index)
        raw_valid_by_month = (
            pd.DataFrame({"month": expected["month"], "valid": raw_values.notna().to_numpy()})
            .groupby("month")["valid"].sum()
        )
        final_valid_by_month = (
            pd.DataFrame({"month": expected["month"], "valid": repaired_values.notna().to_numpy()})
            .groupby("month")["valid"].sum()
        )
        expected_by_month = expected.groupby("month").size()

        metric_log = log[log["measurement"].eq(measurement)]
        status_counts = (
            metric_log.groupby(["month", "status"]).size().unstack(fill_value=0)
            if not metric_log.empty
            else pd.DataFrame()
        )
        outlier_candidates_by_month = (
            metric_log[metric_log["original_status"].eq("suspected_outlier")]
            .groupby("month").size()
        ) if "original_status" in metric_log.columns else pd.Series(dtype=int)

        for month in expected_by_month.index:
            counts = status_counts.loc[month] if month in status_counts.index else pd.Series(dtype=int)
            month_log = metric_log[metric_log["month"].eq(month)]
            ordinary = month_log[month_log["original_status"].ne("suspected_outlier")]
            linear = int((ordinary["status"].eq("repaired") & ordinary["method"].eq("linear")).sum())
            idw = int((ordinary["status"].eq("repaired") & ordinary["method"].eq("idw")).sum())
            no_endpoints = int(ordinary["status"].eq("no_temporal_endpoints").sum())
            no_donor = int(ordinary["status"].eq("no_same_time_donor").sum())
            outlier_candidates = int(outlier_candidates_by_month.get(month, 0))
            outlier_linear = int(counts.get("outlier_replaced_by_linear", 0))
            outlier_idw = int(counts.get("outlier_replaced_by_idw", 0))
            outlier_unfilled = outlier_candidates - outlier_linear - outlier_idw
            expected_cells = int(expected_by_month.loc[month])
            raw_valid = int(raw_valid_by_month.get(month, 0))
            final_valid = int(final_valid_by_month.get(month, 0))
            retained_observed = raw_valid - outlier_candidates
            if outlier_unfilled < 0 or final_valid != retained_observed + outlier_linear + outlier_idw + linear + idw:
                raise ValueError(f"{measurement} {month}: 修復後有效數與補值紀錄不一致")
            other_missing = (expected_cells - retained_observed - linear - idw
                             - outlier_linear - outlier_idw - outlier_unfilled - no_endpoints - no_donor)
            if other_missing != 0:
                raise ValueError(f"{measurement} {month}: 修復紀錄未能解釋全部格點，差 {other_missing} 格")
            monthly_rows.append({
                "month": month, "measurement": measurement, "measurement_label": label,
                "expected_cells": expected_cells, "raw_valid_observations": raw_valid,
                "raw_completeness_pct": raw_valid / expected_cells * 100,
                "retained_observations": retained_observed,
                "linear_imputed": linear, "idw_imputed": idw,
                "outlier_linear_replaced": outlier_linear, "outlier_idw_replaced": outlier_idw,
                "outlier_left_unfilled": outlier_unfilled,
                "no_temporal_endpoints_left_missing": no_endpoints,
                "no_same_time_donor_left_missing": no_donor, "other_missing": other_missing,
                "final_valid_values": final_valid, "final_completeness_pct": final_valid / expected_cells * 100,
                "completeness_change_pp": (final_valid - raw_valid) / expected_cells * 100,
                "remaining_missing": expected_cells - final_valid,
            })

    monthly = pd.DataFrame(monthly_rows)
    annual = (
        monthly.groupby(["measurement", "measurement_label"], sort=False)
        [[
            "expected_cells", "raw_valid_observations", "retained_observations",
            "linear_imputed", "idw_imputed", "outlier_linear_replaced", "outlier_idw_replaced", "outlier_left_unfilled",
            "no_temporal_endpoints_left_missing", "no_same_time_donor_left_missing", "other_missing",
            "final_valid_values", "remaining_missing",
        ]]
        .sum()
        .reset_index()
    )
    annual["raw_completeness_pct"] = annual["raw_valid_observations"] / annual["expected_cells"] * 100
    annual["final_completeness_pct"] = annual["final_valid_values"] / annual["expected_cells"] * 100
    annual["completeness_change_pp"] = (
        annual["final_valid_values"] - annual["raw_valid_observations"]
    ) / annual["expected_cells"] * 100
    return annual, monthly


def configure_plot_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })


def save_annual_comparison(annual: pd.DataFrame, output_dir: Path) -> Path:
    labels = annual["measurement_label"].tolist()
    before = annual["raw_completeness_pct"].to_numpy()
    after = annual["final_completeness_pct"].to_numpy()
    delta = annual["completeness_change_pp"].to_numpy()
    x = np.arange(len(labels))

    fig, (ax, change_ax) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [2.3, 1.0]}
    )
    for i, (old, new) in enumerate(zip(before, after)):
        ax.plot([i, i], [old, new], color="#9aa4ad", linewidth=2, zorder=1)
    ax.scatter(x, before, color="#4c78a8", s=65, label="處理前：原始有效觀測", zorder=3)
    ax.scatter(x, after, color="#2a9d8f", marker="D", s=55, label="處理後：保留觀測 + 線性插值與 IDW（含異常替代）", zorder=4)
    low = max(0, float(np.floor((min(before.min(), after.min()) - 0.25) * 2) / 2))
    ax.set_ylim(low, 100.15)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_xticks(x, labels)
    ax.set_ylabel(f"有效資料完整度 (%)；縱軸從 {low:g}% 起")
    ax.set_title("全年完整度：處理前後")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    for i, (old, new, change) in enumerate(zip(before, after, delta)):
        ax.annotate(f"{old:.2f}%", (i, old), xytext=(-7, -17), textcoords="offset points", ha="right", fontsize=8, color="#345b7e")
        ax.annotate(f"{new:.2f}%", (i, new), xytext=(7, 8), textcoords="offset points", ha="left", fontsize=8, color="#16796f")
        ax.text(i, 100.03, f"{change:+.2f} pp", ha="center", va="bottom", fontsize=8, color="#333333")

    order = np.argsort(delta)
    change_ax.barh(np.arange(len(labels)), delta[order], color="#2a9d8f")
    change_ax.set_yticks(np.arange(len(labels)), [labels[i] for i in order])
    change_ax.set_xlabel("完整度變化（百分點）")
    change_ax.set_title("變化量")
    change_ax.grid(axis="x", alpha=0.25)
    for row, value in enumerate(delta[order]):
        change_ax.text(value + 0.015, row, f"{value:+.2f}", va="center", fontsize=9)
    change_ax.set_xlim(left=0, right=max(0.2, float(delta.max()) * 1.32))

    fig.suptitle("空氣品質資料完整度比較", fontsize=16, fontweight="bold")
    fig.text(
        0.5, 0.015,
        "固定分母：所選測站 × 資料期間逐小時格點；完整度計入線性插值、長期缺口 IDW 及異常替代值。",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.06, 0.99, 0.92))
    output = output_dir / "completeness_before_after_annual.png"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def save_monthly_comparison(monthly: pd.DataFrame, output_dir: Path) -> Path:
    metrics = list(METRICS.items())
    all_values = np.r_[monthly["raw_completeness_pct"].to_numpy(), monthly["final_completeness_pct"].to_numpy()]
    low = max(0, float(np.floor((all_values.min() - 1.0) / 2) * 2))
    months = sorted(monthly["month"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, (measurement, (_, label)) in zip(axes, metrics):
        subset = monthly[monthly["measurement"].eq(measurement)].sort_values("month")
        x = np.arange(len(subset))
        ax.plot(x, subset["raw_completeness_pct"], color="#4c78a8", marker="o", linewidth=1.8, markersize=3.8, label="處理前")
        ax.plot(x, subset["final_completeness_pct"], color="#2a9d8f", marker="D", linewidth=1.8, markersize=3.4, label="處理後")
        ax.set_title(label)
        ax.set_ylim(low, 100.2)
        ax.set_xticks(x, [month for month in months], rotation=45, ha="right")
        ax.grid(axis="y", alpha=0.25)
        annual_change = float(
            subset["completeness_change_pp"].mul(subset["expected_cells"]).sum()
            / subset["expected_cells"].sum()
        )
        ax.text(0.98, 0.05, f"全年變化 {annual_change:+.2f} pp", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#333333")
    axes[0].legend(loc="lower left", frameon=True)
    for ax in axes:
        ax.set_xlabel("月份")
    for ax in axes[::2]:
        ax.set_ylabel(f"完整度 (%)\n共用縱軸從 {low:g}% 起")
    fig.suptitle("各測項每月完整度：原始資料與修復後", fontsize=16, fontweight="bold")
    fig.text(
        0.5, 0.015,
        "每月分母固定為所選測站 × 當月資料期間逐小時格點；短期用線性插值，長期用 IDW。",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0.03, 0.06, 0.99, 0.92))
    output = output_dir / "completeness_before_after_monthly.png"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def save_composition(annual: pd.DataFrame, output_dir: Path) -> Path:
    labels = annual["measurement_label"].tolist()
    total = annual["expected_cells"].to_numpy(dtype=float)
    categories = [
        ("retained_observations", "原始有效值保留", "#4c78a8"),
        ("linear_imputed", "短期缺口線性插值", "#2a9d8f"),
        ("idw_imputed", "長期缺口 IDW 補值", "#57b8b2"),
        ("outlier_linear_replaced", "異常線性插值", "#9e6cc5"),
        ("outlier_idw_replaced", "異常尖峰 IDW 替代", "#7b2cbf"),
        ("no_temporal_endpoints_left_missing", "缺少前後有效端點，留空", "#e9c46a"),
        ("no_same_time_donor_left_missing", "無同時刻鄰站值，留空", "#f4a261"),
        ("outlier_left_unfilled", "尖峰無法替代，留空", "#e76f51"),
        ("other_missing", "其他未修復缺值", "#adb5bd"),
    ]
    fig, ax = plt.subplots(figsize=(13, 6.3))
    left = np.zeros(len(annual))
    for column, label, color in categories:
        values = annual[column].to_numpy(dtype=float) / total * 100
        ax.barh(labels, values, left=left, label=label, color=color, edgecolor="white", linewidth=0.6)
        left += values
    ax.set_xlim(0, 100)
    ax.set_xlabel("預期逐時格點占比 (%)")
    ax.set_title("修復後資料組成：觀測、補值與保留缺值")
    ax.grid(axis="x", alpha=0.25)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.065),
        ncol=4, frameon=False,
    )
    fig.text(
        0.5, 0.015,
        "分母固定為所選測站的預期逐時格點；異常原始值與替代值均保留於稽核紀錄。",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.17, 0.99, 0.96))
    output = output_dir / "completeness_after_composition.png"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    configure_plot_style()
    config = load_config(args.config)
    raw = filter_station_frame(load_monthly_directory(args.raw_dir), config, "site_id")
    repaired = filter_station_frame(load_monthly_directory(args.repaired_dir), config, "site_id")
    if raw.empty or repaired.empty:
        raise ValueError("月資料中沒有參數檔指定的測站。")
    annual, monthly = build_summaries(raw, repaired, args.repair_log)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    annual_path = args.output_dir / "completeness_before_after_summary.csv"
    monthly_path = args.output_dir / "completeness_before_after_monthly.csv"
    annual.to_csv(annual_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    figures = [
        save_annual_comparison(annual, args.output_dir),
        save_monthly_comparison(monthly, args.output_dir),
        save_composition(annual, args.output_dir),
    ]

    print("全年完整度比較：")
    print(annual[[
        "measurement_label", "raw_valid_observations", "raw_completeness_pct",
        "linear_imputed", "idw_imputed", "outlier_linear_replaced", "outlier_idw_replaced",
        "final_valid_values", "final_completeness_pct", "completeness_change_pp",
        "no_temporal_endpoints_left_missing", "no_same_time_donor_left_missing",
    ]].to_string(index=False, formatters={
        "raw_completeness_pct": "{:.3f}%".format,
        "final_completeness_pct": "{:.3f}%".format,
        "completeness_change_pp": "{:+.3f} pp".format,
    }))
    print(f"\n已儲存：{annual_path}")
    print(f"已儲存：{monthly_path}")
    for figure in figures:
        print(f"已儲存：{figure}")


if __name__ == "__main__":
    main()
