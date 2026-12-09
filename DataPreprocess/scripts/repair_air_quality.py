"""Repair SO2/PM2.5: temporal linear interpolation for short gaps, IDW for long gaps.

Only original, cleaned observations are used as endpoints or spatial donors.
Source values, anomaly masks, repair flags and cell-level audit logs are retained.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from preprocess_config import (
    BASE_COLUMNS, MEASUREMENTS, MONTHLY_COLUMNS, OUTPUT_COLUMNS,
    REPAIRED_MONTHLY_DIR, REPAIR_REPORT_DIR, ROOT, PreprocessConfig,
    add_config_argument, load_config, normalize_station_id, select_station_ids,
)
from make_air_quality_tensor import (
    build_monthly_tensor, build_time_axis, find_monthly_files, parse_cli_date,
)
from reshape_moenv_air_quality import load_station_metadata


DEFAULT_INPUT = ROOT / "data/air_quality/processed/air_quality_tensor_2025.npz"
DEFAULT_METADATA = ROOT / "data/air_quality/raw/aqx_p_07.csv"
DEFAULT_MONTHLY_DIR = ROOT / "data/monthly_output"
DEFAULT_OUTPUT_DIR = ROOT / "data/air_quality/repaired_linear_idw"
HOUR_NS = pd.Timedelta(hours=1).value
LOG_COLUMNS = [
    "measurement", "station_id", "station_name", "timestamp", "original_value",
    "repaired_value", "original_status", "gap_start", "gap_end", "gap_hours",
    "method", "status", "left_timestamp", "left_value", "right_timestamp",
    "right_value", "donor_count", "donor_ids", "donor_details",
]
OUTLIER_COLUMNS = [
    "measurement", "station_id", "station_name", "timestamp", "original_value",
    "flag_reason", "robust_z", "replacement_value", "replacement_method", "replacement_status",
]
FLAG_VALUES = {
    "observed": 0, "linear_missing": 1, "no_temporal_endpoints": 3,
    "no_same_time_donor": 4, "outlier_left_unfilled": 5,
    "linear_outlier": 6, "idw_missing": 7, "idw_outlier": 8,
}


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def validate_time_axis(timestamps: pd.DatetimeIndex) -> None:
    if (not len(timestamps) or timestamps.hasnans or timestamps.has_duplicates
            or not timestamps.is_monotonic_increasing
            or np.any(np.diff(timestamps.asi8) != HOUR_NS)):
        raise ValueError("Tensor timestamps must form a complete, unique, increasing hourly grid")


def haversine_distances(lat_degrees: np.ndarray, lon_degrees: np.ndarray) -> np.ndarray:
    lat, lon = np.deg2rad(lat_degrees), np.deg2rad(lon_degrees)
    delta_lat, delta_lon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    a = (np.sin(delta_lat / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(delta_lon / 2) ** 2)
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def flag_outliers(
    values: np.ndarray, *, codes: list[str], station_ids: list[str],
    station_names: list[str], timestamps: pd.DatetimeIndex, config: PreprocessConfig,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Mask negative concentrations and short isolated upper MAD-score spikes.

    Peaks must also exceed BOTH a per-pollutant absolute delta and a ratio
    relative to the two adjacent good observations. Sustained high episodes
    longer than max_gap_hours are retained. No peer station count is required.
    """
    cleaned = np.array(values, dtype=np.float32, copy=True)
    cleaned[~np.isfinite(cleaned)] = np.nan
    outliers = np.zeros(values.shape, dtype=bool)
    records = []
    for m, code in enumerate(codes):
        for s, sid in enumerate(station_ids):
            series = cleaned[m, s].astype(float)
            negative = np.isfinite(series) & (series < 0)
            valid = np.isfinite(series) & ~negative
            spikes = np.zeros(series.size, dtype=bool)
            robust_z = np.full(series.size, np.nan)
            if np.count_nonzero(valid) >= 3:
                median = float(np.median(series[valid]))
                mad = float(np.median(np.abs(series[valid] - median)))
                if mad > 0:
                    robust_z[valid] = 0.67448975 * (series[valid] - median) / mad
                else:
                    # A constant baseline still permits detecting an isolated spike.
                    robust_z[valid] = np.where(series[valid] > median, np.inf, 0.0)
                candidates = valid & (robust_z > config.outlier_robust_z_threshold)
                for start, stop in contiguous_runs(candidates):
                    if start == 0 or stop == series.size or stop - start > config.max_gap_hours:
                        continue
                    if not (valid[start - 1] and valid[stop]):
                        continue
                    baseline = float(np.median([series[start - 1], series[stop]]))
                    limit = max(baseline + config.outlier_min_delta[code],
                                baseline * config.outlier_min_ratio)
                    if np.all(series[start:stop] > limit):
                        spikes[start:stop] = True
            mask = negative | spikes
            outliers[m, s] = mask
            cleaned[m, s, mask] = np.nan
            for t in np.flatnonzero(mask):
                records.append({
                    "measurement": code, "station_id": sid, "station_name": station_names[s],
                    "timestamp": timestamps[t].isoformat(), "original_value": float(series[t]),
                    "flag_reason": "negative_concentration" if negative[t] else "isolated_upper_mad_spike",
                    "robust_z": float(robust_z[t]),
                })
    return cleaned, outliers, records


def repair_values(
    source_values: np.ndarray, *, codes: list[str], station_ids: list[str],
    station_names: list[str], timestamps: pd.DatetimeIndex, distances_km: np.ndarray,
    max_gap_hours: int, power: float, original_values: np.ndarray | None = None,
    outlier_mask: np.ndarray | None = None, source_status: np.ndarray | None = None,
    record_log: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Fill a whole short run linearly, or each cell in a long run using IDW.

    Run lengths are counted after anomalies are masked. Short runs lacking
    either endpoint stay missing; there is no extrapolation or partial filling.
    Long runs use the existing inverse-distance weighting of same-hour peers.
    """
    validate_time_axis(timestamps)
    expected_shape = (len(codes), len(station_ids), len(timestamps))
    if source_values.shape != expected_shape or len(station_names) != len(station_ids):
        raise ValueError("Tensor shape does not match measurement, station and time axes")
    if max_gap_hours < 1 or not math.isfinite(power) or power <= 0:
        raise ValueError("max_gap_hours and power must be positive")
    distances_km = np.asarray(distances_km, dtype=float)
    if (distances_km.shape != (len(station_ids), len(station_ids))
            or not np.isfinite(distances_km).all() or np.any(distances_km < 0)):
        raise ValueError("Invalid station distance matrix")
    original_values = source_values if original_values is None else original_values
    outlier_mask = np.zeros(expected_shape, dtype=bool) if outlier_mask is None else outlier_mask
    if original_values.shape != expected_shape or outlier_mask.shape != expected_shape:
        raise ValueError("Original values and anomaly mask must match the source shape")
    if source_status is not None and source_status.shape != expected_shape:
        raise ValueError("Source status must match the source shape")
    repaired = np.array(source_values, dtype=np.float32, copy=True)
    repaired[~np.isfinite(repaired)] = np.nan
    filled = np.zeros(expected_shape, dtype=bool)
    flags = np.zeros(expected_shape, dtype=np.uint8)
    logs = []
    summaries = {code: Counter() for code in codes}
    for m, code in enumerate(codes):
        for s, sid in enumerate(station_ids):
            series = source_values[m, s]
            for start, stop in contiguous_runs(~np.isfinite(series)):
                gap_len = stop - start
                short = gap_len <= max_gap_hours
                has_endpoints = start > 0 and stop < len(series)
                left = float(series[start - 1]) if has_endpoints else np.nan
                right = float(series[stop]) if has_endpoints else np.nan
                for t in range(start, stop):
                    is_outlier = bool(outlier_mask[m, s, t])
                    summary = summaries[code]
                    summary["outlier_candidates" if is_outlier else "original_missing_cells"] += 1
                    entry = {
                        "measurement": code, "station_id": sid, "station_name": station_names[s],
                        "timestamp": timestamps[t].isoformat(),
                        "original_value": float(original_values[m, s, t]), "repaired_value": np.nan,
                        "original_status": "suspected_outlier" if is_outlier else (
                            str(source_status[m, s, t]) if source_status is not None else "missing_value"),
                        "gap_start": timestamps[start].isoformat(), "gap_end": timestamps[stop - 1].isoformat(),
                        "gap_hours": gap_len, "method": "linear" if short else "idw", "status": "",
                        "left_timestamp": timestamps[start - 1].isoformat() if has_endpoints else "",
                        "left_value": left, "right_timestamp": timestamps[stop].isoformat() if has_endpoints else "",
                        "right_value": right, "donor_count": 0, "donor_ids": "[]", "donor_details": "[]",
                    }
                    estimate = np.nan
                    if short:
                        if has_endpoints and math.isfinite(left) and math.isfinite(right):
                            weight = (timestamps[t].value - timestamps[start - 1].value) / (
                                timestamps[stop].value - timestamps[start - 1].value)
                            estimate = left + weight * (right - left)
                        else:
                            entry["status"] = "no_temporal_endpoints"
                    else:
                        donors = np.flatnonzero(np.isfinite(source_values[m, :, t]))
                        donors = donors[donors != s]
                        if donors.size:
                            distance = np.maximum(distances_km[s, donors], 1e-6)
                            # Scaling by the nearest distance preserves the old IDW
                            # estimate and keeps extreme positive exponents stable.
                            weights = (distance.min() / distance) ** power
                            weights /= weights.sum()
                            donor_values = source_values[m, donors, t].astype(float)
                            estimate = float(np.dot(donor_values, weights))
                            entry["donor_count"] = int(donors.size)
                            entry["donor_ids"] = json.dumps([station_ids[d] for d in donors])
                            entry["donor_details"] = json.dumps([
                                {"station_id": station_ids[d], "value": float(value),
                                 "distance_km": float(distances_km[s, d]), "weight": float(weight)}
                                for d, value, weight in zip(donors, donor_values, weights)
                            ])
                        else:
                            entry["status"] = "no_same_time_donor"
                    if math.isfinite(estimate):
                        repaired[m, s, t] = np.float32(estimate)
                        filled[m, s, t] = True
                        flags[m, s, t] = (6 if short else 8) if is_outlier else (1 if short else 7)
                        entry["repaired_value"] = float(repaired[m, s, t])
                        entry["status"] = f"outlier_replaced_by_{entry['method']}" if is_outlier else "repaired"
                        summary["repaired_cells"] += 1
                        summary["outlier_replaced_cells" if is_outlier else "repaired_original_missing_cells"] += 1
                        summary[f"{entry['method']}_outlier_cells" if is_outlier else f"{entry['method']}_missing_cells"] += 1
                    else:
                        flags[m, s, t] = 5 if is_outlier else (3 if short else 4)
                        summary["outlier_left_unfilled" if is_outlier else entry["status"]] += 1
                    if record_log:
                        logs.append(entry)
    return repaired, filled, flags, logs, {code: dict(summary) for code, summary in summaries.items()}


def load_source_status(monthly_dir: Path, station_ids: list[str], codes: list[str],
                       timestamps: pd.DatetimeIndex) -> np.ndarray:
    shape = (len(codes), len(station_ids), len(timestamps))
    status = np.full(shape, "missing_source_row", dtype=object)
    station_positions = {sid: s for s, sid in enumerate(station_ids)}
    time_positions = {timestamp: t for t, timestamp in enumerate(timestamps)}
    for month in sorted(set(timestamps.strftime("%Y-%m"))):
        path = monthly_dir / f"air_quality_hourly_selected_{month}.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        required = {"site_id", "timestamp_local", *[MONTHLY_COLUMNS[c] for c in codes]}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path} lacks SO2/PM2.5 columns; run reshape_moenv_air_quality.py first")
        frame["site_id"] = frame["site_id"].map(normalize_station_id)
        frame = frame[frame["site_id"].isin(station_positions)].copy()
        frame["_timestamp"] = pd.to_datetime(frame["timestamp_local"], errors="raise", utc=True).dt.tz_convert("Asia/Taipei")
        frame = frame[frame["_timestamp"].isin(time_positions)]
        if frame.duplicated(["site_id", "_timestamp"]).any():
            raise ValueError(f"{path} has duplicate station/timestamp rows")
        for row in frame.to_dict("records"):
            s, t = station_positions[row["site_id"]], time_positions[row["_timestamp"]]
            for m, code in enumerate(codes):
                raw = row[MONTHLY_COLUMNS[code]].strip()
                try:
                    valid = math.isfinite(float(raw.replace(",", "")))
                except ValueError:
                    valid = False
                status[m, s, t] = "observed" if valid else (f"source_invalid:{raw}" if raw else "source_blank")
    return status


def save_monthly_csvs(output_dir: Path, values: np.ndarray, *, station_ids: list[str],
                      station_names: list[str], counties: list[str], metadata: dict[str, Any],
                      timestamps: pd.DatetimeIndex, codes: list[str]) -> list[str]:
    """Write the complete selected station/hour grid, including unresolved gaps."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for month in sorted(set(timestamps.strftime("%Y-%m"))):
        path = output_dir / f"air_quality_hourly_selected_{month}.csv"
        positions = np.flatnonzero(timestamps.strftime("%Y-%m") == month)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for s, sid in enumerate(station_ids):
                for t in positions:
                    timestamp = timestamps[t]
                    row = dict(zip(BASE_COLUMNS, [
                        sid, station_names[s], counties[s], metadata[sid]["twd97_lon"],
                        metadata[sid]["twd97_lat"], timestamp.strftime("%Y-%m-%d"),
                        str(timestamp.hour), timestamp.isoformat(timespec="seconds"),
                    ]))
                    row.update({MONTHLY_COLUMNS[code]: format(float(values[m, s, t]), ".9g")
                                if np.isfinite(values[m, s, t]) else "" for m, code in enumerate(codes)})
                    writer.writerow(row)
        files.append(path.name)
    return files


def masked_evaluation(values: np.ndarray, *, timestamps: pd.DatetimeIndex, codes: list[str],
                      station_ids: list[str], station_names: list[str], distances_km: np.ndarray,
                      max_gap_hours: int, power: float, fraction: float, seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate short linear and long IDW gaps against held-out original values."""
    lengths = [*range(1, min(3, max_gap_hours) + 1), max_gap_hours + 1]
    lengths = [length for length in lengths if length + 2 <= values.shape[-1]]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mask_lengths = np.zeros(values.shape, dtype=int)
        for m in range(values.shape[0]):
            for s in range(values.shape[1]):
                valid = np.isfinite(values[m, s])
                target = int(np.ceil(valid.sum() * fraction))
                placed = 0
                for _ in range(max(500, target * 30)):
                    if placed >= target or not lengths:
                        break
                    length = int(rng.choice(lengths))
                    start = int(rng.integers(1, values.shape[-1] - length))
                    stop = start + length
                    if valid[start - 1:stop + 1].all() and not mask_lengths[m, s, start - 1:stop + 1].any():
                        mask_lengths[m, s, start:stop] = length
                        placed += length
        masked = values.copy()
        masked[mask_lengths > 0] = np.nan
        predicted, _, _, _, _ = repair_values(
            masked, codes=codes, station_ids=station_ids, station_names=station_names,
            timestamps=timestamps, distances_km=distances_km, max_gap_hours=max_gap_hours,
            power=power, record_log=False,
        )
        for m, code in enumerate(codes):
            for length in lengths:
                selected = mask_lengths[m] == length
                covered = selected & np.isfinite(predicted[m])
                errors = predicted[m][covered].astype(float) - values[m][covered]
                rows.append({
                    "seed": seed, "measurement": code, "gap_hours": length,
                    "method": "linear" if length <= max_gap_hours else "idw",
                    "masked_cells": int(selected.sum()), "predicted_cells": int(covered.sum()),
                    "coverage_pct": float(covered.sum() / selected.sum() * 100) if selected.any() else np.nan,
                    "MAE": float(np.mean(np.abs(errors))) if errors.size else np.nan,
                    "RMSE": float(np.sqrt(np.mean(errors ** 2))) if errors.size else np.nan,
                    "units": "ppb" if code == "SO2" else "ug/m3",
                })
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["measurement", "gap_hours", "method", "units"], as_index=False).agg(
        masked_cells=("masked_cells", "sum"), predicted_cells=("predicted_cells", "sum"),
        MAE_mean=("MAE", "mean"), RMSE_mean=("RMSE", "mean"),
    )
    summary["coverage_pct"] = summary["predicted_cells"] / summary["masked_cells"].replace(0, np.nan) * 100
    return detail, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--monthly-source-dir",
        type=Path,
        help="直接從官方回補後的逐時月 CSV 建立修復來源；指定後不需先建立來源 NPZ。",
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--monthly-dir", type=Path, default=DEFAULT_MONTHLY_DIR)
    parser.add_argument("--monthly-output-dir", type=Path, default=REPAIRED_MONTHLY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPAIR_REPORT_DIR)
    parser.add_argument("--start-date", type=parse_cli_date, default=dt.date(2025, 1, 1))
    parser.add_argument("--end-date", type=parse_cli_date, default=dt.date(2025, 12, 31))
    parser.add_argument(
        "--output-stem",
        help="修復 NPZ 的檔名前綴；預設使用來源 NPZ 檔名或 air_quality_tensor_年份。",
    )
    parser.add_argument("--max-gap-hours", type=int, help="覆寫短期缺口上限（小時）。")
    parser.add_argument("--power", type=float, help="覆寫長期缺口 IDW 距離指數。")
    parser.add_argument("--extreme-peak-z-threshold", type=float, help="覆寫兩項指標的異常 robust z 門檻。")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--mask-fraction", type=float, default=0.10)
    parser.add_argument("--mask-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    if args.max_gap_hours is not None and args.max_gap_hours < 1:
        parser.error("--max-gap-hours must be at least 1")
    for key in ("power", "extreme_peak_z_threshold"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{key.replace('_', '-')} must be a finite positive number")
    if not 0 < args.mask_fraction < 1:
        parser.error("--mask-fraction must be between 0 and 1")
    source_dir = args.monthly_source_dir or args.monthly_dir
    if source_dir.resolve() == args.monthly_output_dir.resolve():
        parser.error("--monthly-output-dir 必須與來源逐時月資料夾不同")
    if args.start_date > args.end_date:
        parser.error("--start-date 不可晚於 --end-date")
    if args.monthly_source_dir is not None and not args.monthly_source_dir.is_dir():
        parser.error(f"找不到逐時月來源資料夾：{args.monthly_source_dir}")
    return args


def main() -> int:
    from dataclasses import asdict, replace

    args = parse_args()
    config = load_config(args.config)
    overrides = {key: getattr(args, key) for key in ("max_gap_hours",) if getattr(args, key) is not None}
    if args.power is not None:
        overrides["idw_power"] = args.power
    if args.extreme_peak_z_threshold is not None:
        overrides["outlier_robust_z_threshold"] = args.extreme_peak_z_threshold
    config = replace(config, **overrides)
    metadata = load_station_metadata(args.metadata)
    station_ids = select_station_ids(metadata, config)
    codes = list(MONTHLY_COLUMNS)
    source_mode = "npz"
    source_npz: str | None = None
    source_monthly_dir: str | None = None
    if args.monthly_source_dir is not None:
        source_mode = "monthly"
        input_files = find_monthly_files(args.monthly_source_dir)
        values, _stats = build_monthly_tensor(
            input_files,
            station_ids,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        _time_keys, timestamp_labels = build_time_axis(args.start_date, args.end_date)
        timestamps = pd.DatetimeIndex(
            pd.to_datetime(timestamp_labels, utc=True)
        ).tz_convert("Asia/Taipei")
        original = values.astype(np.float32)
        station_names = [metadata[sid]["site_name"] for sid in station_ids]
        counties = [metadata[sid]["county"] for sid in station_ids]
        source_monthly_dir = str(args.monthly_source_dir.resolve())
    else:
        with np.load(args.input, allow_pickle=False) as bundle:
            required = {"values", "measurement_codes", "station_ids", "station_names", "counties", "timestamps"}
            if not required.issubset(bundle.files):
                raise ValueError("Tensor lacks required arrays; run make_air_quality_tensor.py first")
            source_codes = bundle["measurement_codes"].astype(str).tolist()
            source_ids = [normalize_station_id(sid) for sid in bundle["station_ids"].astype(str)]
            if not set(codes).issubset(source_codes) or not set(station_ids).issubset(source_ids):
                raise ValueError("Tensor lacks configured stations or SO2/PM2.5; run make_air_quality_tensor.py with the same --config first")
            if len(set(source_ids)) != len(source_ids) or len(set(source_codes)) != len(source_codes):
                raise ValueError("Tensor contains duplicate station or measurement labels")
            timestamps = pd.DatetimeIndex(pd.to_datetime(bundle["timestamps"].astype(str), utc=True)).tz_convert("Asia/Taipei")
            expected = (len(source_codes), len(source_ids), len(timestamps))
            if bundle["values"].shape != expected:
                raise ValueError("Tensor shape does not match its axes")
            m_positions = [source_codes.index(code) for code in codes]
            s_positions = [source_ids.index(sid) for sid in station_ids]
            original = bundle["values"][np.ix_(m_positions, s_positions, np.arange(len(timestamps)))].astype(np.float32)
            station_names = bundle["station_names"][s_positions].astype(str).tolist()
            counties = bundle["counties"][s_positions].astype(str).tolist()
        source_npz = str(args.input.resolve())
        source_monthly_dir = str(args.monthly_dir.resolve())
    validate_time_axis(timestamps)
    coords = np.array([[metadata[sid]["twd97_lat"], metadata[sid]["twd97_lon"]]
                       for sid in station_ids], dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("Selected stations have invalid coordinates for IDW")
    distances = haversine_distances(coords[:, 0], coords[:, 1])
    source_status_dir = args.monthly_source_dir or args.monthly_dir
    source_status = load_source_status(source_status_dir, station_ids, codes, timestamps)
    cleaned, outlier_mask, outlier_rows = flag_outliers(
        original, codes=codes, station_ids=station_ids, station_names=station_names,
        timestamps=timestamps, config=config,
    )
    repaired, filled, flags, logs, summary = repair_values(
        cleaned, codes=codes, station_ids=station_ids, station_names=station_names,
        timestamps=timestamps, distances_km=distances, max_gap_hours=config.max_gap_hours,
        power=config.idw_power, original_values=original, outlier_mask=outlier_mask,
        source_status=source_status,
    )
    log_lookup = {(row["measurement"], row["station_id"], row["timestamp"]): row for row in logs}
    for row in outlier_rows:
        repair = log_lookup[(row["measurement"], row["station_id"], row["timestamp"])]
        row.update(replacement_value=repair["repaired_value"], replacement_method=repair["method"],
                   replacement_status=repair["status"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    base_stem = args.output_stem or (
        f"air_quality_tensor_{args.start_date.year}" if source_mode == "monthly" else args.input.stem
    )
    stem = base_stem if base_stem.endswith("_linear_idw") else base_stem + "_linear_idw"
    output = args.output_dir / f"{stem}.npz"
    np.savez_compressed(
        output, values=repaired, original_values=original, cleaned_source_values=cleaned,
        repair_mask=filled, outlier_mask=outlier_mask, repair_flags=flags,
        measurement_codes=np.asarray(codes), measurement_names=np.asarray([name for _, name in MEASUREMENTS]),
        station_ids=np.asarray(station_ids), station_names=np.asarray(station_names),
        counties=np.asarray(counties), timestamps=np.asarray([t.isoformat() for t in timestamps]),
    )
    csv_files = {}
    for m, code in enumerate(codes):
        path = args.output_dir / f"{stem}_{MONTHLY_COLUMNS[code]}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["site_id", "site_name", "county"] + [f"timestamp_{t+1}_value" for t in range(len(timestamps))])
            for s, sid in enumerate(station_ids):
                writer.writerow([sid, station_names[s], counties[s]] + [
                    format(float(value), ".9g") if np.isfinite(value) else "" for value in repaired[m, s]])
        csv_files[code] = path.name
    monthly_files = save_monthly_csvs(
        args.monthly_output_dir, repaired, station_ids=station_ids, station_names=station_names,
        counties=counties, metadata=metadata, timestamps=timestamps, codes=codes,
    )
    sidecar = {
        "source_mode": source_mode,
        **({"source_npz": source_npz} if source_npz else {}),
        **({"source_monthly_dir": source_monthly_dir} if source_monthly_dir else {}),
        "config_file": str(args.config.resolve()),
        "config": asdict(config), "axis_order": ["measurement", "station", "time"],
        "shape": list(repaired.shape), "measurement_codes": codes, "station_ids": station_ids,
        "station_names": station_names, "timestamps": [t.isoformat() for t in timestamps],
        "algorithm": "Same-station linear interpolation for short runs; same-hour cross-station IDW for longer runs",
        "uses_only_original_cleaned_observations": True, "extrapolation": False,
        "anomaly_detection": "Negative concentrations; upper station MAD score plus isolated temporal delta and ratio checks",
        "repair_summary_by_measurement": summary, "mask_values": FLAG_VALUES,
        "measurement_csv_files": csv_files, "repaired_monthly_csv_dir": str(args.monthly_output_dir.resolve()),
        "repaired_monthly_csv_files": monthly_files,
    }
    output.with_suffix(".json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(logs, columns=LOG_COLUMNS).to_csv(args.report_dir / "repair_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(outlier_rows, columns=OUTLIER_COLUMNS).to_csv(args.report_dir / "outlier_replaced.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"measurement": code, **summary[code]} for code in codes]).fillna(0).to_csv(
        args.report_dir / "repair_summary.csv", index=False, encoding="utf-8-sig")
    if not args.skip_evaluation:
        detail, evaluation = masked_evaluation(
            cleaned, timestamps=timestamps, codes=codes, station_ids=station_ids, station_names=station_names,
            distances_km=distances, max_gap_hours=config.max_gap_hours, power=config.idw_power,
            fraction=args.mask_fraction, seeds=args.mask_seeds,
        )
        detail.to_csv(args.report_dir / "masked_evaluation_by_seed.csv", index=False, encoding="utf-8-sig")
        evaluation.to_csv(args.report_dir / "masked_evaluation_summary.csv", index=False, encoding="utf-8-sig")
        protocol = {
            "purpose": "Hold out valid observations to evaluate short-gap linear and long-gap IDW estimates",
            "mask_fraction_target": args.mask_fraction, "seeds": args.mask_seeds,
            "mask_lengths_hours": [*range(1, min(3, config.max_gap_hours) + 1), config.max_gap_hours + 1],
            "requires_valid_guard_hours": True, "anomalies_excluded_from_ground_truth_and_donors": True,
            "uses_only_unmasked_original_observations": True,
        }
        (args.report_dir / "masked_evaluation_protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Repaired tensor: {output}\nShape: {repaired.shape}; measurements: {codes}")
    print(f"Short gaps (<= {config.max_gap_hours} h): linear; longer gaps: IDW (power={config.idw_power:g})")
    print(f"Filled missing cells: {np.count_nonzero(filled & ~outlier_mask):,}")
    print(f"Replaced anomalies: {np.count_nonzero(filled & outlier_mask):,} / {outlier_mask.sum():,}")
    print(f"Unresolved missing cells: {np.count_nonzero(~np.isfinite(repaired)):,}")
    print(f"Monthly CSVs: {args.monthly_output_dir}\nAudit reports: {args.report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
