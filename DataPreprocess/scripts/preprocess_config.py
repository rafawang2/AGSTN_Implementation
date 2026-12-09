"""Shared measurements, station selection and external preprocessing settings."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.json"
MEASUREMENTS = (("SO2", "二氧化硫 SO2"), ("PM2.5", "細懸浮微粒 PM2.5"))
MONTHLY_COLUMNS = {"SO2": "so2", "PM2.5": "pm25"}
BASE_COLUMNS = [
    "site_id", "site_name", "county", "twd97_lon", "twd97_lat",
    "monitor_date", "hour", "timestamp_local",
]
OUTPUT_COLUMNS = BASE_COLUMNS + list(MONTHLY_COLUMNS.values())
REPAIRED_MONTHLY_DIR = ROOT / "data/monthly_output_linear_idw"
REPAIR_REPORT_DIR = ROOT / "outputs/air_quality_repair_linear_idw"


def normalize_station_id(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return str(int(text)) if re.fullmatch(r"[+-]?\d+", text) else text


def station_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if re.fullmatch(r"[+-]?\d+", value) else (1, value)


@dataclass(frozen=True)
class PreprocessConfig:
    station_ids: tuple[str, ...]
    county: str | None
    max_gap_hours: int
    idw_power: float
    outlier_robust_z_threshold: float
    outlier_min_delta: dict[str, float]
    outlier_min_ratio: float


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"外部 JSON 參數檔；預設：{DEFAULT_CONFIG}")


def load_config(path: Path = DEFAULT_CONFIG) -> PreprocessConfig:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("參數檔最外層必須是 JSON 物件。")
    allowed = {"station_ids", "county", "max_gap_hours", "idw_power", "outlier_robust_z_threshold",
               "outlier_min_delta", "outlier_min_ratio"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError("參數檔包含未知設定：" + ", ".join(sorted(unknown)))
    raw_ids = data.get("station_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError("station_ids 必須是非空的測站 ID 陣列。")
    if any(isinstance(value, bool) or not isinstance(value, (str, int)) for value in raw_ids):
        raise ValueError("station_ids 只能包含字串或整數 ID。")
    station_ids = [normalize_station_id(value) for value in raw_ids]
    if any(not value for value in station_ids) or len(set(station_ids)) != len(station_ids):
        raise ValueError("station_ids 不可包含空白或重複的測站 ID。")
    county = data.get("county")
    if county is not None and (not isinstance(county, str) or not county.strip()):
        raise ValueError("county 必須是非空字串或 null。")
    max_gap_hours = data.get("max_gap_hours", 3)
    if type(max_gap_hours) is not int or max_gap_hours < 1:
        raise ValueError("max_gap_hours 必須是大於等於 1 的整數。")

    def positive_number(value: Any, key: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} 必須是有限正數。")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} 必須是有限正數。")
        return float(value)

    threshold = positive_number(data.get("outlier_robust_z_threshold", 10.0),
                                "outlier_robust_z_threshold")
    ratio = positive_number(data.get("outlier_min_ratio", 2.5), "outlier_min_ratio")
    power = positive_number(data.get("idw_power", 2.0), "idw_power")
    deltas = data.get("outlier_min_delta", {"SO2": 5.0, "PM2.5": 20.0})
    if not isinstance(deltas, dict) or set(deltas) != set(MONTHLY_COLUMNS):
        raise ValueError("outlier_min_delta 必須包含 SO2 與 PM2.5，且不可有其他測項。")
    return PreprocessConfig(
        tuple(sorted(station_ids, key=station_sort_key)),
        county.strip() if county is not None else None,
        max_gap_hours, power, threshold,
        {code: positive_number(value, f"outlier_min_delta.{code}")
         for code, value in deltas.items()}, ratio,
    )


def select_station_ids(
    metadata: dict[str, dict[str, str]], config: PreprocessConfig,
    *, station_ids: list[str] | None = None, county: str | None = None,
) -> list[str]:
    selected = list(config.station_ids if station_ids is None else station_ids)
    if not selected:
        raise ValueError("至少需要選擇一個測站。")
    unknown = sorted(set(selected) - set(metadata), key=station_sort_key)
    if unknown:
        raise ValueError("以下測站 ID 不在 AQX_P_07：" + ", ".join(unknown))
    county = config.county if county is None else county
    if county:
        outside = [sid for sid in selected if metadata[sid]["county"] != county]
        if outside:
            raise ValueError(f"以下測站不屬於 {county}：" + ", ".join(outside))
    return sorted(selected, key=station_sort_key)


def filter_station_frame(frame: Any, config: PreprocessConfig, column: str) -> Any:
    """Filter an existing pandas frame without making pandas a config dependency."""
    selected = frame[column].map(normalize_station_id).isin(config.station_ids)
    return frame.loc[selected].copy()
