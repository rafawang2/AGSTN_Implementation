"""Regression checks for the remaining-missing report."""

import sys
import unittest
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from report_remaining_missing import (  # noqa: E402
    build_expected_grid,
    make_missing_cells,
    make_missing_intervals,
)


class RemainingMissingTests(unittest.TestCase):
    def test_missing_row_is_reported_for_each_measurement(self):
        observations = pd.DataFrame(
            [
                {
                    "月份": "2025-01",
                    "site_id": "1",
                    "site_name": "測試站",
                    "timestamp_local": pd.Timestamp("2025-01-01 00:00", tz="Asia/Taipei"),
                    "來源檔案": "2025-01.csv",
                    "來源列數": 1,
                    "so2": 1.0,
                    "pm25": 2.0,
                }
            ]
        )
        merged = build_expected_grid(
            observations,
            ["2025-01"],
            {"1": {"site_name": "測試站", "county": ""}},
        )
        missing = make_missing_cells(merged, ["SO2", "PM2.5"])
        target_time = pd.Timestamp("2025-01-01 01:00", tz="Asia/Taipei")
        target = missing.loc[missing["timestamp_local"].eq(target_time)]
        self.assertEqual(set(target["測項"]), {"SO2", "PM2.5"})
        self.assertEqual(set(target["缺失來源"]), {"整筆小時資料列缺失"})

    def test_interval_can_cross_month_boundary(self):
        missing = pd.DataFrame(
            {
                "site_id": ["1", "1", "1"],
                "site_name": ["測試站"] * 3,
                "測項": ["SO2"] * 3,
                "timestamp_local": pd.date_range(
                    "2025-01-31 23:00", periods=3, freq="h", tz="Asia/Taipei"
                ),
                "月份": ["2025-01", "2025-02", "2025-02"],
                "缺失來源": ["欄位值缺失"] * 3,
                "來源檔案": ["2025-01.csv", "2025-02.csv", "2025-02.csv"],
            }
        )
        intervals = make_missing_intervals(missing)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(int(intervals.iloc[0]["連續缺失小時數"]), 3)
        self.assertEqual(intervals.iloc[0]["開始月份"], "2025-01")
        self.assertEqual(intervals.iloc[0]["結束月份"], "2025-02")


if __name__ == "__main__":
    unittest.main()
