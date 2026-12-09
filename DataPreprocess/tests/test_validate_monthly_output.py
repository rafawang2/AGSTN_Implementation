"""Checks for the pre-backfill monthly data validation step."""

import csv
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from preprocess_config import OUTPUT_COLUMNS
from validate_monthly_output import validate_monthly_directory


class MonthlyValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "monthly"
        self.input_dir.mkdir()
        self.metadata = self.root / "metadata.csv"
        self.metadata.write_text(
            "siteid,sitename,county,twd97lon,twd97lat\n"
            "50,A,Test,120.3,22.6\n58,B,Test,120.4,22.7\n",
            encoding="utf-8-sig",
        )
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({"station_ids": [50, 58], "county": None}), encoding="utf-8")

    def write_month(self, rows):
        path = self.input_dir / "air_quality_hourly_selected_2025-01.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def rows(self):
        output = []
        for sid, name in (("50", "A"), ("58", "B")):
            for hour in range(24):
                timestamp = f"2025-01-01T{hour:02d}:00:00+08:00"
                output.append({
                    "site_id": sid, "site_name": name, "county": "Test",
                    "twd97_lon": "120.3", "twd97_lat": "22.6",
                    "monitor_date": "2025-01-01", "hour": str(hour),
                    "timestamp_local": timestamp, "so2": "1", "pm25": "2",
                })
        return output

    def test_complete_rows_and_values_are_ok(self):
        # The validator's date range can be a single day even though the
        # normal production run covers the full year.
        self.write_month(self.rows())
        result = validate_monthly_directory(
            self.input_dir, self.metadata, self.config,
            dt.date(2025, 1, 1), dt.date(2025, 1, 1), self.root / "report",
        )
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["missing_source_rows"], 0)
        self.assertEqual(result["months"][0]["expected_rows"], 48)
        self.assertEqual(result["months"][0]["actual_rows"], 48)

    def test_source_gaps_are_reported_for_official_recovery(self):
        rows = self.rows()
        rows = [row for row in rows if not (row["site_id"] == "50" and row["hour"] == "3")]
        rows[0]["so2"] = "x"
        self.write_month(rows)
        result = validate_monthly_directory(
            self.input_dir, self.metadata, self.config,
            dt.date(2025, 1, 1), dt.date(2025, 1, 1), self.root / "report",
        )
        summary = result["months"][0]
        self.assertEqual(result["status"], "SOURCE_GAPS")
        self.assertEqual(summary["expected_rows"], 48)
        self.assertEqual(summary["actual_rows"], 47)
        self.assertEqual(summary["missing_rows"], 1)
        self.assertEqual(summary["missing_so2_values"], 2)  # blank row + x
        self.assertEqual(summary["missing_pm25_values"], 1)  # blank row
        self.assertEqual(len((self.root / "report/missing_source_rows.csv").read_text(encoding="utf-8-sig").splitlines()), 2)

    def test_duplicate_station_timestamp_stops_before_backfill(self):
        rows = self.rows()
        rows.append(dict(rows[0]))
        self.write_month(rows)
        with self.assertRaisesRegex(ValueError, "重複"):
            validate_monthly_directory(
                self.input_dir, self.metadata, self.config,
                dt.date(2025, 1, 1), dt.date(2025, 1, 1), self.root / "report",
            )


if __name__ == "__main__":
    unittest.main()
