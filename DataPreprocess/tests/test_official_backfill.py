"""Regression checks for official observations preceding linear/IDW repair."""

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from backfill_official_air_quality import backfill_monthly_files
from preprocess_config import OUTPUT_COLUMNS, load_config


class OfficialBackfillTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.monthly = self.root / "monthly"
        self.official = self.root / "official"
        self.monthly.mkdir()
        self.official.mkdir()
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps({"station_ids": [50, 58], "county": None}), encoding="utf-8")
        self.config = load_config(self.config_path)
        self.metadata = self.root / "metadata.csv"
        self.metadata.write_text(
            "siteid,sitename,county,twd97lon,twd97lat\n"
            "50,鳳山,高雄市,120.3,22.6\n58,小港,高雄市,120.4,22.7\n47,美濃,高雄市,120.2,22.8\n",
            encoding="utf-8-sig",
        )
        self.month_path = self.monthly / "air_quality_hourly_selected_2025-01.csv"
        rows = []
        for sid, name, so2, pm25 in ((50, "鳳山", "2", "10"), (58, "小港", "4", "20")):
            for t in range(31 * 24):
                if sid == 50 and t == 24:
                    continue  # Entire station-hour row must be recovered.
                timestamp = dt.datetime(2025, 1, 1) + dt.timedelta(hours=t)
                row = dict(zip(OUTPUT_COLUMNS, [
                    str(sid), name, "高雄市", "120.3", "22.6", timestamp.date().isoformat(),
                    str(timestamp.hour), timestamp.isoformat() + "+08:00", so2, pm25,
                ]))
                if sid == 50:
                    if t in (5, 25, 100, 101, 102, 103):
                        row["so2"] = "x"
                    if t == 9:
                        row["so2"] = "-1"
                    if t in (70, 71):
                        row["pm25"] = ""
                rows.append(row)
        with self.month_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        # Quality flags, suffixed numbers, negative annual values, and an
        # unselected station must never overwrite valid monthly observations.
        self.write_annual(self.official / "鳳山_2025.csv", [
            ("鳳山", "2025/01/01 00:00:00", "SO2", {5: "3", 8: "90", 9: "4", 12: "-1"}),
            ("鳳山", "2025/01/02 00:00:00", "SO2", {0: "5", 1: "#"}),
            ("鳳山", "2025/01/02 00:00:00", "PM2.5", {0: "15"}),
            ("鳳山", "2025/01/03 00:00:00", "PM2.5", {22: "*", 23: "20A"}),
            ("美濃", "2025/01/01 00:00:00", "SO2", {5: "99"}),
        ])
        self.write_annual(self.official / "小港_2025.csv", [
            ("小港", "2025/01/01 00:00:00", "SO2", {0: "x"}),
        ], encoding="cp950")
        self.report_dir = self.root / "official_reports"

    def write_annual(self, path, records, encoding="utf-8-sig"):
        with path.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["測站", "日期", "測項", *[f"{h:02d}" for h in range(24)], ""])
            for name, date, code, cells in records:
                writer.writerow([name, date, code, *[cells.get(h, "#") for h in range(24)], ""])

    def backfill(self):
        return backfill_monthly_files(
            monthly_dir=self.monthly, official_dir=self.official, metadata_path=self.metadata,
            config=self.config, report_dir=self.report_dir,
        )

    def test_official_backfill_preserves_observations_and_repeat_history(self):
        original = self.month_path.read_bytes()
        source_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.official.glob("*.csv")}
        first = self.backfill()
        self.assertEqual(first["filled_cells"], 3)
        self.assertEqual(first["missing_before"] - first["missing_after"], 3)
        frame = pd.read_csv(self.month_path, dtype=str, keep_default_na=False)
        self.assertEqual(len(frame), 2 * 31 * 24)
        self.assertEqual(set(frame.site_id), {"50", "58"})
        station = frame.loc[frame.site_id.eq("50")].reset_index(drop=True)
        self.assertEqual(station.loc[5, "so2"], "3")
        self.assertEqual(station.loc[8, "so2"], "2")
        self.assertEqual(station.loc[9, "so2"], "-1")
        self.assertEqual(station.loc[24, "so2"], "5")
        self.assertEqual(station.loc[24, "pm25"], "15")
        self.assertEqual(station.loc[25, "so2"], "x")
        self.assertEqual(station.loc[71, "pm25"], "")
        run_dir = Path(first["run_dir"])
        self.assertEqual((run_dir / "monthly_before" / self.month_path.name).read_bytes(), original)
        log = pd.read_csv(run_dir / "backfill_log.csv")
        self.assertEqual(log.action.value_counts().to_dict(), {"added_missing_row": 2, "filled_missing_value": 1})
        self.assertTrue(log.source_row.ge(2).all())
        rejected = pd.read_csv(run_dir / "rejected_official_values.csv", keep_default_na=False)
        self.assertTrue({"#", "*", "20A", "x", "-1"}.issubset(set(rejected.raw_value)))
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "complete")
        self.assertIn("cp950", {source["encoding"] for source in manifest["official_source_files"]})
        after = self.month_path.read_bytes()
        second = self.backfill()
        self.assertEqual(second["filled_cells"], 0)
        self.assertEqual(self.month_path.read_bytes(), after)
        self.assertNotEqual(first["run_dir"], second["run_dir"])
        self.assertTrue((run_dir / "backfill_log.csv").is_file())
        for path, digest in source_hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_conflicting_annual_observations_fail_before_monthly_changes(self):
        self.write_annual(self.official / "duplicate.csv", [
            ("鳳山", "2025/01/01 00:00:00", "SO2", {5: "4"}),
        ])
        original = self.month_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "衝突"):
            self.backfill()
        self.assertEqual(self.month_path.read_bytes(), original)
        self.assertFalse(self.report_dir.exists())

    def test_bad_later_month_does_not_partially_modify_earlier_month(self):
        bad_month = self.monthly / "air_quality_hourly_selected_2025-02.csv"
        bad_month.write_text("site_id,so2\n50,1\n", encoding="utf-8")
        original = self.month_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "必要欄位"):
            self.backfill()
        self.assertEqual(self.month_path.read_bytes(), original)
        self.assertFalse(self.report_dir.exists())

    def test_runner_recovers_observations_before_linear_and_idw(self):
        raw_dir = self.root / "raw"
        raw_dir.mkdir()
        hourly = pd.read_csv(self.month_path, dtype=str, keep_default_na=False)
        with (raw_dir / "2025_01.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["siteid", "sitename", "monitordate", "itemengname",
                             *[f"monitorvalue{hour:02d}" for hour in range(24)]])
            for (sid, date), day in hourly.groupby(["site_id", "monitor_date"]):
                hours = day.set_index(day.hour.astype(int))
                for code, column in (("SO2", "so2"), ("PM2.5", "pm25")):
                    writer.writerow([sid, day.site_name.iloc[0], date, code,
                                     *[hours.loc[h, column] if h in hours.index else "" for h in range(24)]])
        tensor = self.root / "processed/fixture.npz"
        result = subprocess.run([
            sys.executable, str(SCRIPTS / "run_preprocess.py"), "--skip-evaluation", "--skip-sliding-window", "--raw-dir", str(raw_dir),
            "--config", str(self.config_path), "--metadata", str(self.metadata),
            "--official-dir", str(self.official), "--monthly-dir", str(self.monthly),
            "--output", str(tensor), "--repaired-dir", str(self.root / "repaired"),
            "--monthly-output-dir", str(self.root / "monthly_repaired"),
            "--official-report-dir", str(self.report_dir), "--report-dir", str(self.root / "repair_reports"),
            "--evaluation-root", str(self.root / "evaluation"),
            "--missing-report-dir", str(self.root / "missing_reports"),
            "--start-date", "2025-01-01", "--end-date", "2025-01-31",
        ], capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertLess(result.stdout.index("檢查整理後月資料數量與結構"), result.stdout.index("優先回補官方有效觀測"))
        with np.load(tensor) as source:
            self.assertEqual(source["values"].shape, (2, 2, 31 * 24))
            self.assertFalse(np.isnan(source["values"]).any())
            self.assertEqual(source["values"][0, 0, 5], 3)
            self.assertEqual(source["values"][0, 0, 24], 5)
            self.assertEqual(source["values"][1, 0, 24], 15)
        sidecar = json.loads(tensor.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["source"]["format"], "monthly")
        repaired_month = self.root / "monthly_repaired/air_quality_hourly_selected_2025-01.csv"
        self.assertEqual(sidecar["source"]["files"][0]["sha256"], hashlib.sha256(repaired_month.read_bytes()).hexdigest())
        with np.load(self.root / "processed/fixture_so2.npz") as so2, np.load(self.root / "processed/fixture_pm25.npz") as pm25:
            self.assertEqual(so2["values"].shape, (2, 31 * 24))
            self.assertEqual(pm25["values"].shape, (2, 31 * 24))
            self.assertEqual(so2["measurement_code"].item(), "SO2")
            self.assertEqual(pm25["measurement_code"].item(), "PM2.5")
            self.assertFalse(np.isnan(so2["values"]).any())
            self.assertFalse(np.isnan(pm25["values"]).any())
        with np.load(self.root / "repaired/fixture_linear_idw.npz") as repaired:
            self.assertFalse(np.isnan(repaired["values"]).any())
            self.assertEqual(repaired["values"][0, 0, 5], 3)
            self.assertEqual(repaired["values"][0, 0, 25], 3.5)
            np.testing.assert_equal(repaired["values"][0, 0, 100:104], 4)
            np.testing.assert_equal(repaired["values"][1, 0, 70:72], 10)
            np.testing.assert_equal(repaired["repair_flags"][0, 0, 100:104], 7)
            self.assertEqual(repaired["repair_flags"][0, 0, 25], 1)
            self.assertEqual(repaired["repair_flags"][0, 0, 9], 6)
            self.assertEqual(repaired["repair_flags"][0, 0, 24], 0)
        missing = pd.read_csv(self.root / "missing_reports/missing_cells.csv")
        self.assertTrue(missing.empty)


if __name__ == "__main__":
    unittest.main()
