"""Regression checks for station selection and the linear/IDW repair rules."""

import csv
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

from preprocess_config import OUTPUT_COLUMNS, load_config, select_station_ids
from repair_air_quality import flag_outliers, masked_evaluation, repair_values
from plot_repair_completeness_comparison import build_summaries, load_monthly_directory


class RepairTests(unittest.TestCase):
    def repair(self, values, **kwargs):
        values = np.asarray(values, dtype=np.float32)
        stations = values.shape[1]
        return repair_values(
            values, codes=["SO2", "PM2.5"][:values.shape[0]],
            station_ids=[str(s) for s in range(stations)], station_names=[str(s) for s in range(stations)],
            timestamps=pd.date_range("2025-01-31 20:00", periods=values.shape[2], freq="h", tz="Asia/Taipei"),
            distances_km=kwargs.pop("distances_km", np.ones((stations, stations)) - np.eye(stations)),
            max_gap_hours=kwargs.pop("max_gap_hours", 3), power=2, **kwargs,
        )

    def test_short_runs_one_to_three_hours_and_cross_month(self):
        for length in (1, 2, 3):
            with self.subTest(length=length):
                series = np.arange(10, dtype=np.float32)
                series[3:3 + length] = np.nan
                repaired, filled, flags, logs, _ = self.repair([[series]])
                np.testing.assert_allclose(repaired[0, 0], np.arange(10))
                self.assertEqual(int(filled.sum()), length)
                self.assertTrue((flags[filled] == 1).all())
                self.assertTrue(all(row["method"] == "linear" for row in logs))

    def test_long_runs_use_original_inverse_distance_weights(self):
        values = np.full((1, 3, 10), 10, dtype=np.float32)
        values[0, 0, 2:6] = np.nan
        values[0, 2] = 30
        distances = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
        repaired, filled, flags, logs, _ = self.repair(values, distances_km=distances)
        # (10 / 1**2 + 30 / 2**2) / (1 / 1**2 + 1 / 2**2) == 14
        np.testing.assert_allclose(repaired[0, 0, 2:6], 14)
        self.assertEqual(int(filled.sum()), 4)
        self.assertTrue((flags[filled] == 7).all())
        self.assertTrue(all(row["method"] == "idw" and row["donor_count"] == 2 for row in logs))

    def test_edges_do_not_extrapolate_and_single_station_cannot_supply_idw(self):
        repaired, filled, _, logs, _ = self.repair([[[np.nan, 10, 20, 30, 40, np.nan]]])
        self.assertFalse(filled.any())
        self.assertTrue(np.isnan(repaired[0, 0, [0, 5]]).all())
        self.assertTrue(all(row["status"] == "no_temporal_endpoints" for row in logs))
        repaired, filled, _, logs, _ = self.repair([[[np.nan, np.nan, np.nan, np.nan, 10]]])
        self.assertFalse(filled.any())
        self.assertTrue(all(row["status"] == "no_same_time_donor" for row in logs))

    def test_imputed_values_never_become_spatial_donors(self):
        values = np.array([[[10] * 9, [20] * 9]], dtype=np.float32)
        values[0, 0, 4] = np.nan  # Linear interpolation will produce 10.
        values[0, 1, 2:7] = np.nan  # Long run has no original donor at hour 4.
        repaired, filled, _, logs, _ = self.repair(values)
        self.assertEqual(repaired[0, 0, 4], 10)
        self.assertTrue(np.isnan(repaired[0, 1, 4]))
        self.assertFalse(filled[0, 1, 4])
        self.assertEqual(logs[-3]["status"], "no_same_time_donor")

    def test_masked_anomalies_and_gaps_share_one_run_length(self):
        original = np.array([[[0, 1, -9, np.nan, np.nan, np.nan, 6, 7], [10] * 8]], dtype=np.float32)
        cleaned = original.copy()
        outliers = np.zeros(original.shape, dtype=bool)
        outliers[0, 0, 2] = True
        cleaned[outliers] = np.nan
        repaired, filled, flags, logs, _ = self.repair(cleaned, original_values=original, outlier_mask=outliers)
        np.testing.assert_allclose(repaired[0, 0, 2:6], 10)
        self.assertEqual(int(filled.sum()), 4)
        self.assertEqual(flags[0, 0, 2], 8)
        self.assertEqual(logs[0]["original_value"], -9)
        self.assertTrue(all(row["gap_hours"] == 4 for row in logs))

    def test_both_pollutants_detect_negative_and_isolated_spikes(self):
        config = load_config()
        values = np.full((2, 1, 60), 2, dtype=np.float32)
        values[:, 0, 10] = 200
        values[:, 0, 20:22] = 300
        values[:, 0, 30:35] = 400  # Sustained episodes must be retained.
        values[:, 0, 40] = -1
        timestamps = pd.date_range("2025-01-01", periods=60, freq="h", tz="Asia/Taipei")
        cleaned, outliers, records = flag_outliers(
            values, codes=["SO2", "PM2.5"], station_ids=["50"], station_names=["Test"],
            timestamps=timestamps, config=config,
        )
        self.assertTrue(outliers[:, 0, [10, 20, 21, 40]].all())
        self.assertFalse(outliers[:, 0, 30:35].any())
        self.assertEqual(len(records), 8)
        self.assertTrue(np.isnan(cleaned[outliers]).all())
        np.testing.assert_equal(values[:, 0, 10], 200)

    def test_irregular_hour_axis_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "hourly grid"):
            repair_values(
                np.zeros((1, 1, 2)), codes=["SO2"], station_ids=["50"], station_names=["Test"],
                timestamps=pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 02:00"]),
                distances_km=np.zeros((1, 1)), max_gap_hours=3, power=2,
            )

    def test_masked_evaluation_covers_short_and_long_rules(self):
        timestamps = pd.date_range("2025-01-01", periods=200, freq="h", tz="Asia/Taipei")
        values = np.broadcast_to(np.arange(200, dtype=np.float32), (2, 2, 200)).copy()
        detail, summary = masked_evaluation(
            values, timestamps=timestamps, codes=["SO2", "PM2.5"], station_ids=["50", "58"],
            station_names=["A", "B"], distances_km=np.array([[0, 1], [1, 0]]),
            max_gap_hours=3, power=2, fraction=0.2, seeds=[42],
        )
        self.assertEqual(set(detail.method), {"linear", "idw"})
        self.assertTrue((summary.loc[summary.method.eq("linear"), "MAE_mean"] == 0).all())
        self.assertTrue((detail.predicted_cells <= detail.masked_cells).all())


class PipelineTests(unittest.TestCase):
    def test_config_validation_and_unrestricted_station_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            for update in ({"station_ids": []}, {"station_ids": ["050", 50]},
                           {"station_ids": [50], "max_gap_hours": 0},
                           {"station_ids": [50], "idw_power": -1},
                           {"station_ids": [50], "unexpected": 1}):
                path.write_text(json.dumps(update), encoding="utf-8")
                with self.subTest(update=update), self.assertRaises(ValueError):
                    load_config(path)
            path.write_text(json.dumps({"station_ids": ["99"], "county": None}), encoding="utf-8")
            config = load_config(path)
            self.assertEqual(select_station_ids({"99": {"county": "Other"}}, config), ["99"])
            with self.assertRaises(ValueError):
                select_station_ids({}, config)

    def test_raw_to_tensor_to_repaired_csv_and_completeness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            config = root / "config.json"
            config.write_text(json.dumps({"station_ids": ["58", "50"], "county": None}), encoding="utf-8")
            metadata = root / "metadata.csv"
            metadata.write_text("siteid,sitename,county,twd97lon,twd97lat\n50,A,Test,120.3,22.6\n58,B,Test,120.4,22.7\n47,C,Test,120.2,22.8\n", encoding="utf-8")
            header = ["siteid", "sitename", "itemengname", "monitordate"] + [f"monitorvalue{h:02d}" for h in range(24)]
            for month, date, offset in (("2025-01", "2025-01-31", 0), ("2025-02", "2025-02-01", 24)):
                with (raw / f"aqx({month}).csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    for sid in (47, 50, 58):
                        for code in ("SO2", "PM2.5", "AMB_TEMP"):
                            baseline = (1 if sid == 50 else 3) if code == "SO2" else (10 if sid == 50 else 20)
                            cells = [str(baseline)] * 24
                            if sid == 50:
                                for h in range(24):
                                    t = offset + h
                                    if code == "SO2" and t in (4, 5, 6, 7):
                                        cells[h] = "x"
                                    if code == "SO2" and t == 12:
                                        cells[h] = "100"
                                    if code == "PM2.5" and t in (23, 24):
                                        cells[h] = ""
                                    if code == "PM2.5" and t == 10:
                                        cells[h] = "-1"
                            writer.writerow([sid, "Test", code, date] + cells)

            def run(script, *arguments):
                result = subprocess.run([sys.executable, str(SCRIPTS / script), "--config", str(config),
                                         *map(str, arguments)], capture_output=True, text=True, encoding="utf-8", errors="replace")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            monthly, processed, repaired, reports = [root / name for name in ("monthly", "processed", "repaired", "reports")]
            tensor = processed / "fixture.npz"
            run("reshape_moenv_air_quality.py", "--input-dir", raw, "--metadata", metadata, "--output-dir", monthly)
            run("make_air_quality_tensor.py", "--input-dir", raw, "--metadata", metadata, "--output", tensor,
                "--start-date", "2025-01-31", "--end-date", "2025-02-01")
            # Exercise the old command as well as the new implementation.
            run("repair_air_quality_idw.py", "--input", tensor, "--metadata", metadata, "--monthly-dir", monthly,
                "--monthly-output-dir", repaired, "--output-dir", processed, "--report-dir", reports, "--skip-evaluation")
            with np.load(processed / "fixture_linear_idw.npz") as bundle:
                self.assertEqual(bundle["values"].shape, (2, 2, 48))
                self.assertEqual(bundle["measurement_codes"].tolist(), ["SO2", "PM2.5"])
                self.assertEqual(bundle["station_ids"].tolist(), ["50", "58"])
                np.testing.assert_allclose(bundle["values"][0, 0, 4:8], 3)
                np.testing.assert_allclose(bundle["values"][1, 0, 23:25], 10)
                self.assertEqual(bundle["values"][1, 0, 10], 10)
                self.assertEqual(bundle["values"][0, 0, 12], 1)
            for path in repaired.glob("*.csv"):
                frame = pd.read_csv(path)
                self.assertEqual(frame.columns.tolist(), OUTPUT_COLUMNS)
                self.assertEqual(set(frame.site_id), {50, 58})
            annual, monthly_summary = build_summaries(load_monthly_directory(monthly),
                                                      load_monthly_directory(repaired), reports / "repair_log.csv")
            self.assertEqual(int(annual.expected_cells.sum()), 192)
            self.assertEqual(int(annual.linear_imputed.sum()), 2)
            self.assertEqual(int(annual.idw_imputed.sum()), 4)
            self.assertEqual(int(annual.outlier_linear_replaced.sum()), 2)
            self.assertTrue((annual.final_completeness_pct == 100).all())
            self.assertEqual(len(monthly_summary), 4)
            # The same tensor can be restricted to a single configured station.
            config.write_text(json.dumps({"station_ids": [58], "county": None}), encoding="utf-8")
            run("repair_air_quality.py", "--input", tensor, "--metadata", metadata, "--monthly-dir", monthly,
                "--monthly-output-dir", root / "single_monthly", "--output-dir", root / "single_tensor",
                "--report-dir", root / "single_reports", "--skip-evaluation")
            with np.load(root / "single_tensor/fixture_linear_idw.npz") as bundle:
                self.assertEqual(bundle["values"].shape, (2, 1, 48))
                self.assertEqual(bundle["station_ids"].tolist(), ["58"])
            empty_log = pd.read_csv(root / "single_reports/repair_log.csv")
            self.assertTrue(empty_log.empty)
            self.assertIn("method", empty_log.columns)


if __name__ == "__main__":
    unittest.main()
