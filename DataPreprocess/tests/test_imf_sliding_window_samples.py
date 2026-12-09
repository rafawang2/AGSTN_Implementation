"""Check independent IMF datasets, window axes, station alignment and padding."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from make_imf_sliding_window_samples import (
    IMFDatasetConfig, IMFWindowConfig, generate_samples, load_config, make_imf_windows,
)
from make_sliding_window_samples import SlidingWindowConfig


class IMFSlidingWindowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.timestamps = np.asarray([f"2025-01-01T{hour:02d}:00:00+08:00" for hour in range(9)])
        self.reference = self.root / "reference.npz"
        np.savez_compressed(
            self.reference, values=np.zeros((2, 2, 9), dtype=np.float32),
            station_ids=np.asarray(["47", "58"]), station_names=np.asarray(["美濃", "小港"]),
            timestamps=self.timestamps, measurement_codes=np.asarray(["PM2.5", "SO2"]),
        )
        self.source_arrays = {}
        sources = []
        for measurement, counts in (("PM2.5", (3, 3)), ("SO2", (4, 2))):
            directory = self.root / measurement
            directory.mkdir()
            # Filename sorting intentionally reverses the reference station order.
            for station, (station_id, name, filename) in enumerate((("47", "美濃", "b.npz"), ("58", "小港", "a.npz"))):
                imfs = (1000 * station + 100 * np.arange(counts[station])[:, None] + np.arange(9)).astype(np.float64)
                self.source_arrays[(measurement, station_id)] = imfs
                np.savez_compressed(
                    directory / filename, imfs=imfs, timestamps=self.timestamps,
                    station_id=np.asarray(station_id), station_name=np.asarray(name),
                    measurement=np.asarray(measurement),
                )
            sources.append(IMFDatasetConfig(measurement, directory, None))
        self.config = IMFWindowConfig(
            SlidingWindowConfig(self.reference, self.root / "samples", 4, (1, 5)), tuple(sources),
        )

    def generate(self, config=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return generate_samples(self.config if config is None else config)

    def test_window_axes_first_last_and_independent_inputs(self):
        original = np.arange(2 * 3 * 9).reshape(2, 3, 9)
        windows = make_imf_windows(original, tau=4)
        self.assertEqual(windows.shape, (6, 2, 3, 4))
        for index in range(6):
            np.testing.assert_array_equal(windows[index], original[:, :, index:index + 4])
        windows[0, 0, 0, 1] = -999
        self.assertEqual(windows[1, 0, 0, 0], 1)
        self.assertEqual(original[0, 0, 1], 1)
        self.assertEqual(make_imf_windows(original, tau=9).shape, (1, 2, 3, 9))
        self.assertEqual(make_imf_windows(original, tau=1).shape, (9, 2, 3, 1))

    def test_separate_datasets_station_order_and_all_window_values(self):
        paths = self.generate()
        self.assertEqual([path.name for path in paths], ["imf_samples_pm25_tau4.npz", "imf_samples_so2_tau4.npz"])
        for path, expected_k, counts in zip(paths, (3, 4), ([3, 3], [4, 2])):
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    self.assertFalse(data[key].dtype.hasobject)
                samples = data["samples"]
                measurement = data["measurement_code"].item()
                self.assertEqual(samples.shape, (6, 2, expected_k, 4))
                self.assertEqual(samples.dtype, np.float64)
                self.assertEqual(data["station_ids"].tolist(), ["47", "58"])
                self.assertEqual(data["original_imf_counts"].tolist(), counts)
                self.assertEqual(data["axis_order"].tolist(), ["window", "station", "imf", "time"])
                self.assertEqual(data["imf_source_mode"].item(), "full_series")
                self.assertEqual(int(data["decomposition_history_steps"]), 9)
                self.assertEqual(Path(data["source_files"][0]).name, "b.npz")
                for station, station_id in enumerate(("47", "58")):
                    original = self.source_arrays[(measurement, station_id)]
                    for start in range(len(samples)):
                        np.testing.assert_array_equal(samples[start, station, :len(original)], original[:, start:start + 4])
                    np.testing.assert_array_equal(samples[:, station, len(original):], 0)
                    np.testing.assert_array_equal(data["imf_mask"][station], np.arange(expected_k) < len(original))
                np.testing.assert_array_equal(data["input_start_indices"], np.arange(6))
                np.testing.assert_array_equal(data["input_end_indices"], np.arange(3, 9))
                # Select the exact windows that have a future label at either delta.
                for delta in (1, 5):
                    count = 9 - 4 - delta + 1
                    aligned = samples[np.arange(count)]
                    self.assertEqual(aligned.shape[0], count)
                    np.testing.assert_array_equal(aligned[-1, 0, :counts[0]], self.source_arrays[(measurement, "47")][:, count - 1:count + 3])

    def test_explicit_k_is_independent_for_each_dataset(self):
        config = replace(self.config, datasets=(replace(self.config.datasets[0], k=1), replace(self.config.datasets[1], k=6)))
        paths = self.generate(config)
        with np.load(paths[0], allow_pickle=False) as pm25, np.load(paths[1], allow_pickle=False) as so2:
            self.assertEqual(pm25["samples"].shape, (6, 2, 1, 4))
            self.assertEqual(so2["samples"].shape, (6, 2, 6, 4))
            np.testing.assert_array_equal(pm25["samples"][0, 0], self.source_arrays[("PM2.5", "47")][:1, :4])
            np.testing.assert_array_equal(so2["samples"][:, 0, 4:], 0)
            np.testing.assert_array_equal(so2["samples"][:, 1, 2:], 0)

    def write_configs(self):
        directory = self.root / "settings"
        directory.mkdir()
        (directory / "windows.json").write_text(json.dumps({
            "input": "../reference.npz", "output_dir": "../samples", "tau": 4, "delta": [1, 5],
        }), encoding="utf-8")
        path = directory / "imf.json"
        path.write_text(json.dumps({
            "sliding_window_config": "windows.json",
            "datasets": {dataset.measurement: {"input_dir": "../" + dataset.input_dir.name, "k": dataset.k}
                         for dataset in self.config.datasets},
        }), encoding="utf-8")
        return path

    def test_config_relative_paths_and_cli(self):
        path = self.write_configs()
        config = load_config(path)
        self.assertEqual(config.sliding.tau, 4)
        self.assertEqual(config.sliding.output_dir, self.root / "samples")
        self.assertEqual(config.datasets[0].input_dir, self.root / "PM2.5")
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "make_imf_sliding_window_samples.py"),
             "--config", str(path), "--retrospective"],
            cwd=self.root, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list((self.root / "samples").glob("*.npz"))), 2)

    def test_invalid_source_fails_before_either_dataset_is_written(self):
        path = self.config.datasets[1].input_dir / "a.npz"
        with np.load(path, allow_pickle=False) as data:
            original = {key: data[key] for key in data.files}
        for changed in (
            {"timestamps": self.timestamps[::-1]}, {"imfs": np.zeros((2, 8))},
            {"imfs": np.full((2, 9), np.nan)}, {"measurement": np.asarray("PM2.5")},
            {"station_name": np.asarray("錯誤站名")},
        ):
            with self.subTest(changed=list(changed)):
                np.savez_compressed(path, **{**original, **changed})
                with self.assertRaises(ValueError):
                    self.generate()
                self.assertFalse(self.config.sliding.output_dir.exists())

    def test_missing_and_duplicate_stations_are_rejected(self):
        path = self.config.datasets[1].input_dir / "a.npz"
        with np.load(path, allow_pickle=False) as data:
            original = {key: data[key] for key in data.files}
        path.unlink()
        with self.assertRaisesRegex(ValueError, "缺少測站"):
            self.generate()
        np.savez_compressed(path, **original)
        np.savez_compressed(path.with_name("duplicate.npz"), **original)
        with self.assertRaisesRegex(ValueError, "重複測站"):
            self.generate()
        self.assertFalse(self.config.sliding.output_dir.exists())

    def test_invalid_window_parameters_and_source_axes(self):
        for invalid in (0, -1, True, 1.5, 10):
            with self.subTest(tau=invalid), self.assertRaises(ValueError):
                make_imf_windows(np.ones((2, 3, 9)), invalid)
        for shape in ((2, 9), (0, 3, 9), (2, 0, 9)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                make_imf_windows(np.ones(shape), 4)

    def test_invalid_dataset_k_is_rejected_in_config(self):
        path = self.write_configs()
        original = json.loads(path.read_text(encoding="utf-8"))
        for invalid in (0, -1, True, 1.5):
            with self.subTest(k=invalid):
                original["datasets"]["SO2"]["k"] = invalid
                path.write_text(json.dumps(original), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "k"):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
