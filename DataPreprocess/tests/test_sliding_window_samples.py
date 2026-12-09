"""Check forecast offsets, station/time axes and portable NPZ sample output."""

import contextlib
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

from make_sliding_window_samples import (
    SlidingWindowConfig, generate_samples, load_config, load_tensor, make_sliding_windows,
)


class SlidingWindowTests(unittest.TestCase):
    def setUp(self):
        # Each station has a distinct range so swapping station/time axes fails.
        self.values = (100 * np.arange(6)[:, None] + np.arange(12)).astype(np.float32)

    def test_first_and_last_samples_at_both_forecast_horizons(self):
        for delta, count, first_target in ((1, 6, 6), (5, 2, 10)):
            with self.subTest(delta=delta):
                X, Y = make_sliding_windows(self.values, tau=6, delta=delta)
                self.assertEqual(X.shape, (count, 6, 6))
                self.assertEqual(Y.shape, (count, 6, 1))
                self.assertEqual(X.dtype, np.float32)
                np.testing.assert_array_equal(X[0], self.values[:, :6])
                np.testing.assert_array_equal(Y[0, :, 0], self.values[:, first_target])
                np.testing.assert_array_equal(X[-1], self.values[:, count - 1:count + 5])
                np.testing.assert_array_equal(Y[-1, :, 0], self.values[:, -1])

    def test_exactly_enough_history_and_target_produces_one_sample(self):
        X, Y = make_sliding_windows(self.values[:, :11], tau=6, delta=5)
        self.assertEqual(X.shape, (1, 6, 6))
        np.testing.assert_array_equal(Y[0, :, 0], self.values[:, 10])
        X, Y = make_sliding_windows(self.values[:1, :2], tau=1, delta=1)
        np.testing.assert_array_equal(X, [[[0]]])
        np.testing.assert_array_equal(Y, [[[1]]])
        with self.assertRaisesRegex(ValueError, "時間步不足"):
            make_sliding_windows(self.values[:, :10], tau=6, delta=5)

    def test_missing_values_preserve_time_positions(self):
        self.values[2, 3] = np.nan
        self.values[4, 6] = np.nan
        X, Y = make_sliding_windows(self.values, tau=6, delta=1)
        self.assertEqual(len(X), 6)
        self.assertTrue(np.isnan(X[0, 2, 3]))
        self.assertTrue(np.isnan(Y[0, 4, 0]))
        self.assertEqual(Y[1, 4, 0], 407)

    def test_invalid_window_parameters(self):
        for name in ("tau", "delta"):
            for invalid in (0, -1, True, 1.5):
                with self.subTest(name=name, invalid=invalid):
                    arguments = {"tau": 6, "delta": 1, name: invalid}
                    with self.assertRaisesRegex(ValueError, name):
                        make_sliding_windows(self.values, **arguments)

    def save_source(self, path, single=False):
        metadata = {
            "station_ids": np.asarray(["47", "50", "51", "52", "53", "58"]),
            "station_names": np.asarray([f"station-{i}" for i in range(6)]),
            "counties": np.asarray(["高雄市"] * 6),
            "timestamps": np.asarray([f"2025-01-01T{hour:02d}:00:00+08:00" for hour in range(12)]),
        }
        if single:
            np.savez_compressed(path, values=self.values,
                                measurement_code=np.asarray("PM2.5"),
                                measurement_name=np.asarray("細懸浮微粒 PM2.5"), **metadata)
        else:
            np.savez_compressed(path, values=np.stack((self.values, self.values + 1000)),
                                measurement_codes=np.asarray(["SO2", "PM2.5"]),
                                measurement_names=np.asarray(["二氧化硫 SO2", "細懸浮微粒 PM2.5"]),
                                **metadata)

    def test_cli_config_relative_paths_and_all_output_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "參數檔"
            config_dir.mkdir()
            self.save_source(config_dir / "source.npz")
            config_path = config_dir / "windows.json"
            config_path.write_text(json.dumps({
                "input": "source.npz", "output_dir": "samples", "tau": 6, "delta": [1, 5],
            }), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPTS / "make_sliding_window_samples.py"),
                 "--config", str(config_path)], cwd=root,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output_paths = sorted((config_dir / "samples").glob("*.npz"))
            self.assertEqual(len(output_paths), 4)
            for path in output_paths:
                with np.load(path, allow_pickle=True) as bundle:
                    # Only the tuple collection uses object storage.
                    for key in bundle.files:
                        self.assertEqual(bundle[key].dtype.hasobject, key == "samples", key)
                    delta = int(bundle["delta"])
                    offset = 1000 if bundle["measurement_code"].item() == "PM2.5" else 0
                    X, Y = bundle["X"], bundle["Y"]
                    self.assertEqual(len(X), 12 - 6 - delta + 1)
                    samples = bundle["samples"]
                    self.assertEqual(samples.shape, (len(X),))
                    self.assertEqual(bundle["station_ids"].tolist(), ["47", "50", "51", "52", "53", "58"])
                    for index in range(len(X)):
                        self.assertIsInstance(samples[index], tuple)
                        sample_X, sample_Y = samples[index]
                        self.assertEqual(sample_X.shape, (6, 6))
                        self.assertEqual(sample_Y.shape, (6, 1))
                        self.assertEqual(sample_X.dtype, np.float32)
                        self.assertEqual(sample_Y.dtype, np.float32)
                        np.testing.assert_array_equal(sample_X, X[index])
                        np.testing.assert_array_equal(sample_Y, Y[index])
                        np.testing.assert_array_equal(X[index], self.values[:, index:index + 6] + offset)
                        target = int(bundle["target_indices"][index])
                        self.assertEqual(target, index + 6 + delta - 1)
                        np.testing.assert_array_equal(Y[index, :, 0], self.values[:, target] + offset)
                        self.assertEqual(bundle["timestamps"][target], f"2025-01-01T{target:02d}:00:00+08:00")

    def test_sample_inputs_can_be_processed_independently(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            self.save_source(source, single=True)
            with contextlib.redirect_stdout(io.StringIO()):
                paths = generate_samples(SlidingWindowConfig(source, root / "out", 6, (1,)))
            with np.load(paths[0], allow_pickle=True) as bundle:
                samples = bundle["samples"]
                X, Y = samples[0]
                original_Y = Y.copy()
                other_X = samples[1][0].copy()
                # This time step also appears in the next sliding window.
                X[0, 1] = -999
                self.assertEqual(samples[0][0][0, 1], -999)
                np.testing.assert_array_equal(samples[0][1], original_Y)
                np.testing.assert_array_equal(samples[1][0], other_X)
                # Batch arrays remain available independently of sample edits.
                np.testing.assert_array_equal(bundle["X"][0], self.values[:, :6])
                # A transformed X can also be replaced with a different shape.
                samples[0] = (np.stack((X, X * 2)), Y)
                processed_X, label = samples[0]
                self.assertEqual(processed_X.shape, (2, 6, 6))
                np.testing.assert_array_equal(label, original_Y)

    def test_single_measurement_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source_pm25.npz"
            self.save_source(source, single=True)
            with contextlib.redirect_stdout(io.StringIO()):
                paths = generate_samples(SlidingWindowConfig(source, root / "out", 6, (5,)))
            self.assertEqual([path.name for path in paths], ["source_pm25_tau6_delta5.npz"])
            with np.load(paths[0], allow_pickle=False) as bundle:
                self.assertEqual(bundle["X"].shape, (2, 6, 6))
                np.testing.assert_array_equal(bundle["Y"][0, :, 0], self.values[:, 10])
                self.assertEqual(bundle["measurement_code"].item(), "PM2.5")

    def test_config_defaults_scalar_delta_and_invalid_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            base = {"input": "source.npz", "output_dir": "samples"}
            path.write_text(json.dumps(base), encoding="utf-8")
            self.assertEqual(load_config(path).tau, 6)
            self.assertEqual(load_config(path).deltas, (1, 5))
            path.write_text(json.dumps({**base, "delta": 5}), encoding="utf-8")
            self.assertEqual(load_config(path).deltas, (5,))
            for changes in ({"tau": 0}, {"tau": True}, {"delta": []}, {"delta": [1, 1]},
                            {"delta": [0]}, {"delta": [1, 1.5]}, {"delta": True},
                            {"input": ""}, {"output_dir": None}, {"dleta": [1]}):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps({**base, **changes}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_invalid_source_and_long_horizon_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.npz"
            self.save_source(source)
            with self.assertRaisesRegex(ValueError, "時間步不足"):
                generate_samples(SlidingWindowConfig(source, root / "out", 6, (1, 7)))
            self.assertFalse((root / "out").exists())
            np.savez_compressed(source, values=self.values,
                                measurement_code=np.asarray("SO2"),
                                station_ids=np.asarray(["47"]), timestamps=np.arange(12))
            with self.assertRaisesRegex(ValueError, "station_ids"):
                load_tensor(source)


if __name__ == "__main__":
    unittest.main()
