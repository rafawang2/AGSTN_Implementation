"""Verify forecast leads, train-only scaling and reproducible saved evaluations."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from AGCRN.dataset import AGCRNDataset, ValueScaler, load_samples, sha256, split_by_target_time
from AGCRN.evaluate import build_parser as evaluation_parser, run_evaluation
from AGCRN.train import build_parser as training_parser, run_training


def setUpModule():
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_previous_threads)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.tau, T = 4, 43  # N != tau catches accidental axis swaps.
        self.values = np.stack([
            np.arange(T) / 10 + 1, np.arange(T) / 5 + 2, np.full(T, 3),
        ]).astype(np.float32)
        origin = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=8)))
        self.paths = {}
        for measurement, code in (("pm25", "PM2.5"), ("so2", "SO2")):
            for delta in (1, 5):
                starts = np.arange(T - self.tau - delta + 1, dtype=np.int64)[::-1].copy()
                targets = starts + self.tau + delta - 1
                path = self.folder / f"air_quality_tensor_2025_{measurement}_tau4_delta{delta}.npz"
                np.savez_compressed(
                    path, X=np.stack([self.values[:, s:s + self.tau] for s in starts]),
                    Y=self.values[:, targets].T[..., None], tau=np.int32(self.tau), delta=np.int32(delta),
                    input_start_indices=starts, target_indices=targets,
                    measurement_code=np.asarray(code), station_ids=np.asarray(["47", "50", "58"]),
                    station_names=np.asarray(["美濃", "鳳山", "小港"]),
                    timestamps=np.asarray([(origin + timedelta(hours=i)).isoformat() for i in range(T)]),
                    samples=np.asarray([None], dtype=object),  # This unused field must never be unpickled.
                )
                self.paths[measurement, delta] = path

    def train_args(self, *extra):
        return training_parser().parse_args([
            "--samples-dir", str(self.folder), "--tau", "4", "--rnn-units", "8",
            "--num-layers", "1", "--embed-dim", "3", "--epochs", "2", "--batch-size", "8",
            "--device", "cpu", "--output-dir", str(self.folder / "runs"), *extra,
        ])

    def train(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_training(self.train_args(*extra))

    def evaluate(self, run_dir, *extra):
        args = evaluation_parser().parse_args([
            "--run-dir", str(run_dir), "--device", "cpu", "--batch-size", "3", *extra,
        ])
        with contextlib.redirect_stdout(io.StringIO()):
            return run_evaluation(args)

    def test_both_measurements_and_deltas_keep_single_correct_target(self):
        for (measurement, delta), path in self.paths.items():
            with self.subTest(measurement=measurement, delta=delta):
                data = load_samples(path, expected_measurement="PM2.5" if measurement == "pm25" else "SO2",
                                    expected_tau=4, expected_delta=delta)
                np.testing.assert_array_equal(data.Y, self.values[:, data.target_indices].T[..., None])
                self.assertEqual(data.Y.shape[1:], (3, 1))
                splits = split_by_target_time(data)
                for indices in splits.values():
                    self.assertTrue((np.diff(data.target_indices[indices]) > 0).all())
                self.assertLess(data.target_indices[splits["train"][-1]], data.target_indices[splits["val"][0]])
                self.assertLess(data.target_indices[splits["val"][-1]], data.target_indices[splits["test"][0]])
        with self.assertRaisesRegex(ValueError, "delta"):
            load_samples(self.paths["pm25", 1], expected_delta=5)
        with self.assertRaisesRegex(ValueError, "measurement"):
            load_samples(self.paths["so2", 1], expected_measurement="PM2.5")

    def test_scaler_uses_only_unique_training_history_and_axes_are_correct(self):
        data = load_samples(self.paths["pm25", 5])
        splits = split_by_target_time(data)
        scaler = ValueScaler.fit(data, splits["train"])
        history_times = np.unique(data.input_start_indices[splits["train"], None] + np.arange(4))
        expected = self.values[:, history_times]
        np.testing.assert_allclose(scaler.mean, expected.mean(axis=1), rtol=1e-6)
        np.testing.assert_allclose(scaler.std[:2], expected.std(axis=1)[:2], rtol=1e-6)
        self.assertEqual(scaler.std[2], 1)
        changed = data.X_raw.copy()
        changed[np.concatenate([splits["val"], splits["test"]])] += 1000
        other = ValueScaler.fit(replace(data, X_raw=changed), splits["train"])
        np.testing.assert_array_equal(scaler.mean, other.mean)
        np.testing.assert_array_equal(scaler.std, other.std)
        dataset = AGCRNDataset(data, splits["test"], scaler)
        self.assertEqual(tuple(dataset.X.shape[1:]), (4, 3, 1))
        q = splits["test"][0]
        expected_input = ((data.X_raw[q] - scaler.mean[:, None]) / scaler.std[:, None]).T[..., None]
        np.testing.assert_array_equal(dataset.X[0].numpy(), expected_input)
        np.testing.assert_array_equal(dataset.Y[0].numpy(), data.Y[q])
        restored = ValueScaler.from_state_dict(scaler.state_dict(), 3)
        np.testing.assert_array_equal(restored.mean, scaler.mean)

    def test_direct_training_cli_and_saved_evaluation_round_trip(self):
        script = Path(__file__).resolve().parents[1] / "train.py"
        arguments = self.train_args("--measurement", "so2", "--delta", "5")
        command = [sys.executable, str(script)]
        for name in ("samples_dir", "tau", "rnn_units", "num_layers", "embed_dim", "epochs", "batch_size", "device", "output_dir", "measurement", "delta"):
            command.extend(["--" + name.replace("_", "-"), str(getattr(arguments, name))])
        completed = subprocess.run(
            command, cwd=self.folder, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        run_dir, = (self.folder / "runs").iterdir()
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(metrics["best_epoch"], checkpoint["epoch"])
        self.assertEqual(checkpoint["model_kwargs"]["horizon"], 1)
        self.assertEqual(checkpoint["config"]["arguments"]["delta"], 5)
        original_hashes = {name: sha256(run_dir / name) for name in ("best.pt", "split_indices.npz")}
        with patch("torch.optim.Adam", side_effect=AssertionError("must not train")), \
                patch("torch.Tensor.backward", side_effect=AssertionError("must not train")), \
                patch("AGCRN.dataset.split_by_target_time", side_effect=AssertionError("must not resplit")), \
                patch.object(ValueScaler, "fit", side_effect=AssertionError("must not refit")):
            evaluated = self.evaluate(run_dir)
        output = Path(evaluated["evaluation_dir"])
        with np.load(run_dir / "test_predictions.npz") as trained, np.load(output / "test_predictions.npz") as predicted:
            np.testing.assert_allclose(trained["y_pred"], predicted["y_pred"], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(trained["y_true"], predicted["y_true"])
            np.testing.assert_array_equal(trained["sample_indices"], predicted["sample_indices"])
            error = predicted["y_pred"].astype(np.float64) - predicted["y_true"].astype(np.float64)
            self.assertAlmostEqual(evaluated["test_mse"], float(np.mean(error**2)), places=12)
            self.assertAlmostEqual(evaluated["test_mae"], float(np.abs(error).mean()), places=12)
        for name, digest in original_hashes.items():
            self.assertEqual(sha256(run_dir / name), digest)
        for name in ("best.pt", "config.json", "split_manifest.json", "history.csv", "training_curves.png", "test_predictions.csv", "test_ranking_metrics.csv"):
            self.assertTrue((run_dir / name).is_file(), name)
        self.assertTrue((output / "evaluation_config.json").is_file())
        self.assertIsNone(evaluated["test_p_at_5"])  # Three nodes cannot define P@5.
        # The standalone evaluate.py must also work from outside the project.
        completed = subprocess.run(
            [sys.executable, str(script.with_name("evaluate.py")), "--run-dir", str(run_dir), "--device", "cpu"],
            cwd=self.folder, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("Test MSE=", completed.stdout)

    def test_raw_mse_early_stop_uses_best_checkpoint(self):
        metrics = self.train("--normalizer", "none", "--loss", "mse", "--epochs", "5",
                             "--min-delta", "1000000", "--patience", "1")
        self.assertTrue(metrics["early_stopped"])
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["epochs_ran"], 2)
        self.assertEqual(metrics["selection_metric"], "val_mse")
        evaluated = self.evaluate(metrics["run_dir"])
        self.assertEqual(evaluated["data_standardization"], "none")
        self.assertAlmostEqual(evaluated["test_mse"], metrics["test_mse"], places=5)

    def test_changed_data_and_split_are_rejected_but_relocated_data_is_allowed(self):
        metrics = self.train("--epochs", "1")
        run_dir = Path(metrics["run_dir"])
        source = self.paths["pm25", 1]
        relocated = self.folder / "moved"
        relocated.mkdir()
        moved = relocated / source.name
        shutil.copy2(source, moved)
        evaluated = self.evaluate(run_dir, "--samples-dir", str(relocated))
        self.assertTrue(Path(evaluated["evaluation_dir"]).is_dir())
        with np.load(source, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files if name != "samples"}
        fields["Y"][-1] += 1
        np.savez_compressed(moved, **fields)
        with self.assertRaisesRegex(ValueError, "xy_sha256"):
            self.evaluate(run_dir, "--xy-path", str(moved))
        with np.load(run_dir / "split_indices.npz", allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files}
        fields["test"] = fields["test"][::-1].copy()
        np.savez_compressed(run_dir / "split_indices.npz", **fields)
        with self.assertRaisesRegex(ValueError, "split SHA-256"):
            self.evaluate(run_dir)


if __name__ == "__main__":
    unittest.main()
