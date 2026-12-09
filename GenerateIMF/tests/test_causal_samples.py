from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from GenerateIMF import eemd_decompose
from GenerateIMF.make_causal_imf_samples import (
    compute_causal_samples,
    load_sample_inputs,
    main,
    save_causal_samples,
)


class CausalSampleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.values = np.asarray([
            [1, 4, 2, 5, 1, 6, 3, 7, 2, 5, 4],
            [5, 2, 6, 1, 7, 3, 5, 2, 8, 1, 6],
        ], dtype=np.float32)

    def write_sources(self, values: np.ndarray, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        tau = 6
        stamps = np.asarray([f"2025-01-01T{hour:02d}:00:00+08:00" for hour in range(values.shape[1])])
        for delta in (1, 3):
            S = values.shape[1] - tau - delta + 1
            X = np.lib.stride_tricks.sliding_window_view(values, tau, axis=1)[:, :S].transpose(1, 0, 2)
            starts = np.arange(S, dtype=np.int64)
            np.savez_compressed(
                folder / f"air_quality_tensor_2025_pm25_tau6_delta{delta}.npz",
                X=X, tau=np.int32(tau), delta=np.int32(delta),
                input_start_indices=starts, target_indices=starts + tau + delta - 1,
                measurement_code=np.asarray("PM2.5"), measurement_name=np.asarray("PM2.5"),
                station_ids=np.asarray(["47", "58"]), station_names=np.asarray(["美濃", "小港"]),
                timestamps=stamps, source_tensor=np.asarray("synthetic.npz"),
            )

    def test_each_output_uses_only_its_own_x_and_aligns_across_deltas(self):
        first_folder = self.folder / "original"
        second_folder = self.folder / "future_changed"
        self.write_sources(self.values, first_folder)
        changed = self.values.copy()
        changed[:, -2] += 1000  # Inside only the last historical window.
        self.write_sources(changed, second_folder)

        source = load_sample_inputs(first_folder, "pm25", 6)
        samples, counts, residues = compute_causal_samples(
            source, k=3, trials=3, noise_width=0.05, seed=42, workers=1, chunk_size=2
        )
        self.assertEqual(samples.shape, (5, 2, 3, 6))
        self.assertEqual(counts.shape, (5, 2))
        np.testing.assert_allclose(samples.sum(axis=2) + residues, source.X, atol=1e-5)

        expected = eemd_decompose(source.X[0, 0], trials=3, seed=42)
        np.testing.assert_allclose(samples[0, 0, :expected.available_imfs], expected.imfs, atol=1e-6)
        other = load_sample_inputs(second_folder, "pm25", 6)
        other_samples, _, _ = compute_causal_samples(
            other, k=3, trials=3, noise_width=0.05, seed=42, workers=1, chunk_size=2
        )
        np.testing.assert_array_equal(samples[:-1], other_samples[:-1])

        output = self.folder / "imf_samples_pm25_tau6_k3.npz"
        save_causal_samples(output, source, samples, counts, residues,
                            k=3, trials=3, noise_width=0.05, seed=42)
        with np.load(output, allow_pickle=False) as archive:
            self.assertEqual(archive["samples"].shape, (5, 2, 3, 6))
            self.assertEqual(str(archive["imf_source_mode"]), "causal_window")
            self.assertEqual(int(archive["decomposition_history_steps"]), 6)
            self.assertEqual(archive["original_imf_counts"].shape, (5, 2))
            self.assertEqual(archive["imf_mask"].shape, (5, 2, 3))
            np.testing.assert_array_equal(archive["input_start_indices"], np.arange(5))
            np.testing.assert_array_equal(archive["input_end_indices"], np.arange(5, 10))
            self.assertEqual(archive["source_sample_deltas"].tolist(), [1, 3])

    def test_cli_defaults_create_three_imfs_with_canonical_filename(self):
        self.write_sources(self.values, self.folder)
        with contextlib.redirect_stdout(io.StringIO()):
            status = main([
                "--samples-dir", str(self.folder), "--measurement", "pm25",
                "--trials", "3", "--workers", "1",
            ])
        self.assertEqual(status, 0)
        with np.load(self.folder / "imf_samples_pm25_tau6_k3.npz", allow_pickle=False) as data:
            self.assertEqual(int(data["k"]), 3)
            self.assertEqual(data["samples"].shape, (5, 2, 3, 6))
            self.assertEqual(data["imf_source_mode"].item(), "causal_window")

    def test_mismatched_delta_windows_are_rejected(self):
        self.write_sources(self.values, self.folder)
        path = self.folder / "air_quality_tensor_2025_pm25_tau6_delta3.npz"
        with np.load(path, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files}
        fields["X"] = fields["X"].copy()
        fields["X"][0, 0, 0] = 999
        np.savez_compressed(path, **fields)
        with self.assertRaisesRegex(ValueError, "X windows do not match"):
            load_sample_inputs(self.folder, "pm25", 6)


if __name__ == "__main__":
    unittest.main()

