from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from GenerateIMF.plot_imfs import load_window, main, plot_window


class PlotWindowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.original_file = self.folder / "air_quality_tensor_2025_pm25_tau4_delta1.npz"
        self.imf_file = self.folder / "imf_samples_pm25_tau4_k3.npz"
        self.stamps = np.asarray([f"2025-01-01T{hour:02d}:00:00+08:00" for hour in range(8)])
        self.series = np.asarray([
            [10, 11, 12, 13, 14, 15, 16, 17],
            [20, 21, 22, 23, 24, 25, 26, 27],
        ], dtype=np.float32)
        self.write_files()

    def write_files(self, *, mode: str = "causal_window", corrupt_original: bool = False):
        # The original NPZ and IMF NPZ intentionally use different row orders.
        raw_starts = np.asarray([4, 2], dtype=np.int64)
        imf_starts = np.asarray([2, 4], dtype=np.int64)
        X = np.stack([self.series[:, start:start + 4] for start in raw_starts])
        if corrupt_original:
            X[1, 0, 0] += 10
        np.savez_compressed(
            self.original_file, X=X, input_start_indices=raw_starts,
            tau=np.int32(4), measurement_code=np.asarray("PM2.5"),
            station_ids=np.asarray(["47", "58"]), station_names=np.asarray(["美濃", "小港"]),
            timestamps=self.stamps,
        )
        source = np.stack([self.series[:, start:start + 4] for start in imf_starts])
        samples = np.zeros((2, 2, 3, 4), dtype=np.float32)
        samples[:, 0, 0] = 0.25
        counts = np.asarray([[1, 0], [1, 0]], dtype=np.int16)
        residue = source - samples.sum(axis=2)
        np.savez_compressed(
            self.imf_file, samples=samples, residue=residue,
            original_imf_counts=counts,
            imf_mask=np.arange(3)[None, None, :] < counts[:, :, None],
            imf_source_mode=np.asarray(mode), measurement_code=np.asarray("PM2.5"),
            tau=np.int32(4), k=np.int32(3), input_start_indices=imf_starts,
            input_end_indices=imf_starts + 3,
            station_ids=np.asarray(["47", "58"]), station_names=np.asarray(["美濃", "小港"]),
            timestamps=self.stamps,
        )

    def test_selects_original_x_by_start_index_and_plots(self):
        data = load_window(self.imf_file, self.original_file, "美濃", 0)
        self.assertEqual(data.start_index, 2)
        self.assertEqual(data.actual_imf_count, 1)
        np.testing.assert_array_equal(data.original, [12, 13, 14, 15])
        self.assertEqual(data.times[0].hour, 2)
        output = self.folder / "figure.png"
        self.assertEqual(plot_window(data, output), output)
        self.assertGreater(output.stat().st_size, 1000)

        empty = load_window(self.imf_file, self.original_file, "58", 1)
        self.assertEqual(empty.actual_imf_count, 0)
        np.testing.assert_array_equal(empty.original, [24, 25, 26, 27])

    def test_cli_accepts_explicit_files(self):
        output = self.folder / "custom.png"
        with contextlib.redirect_stdout(io.StringIO()):
            status = main([
                "--imf-file", str(self.imf_file), "--original-file", str(self.original_file),
                "--station", "47", "--window", "0", "--output", str(output),
            ])
        self.assertEqual(status, 0)
        self.assertTrue(output.is_file())

    def test_rejects_noncausal_and_misaligned_files(self):
        self.write_files(mode="full_series")
        with self.assertRaisesRegex(ValueError, "不是逐視窗因果 IMF"):
            load_window(self.imf_file, self.original_file, "47", 0)
        self.write_files(corrupt_original=True)
        with self.assertRaisesRegex(ValueError, "無法重建原始 X"):
            load_window(self.imf_file, self.original_file, "47", 0)


if __name__ == "__main__":
    unittest.main()
