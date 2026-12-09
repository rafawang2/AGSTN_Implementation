from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from GenerateIMF.cli import load_signal, save_result
from GenerateIMF.eemd import eemd_decompose


class EEMDDecompositionTests(unittest.TestCase):
    @staticmethod
    def synthetic_signal(samples: int = 192) -> np.ndarray:
        t = np.linspace(0.0, 1.0, samples, endpoint=False)
        return (
            1.2 * np.sin(2 * np.pi * 24 * t)
            + 0.6 * np.sin(2 * np.pi * 5 * t)
            + 0.25 * t
        )

    def test_requested_shape_and_reconstruction(self):
        signal = self.synthetic_signal()
        result = eemd_decompose(signal, 3, trials=4, noise_width=0.02, seed=17)

        self.assertEqual(result.imfs.shape, (3, signal.size))
        self.assertEqual(result.residue.shape, signal.shape)
        self.assertGreaterEqual(result.available_imfs, 1)
        self.assertLessEqual(result.available_imfs, 3)
        np.testing.assert_allclose(result.reconstruct(), signal, rtol=0.0, atol=1e-12)

    def test_fixed_seed_is_reproducible(self):
        signal = self.synthetic_signal(96)
        first = eemd_decompose(signal, 2, trials=3, seed=123)
        second = eemd_decompose(signal, 2, trials=3, seed=123)

        np.testing.assert_array_equal(first.imfs, second.imfs)
        np.testing.assert_array_equal(first.residue, second.residue)

    def test_unlimited_mode_returns_only_actual_imfs(self):
        signal = self.synthetic_signal(96)
        result = eemd_decompose(signal, trials=3, seed=123)

        self.assertEqual(result.imfs.shape, (result.available_imfs, signal.size))
        self.assertEqual(result.padded_imfs, 0)
        self.assertGreater(result.available_imfs, 0)
        np.testing.assert_allclose(result.reconstruct(), signal, rtol=0.0, atol=1e-12)

    def test_constant_signal_is_residue_and_pads_requested_rows(self):
        signal = np.full(32, 7.5)
        result = eemd_decompose(signal, 3, trials=2)

        self.assertEqual(result.available_imfs, 0)
        self.assertEqual(result.padded_imfs, 3)
        np.testing.assert_array_equal(result.imfs, np.zeros((3, 32)))
        np.testing.assert_array_equal(result.residue, signal)

    def test_invalid_signal_and_parameters_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            eemd_decompose(np.ones((2, 8)), 2)
        with self.assertRaisesRegex(ValueError, "NaN"):
            eemd_decompose([1.0, np.nan, 2.0], 2)
        with self.assertRaisesRegex(ValueError, "num_imfs"):
            eemd_decompose([1.0, 2.0, 3.0], 0)
        with self.assertRaisesRegex(ValueError, "noise_width"):
            eemd_decompose([1.0, 2.0, 3.0], 1, noise_width=-0.1)


class EEMDFileInterfaceTests(unittest.TestCase):
    def test_csv_loading_and_npz_saving(self):
        signal = EEMDDecompositionTests.synthetic_signal(64)
        result = eemd_decompose(signal, 2, trials=2, seed=8)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            csv_path = folder / "input.csv"
            output_path = folder / "output.npz"
            pd.DataFrame({"time": np.arange(signal.size), "value": signal}).to_csv(
                csv_path, index=False
            )

            loaded = load_signal(csv_path, column="value")
            save_result(output_path, result)
            np.testing.assert_allclose(loaded, signal)
            with np.load(output_path) as archive:
                self.assertEqual(archive["imfs"].shape, (2, signal.size))
                np.testing.assert_allclose(
                    archive["imfs"].sum(axis=0) + archive["residue"], signal
                )


if __name__ == "__main__":
    unittest.main()

