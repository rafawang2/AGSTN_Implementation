"""Numerical and checkpoint round-trip checks for the no-LSTM ablation."""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from AGSTN_wo_LSTM import evaluate, train
from AGSTN_wo_LSTM.dataset import AGSTNDataset, load_samples
from AGSTN_wo_LSTM.model import AGSTN


def setUpModule():
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_previous_threads)


class AblationTests(unittest.TestCase):
    def test_cnn_attention_matches_hand_calculation_and_backpropagates(self):
        model = AGSTN(2, 4, num_imfs=0, gcn_hidden_dim=1, cnn_kernel_size=2)
        self.assertFalse(any(isinstance(module, nn.RNNBase) for module in model.modules()))
        self.assertFalse(any("lstm" in key.lower() for key in model.state_dict()))
        with torch.no_grad():
            for block in model.cnn_branch.gcn.blocks:
                block.linear1.weight.fill_(1)
                block.linear2.weight.fill_(1)
            model.cnn_branch.conv.weight.fill_(1)
            model.cnn_branch.conv.bias.zero_()
            model.attention_adjust.projection.weight.zero_()
        X = torch.tensor([[[1., 2., 3., 4.], [2., 4., 6., 8.]]])
        A = torch.eye(2).reshape(1, 1, 2, 2).expand(1, 4, 2, 2)
        P = X.transpose(1, 2).unsqueeze(-1)
        prediction = model(X, A, P)
        # Identity GCN; convolution means are 5 and 10; sigmoid(0) = 1/2.
        # Averaging against a removed/zero branch would incorrectly halve these.
        torch.testing.assert_close(prediction, torch.tensor([[[2.5], [5.]]]))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        prediction.square().mean().backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(prediction.detach(), model(X, A, P).detach()))

    def test_singleton_axes_and_imf_modes(self):
        for B, N, tau, k, kernel in ((1, 1, 3, 0, 3), (2, 5, 6, 3, 3), (1, 3, 1, 3, 1)):
            with self.subTest(B=B, N=N, tau=tau, k=k):
                model = AGSTN(N, tau, num_imfs=k, cnn_kernel_size=kernel)
                X = torch.rand(B, tau, N).transpose(1, 2)
                P = torch.cat((X.transpose(1, 2).unsqueeze(-1), torch.zeros(B, tau, N, k)), dim=-1)
                A = torch.eye(N).reshape(1, 1, N, N).expand(B, tau, N, N)
                prediction = model(X, A, P)
                self.assertEqual(tuple(prediction.shape), (B, N, 1))
                self.assertTrue(torch.isfinite(prediction).all())

    def test_training_checkpoint_and_evaluation_with_and_without_imf(self):
        self.assertIs(train.AGSTN, AGSTN)
        self.assertIs(evaluate.AGSTN, AGSTN)
        self.assertFalse(hasattr(train.build_parser().parse_args([]), "lstm_hidden_dim"))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            tau, T = 4, 40
            values = np.stack((2 + np.arange(T) / 20, 3 + np.sin(np.arange(T) / 3))).astype(np.float32)
            starts = np.arange(T - tau, dtype=np.int64)
            X = np.stack([values[:, s:s + tau] for s in starts])
            origin = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=8)))
            metadata = {
                "measurement_code": np.asarray("PM2.5"), "tau": np.int32(tau),
                "station_ids": np.asarray(["47", "58"]), "station_names": np.asarray(["A", "B"]),
                "timestamps": np.asarray([(origin + timedelta(hours=i)).isoformat() for i in range(T)]),
                "input_start_indices": starts,
            }
            xy_path = folder / "air_quality_tensor_2025_pm25_tau4_delta1.npz"
            imf_path = folder / "imf_samples_pm25_tau4_k3.npz"
            np.savez_compressed(
                xy_path, **metadata, X=X, Y=np.stack([values[:, s + tau:s + tau + 1] for s in starts]),
                delta=np.int32(1), target_indices=starts + tau,
            )
            np.savez_compressed(
                imf_path, **metadata, samples=np.zeros((len(starts), 2, 3, tau), dtype=np.float32),
                residue=X, original_imf_counts=np.zeros((len(starts), 2), dtype=np.int16),
                imf_mask=np.zeros((len(starts), 2, 3), dtype=bool), k=np.int32(3),
                imf_source_mode=np.asarray("causal_window"), decomposition_history_steps=np.int32(tau),
                input_end_indices=starts + tau - 1, source_sample_files=np.asarray([str(xy_path)]),
                source_sample_sha256=np.asarray([hashlib.sha256(xy_path.read_bytes()).hexdigest()]),
                source_sample_deltas=np.asarray([1]), trials=np.int32(3),
                noise_width=np.float64(0.05), seed=np.uint64(42),
            )
            for imf_flag, k in (("--use-imf", 3), ("--no-imf", 0)):
                with self.subTest(num_imfs=k), contextlib.redirect_stdout(io.StringIO()):
                    args = train.build_parser().parse_args([
                        "--samples-dir", str(folder), "--tau", str(tau), "--epochs", "1",
                        "--batch-size", "8", "--device", "cpu", "--debug", imf_flag,
                        "--output-dir", str(folder / "runs"),
                    ])
                    trained = train.run_training(args)
                    run_dir = Path(trained["run_dir"])
                    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
                    self.assertEqual(checkpoint["config"]["model_variant"], "AGSTN_wo_LSTM")
                    self.assertEqual(checkpoint["model_kwargs"]["num_imfs"], k)
                    self.assertNotIn("lstm_hidden_dim", checkpoint["model_kwargs"])
                    restored = AGSTN(**checkpoint["model_kwargs"]).eval()
                    restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
                    evaluated = evaluate.run_evaluation(evaluate.build_parser().parse_args([
                        "--run-dir", str(run_dir), "--device", "cpu", "--batch-size", "3",
                    ]))
                    self.assertEqual(evaluated["model_variant"], "AGSTN_wo_LSTM")
                    self.assertAlmostEqual(trained["test_mse"], evaluated["test_mse"], places=5)
                    with np.load(run_dir / "test_predictions.npz") as original, \
                            np.load(Path(evaluated["evaluation_dir"]) / "test_predictions.npz") as replay:
                        np.testing.assert_array_equal(original["sample_indices"], replay["sample_indices"])
                        np.testing.assert_allclose(original["y_pred"], replay["y_pred"], rtol=1e-6, atol=1e-6)
                        data = load_samples(xy_path, imf_path if k else None, num_imfs=k)
                        dataset = AGSTNDataset(data, original["sample_indices"])
                        with torch.inference_mode():
                            prediction = restored(dataset.X, dataset.A_norm, dataset.P).numpy()
                        np.testing.assert_allclose(original["y_pred"], prediction, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
