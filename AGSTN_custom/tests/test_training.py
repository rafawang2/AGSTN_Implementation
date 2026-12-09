"""訓練流程驗收：時間切分、防止錯配，以及從 CLI 到 checkpoint 的完整流程。"""

from __future__ import annotations

import contextlib
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from AGSTN_custom.dataset import AGSTNDataset, load_samples, split_by_target_time
from AGSTN_custom.model import AGSTN
from AGSTN_custom.train import effective_num_imfs, build_parser, run_epoch, run_training, validate_arguments
from AGSTN_custom.plotting import plot_training_curves


def setUpModule():
    # 小矩陣測試使用單執行緒，避免 thread pool 啟動成本大於運算本身。
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    # 測試不應永久改變其他程式的 PyTorch 設定。
    torch.set_num_threads(_previous_threads)


class TrainingTests(unittest.TestCase):
    """只在 TemporaryDirectory 建立合成資料，不修改正式 NPZ。"""

    def setUp(self):
        # 故意讓 X/Y 與 IMF 採不同列順序，確認載入器沒有直接按列號配對。
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.xy_path = self.folder / "air_quality_tensor_2025_pm25_tau4_delta1.npz"
        self.imf_path = self.folder / "imf_samples_pm25_tau4_k3.npz"
        tau, T = 4, 40
        values = np.stack([2 + np.arange(T) / 20, 3 + np.sin(np.arange(T) / 3)]).astype(np.float32)
        starts = np.arange(T - tau)[::-1].copy()
        origin = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=8)))
        metadata = {
            "measurement_code": np.asarray("PM2.5"), "station_ids": np.asarray(["47", "58"]),
            "station_names": np.asarray(["美濃", "小港"]),
            "timestamps": np.asarray([(origin + timedelta(hours=i)).isoformat() for i in range(T)]),
            "tau": np.int32(tau),
        }
        self.xy_fields = {
            **metadata, "delta": np.int32(1), "input_start_indices": starts,
            "target_indices": starts + tau,
            "X": np.stack([values[:, s:s + tau] for s in starts]),
            "Y": np.stack([values[:, s + tau:s + tau + 1] for s in starts]),
        }
        np.savez_compressed(self.xy_path, **self.xy_fields)
        cache_starts = np.roll(np.arange(len(starts)), 5)
        cache_X = np.stack([values[:, s:s + tau] for s in cache_starts])
        imfs = np.zeros((len(starts), 2, 3, tau), dtype=np.float32)
        imfs[:, 0, 0] = 0.1 * np.sin(cache_starts[:, None] + np.arange(tau))
        counts = np.tile(np.array([[1, 0]], dtype=np.int16), (len(starts), 1))
        # 這裡用可精算的合成分量驗證資料契約；真正 EEMD 已由其他整合測試驗證。
        self.imf_fields = {
            **metadata, "samples": imfs, "residue": cache_X - imfs.sum(axis=2),
            "original_imf_counts": counts, "imf_mask": np.arange(3)[None, None, :] < counts[..., None],
            "k": np.int32(3), "imf_source_mode": np.asarray("causal_window"),
            "decomposition_history_steps": np.int32(tau), "input_start_indices": cache_starts,
            "input_end_indices": cache_starts + tau - 1,
            "source_sample_files": np.asarray([str(self.xy_path)]), "source_sample_deltas": np.array([1]),
            "source_sample_sha256": np.asarray([hashlib.sha256(self.xy_path.read_bytes()).hexdigest()]),
            "trials": np.int32(3), "noise_width": np.float64(0.05), "seed": np.uint64(42),
        }
        np.savez_compressed(self.imf_path, **self.imf_fields)

    def load(self):
        # 各案例共用同一條正式讀取路徑。
        return load_samples(self.xy_path, self.imf_path, expected_measurement="PM2.5", expected_tau=4, expected_delta=1)

    def test_join_uses_start_indices_and_dataset_preserves_original_units(self):
        # 快取列號和 X/Y 列號不同，仍應找到正確的歷史特徵。
        data = self.load()
        for q, start in enumerate(data.input_start_indices):
            j = int(np.flatnonzero(self.imf_fields["input_start_indices"] == start)[0])
            np.testing.assert_array_equal(data.imfs[q], self.imf_fields["samples"][j])
        indices = np.array([0, 3, 7])
        dataset = AGSTNDataset(data, indices)
        self.assertEqual(tuple(dataset.A_norm.shape), (3, 4, 2, 2))
        self.assertEqual(tuple(dataset.P.shape), (3, 4, 2, 4))
        np.testing.assert_array_equal(dataset.X.numpy(), data.X_raw[indices])
        np.testing.assert_array_equal(dataset.Y.numpy(), data.Y[indices])
        torch.testing.assert_close(dataset.X, dataset.P[..., 0].transpose(1, 2), rtol=0, atol=0)

    def test_splits_follow_target_time_even_when_file_order_is_reversed(self):
        # 三組應完整且互斥，標籤時間必須依序排列，沒有隨機切分。
        data = self.load()
        splits = split_by_target_time(data)
        joined = np.concatenate(list(splits.values()))
        np.testing.assert_array_equal(np.sort(joined), np.arange(len(data.X_raw)))
        targets = {name: data.target_indices[indices] for name, indices in splits.items()}
        for times in targets.values():
            self.assertTrue((np.diff(times) > 0).all())
        self.assertLess(targets["train"][-1], targets["val"][0])
        self.assertLess(targets["val"][-1], targets["test"][0])

    def test_invalid_cache_contracts_are_rejected_before_training(self):
        # 每次只破壞一項契約，避免一個錯誤掩蓋另一個錯誤。
        cases = (
            ("mode", "causal_window"), ("history", "history"), ("k", "k"),
            ("station", "station_ids"), ("duplicate", "unique"), ("padding", "zero-padded"),
        )
        for problem, message in cases:
            fields = {key: value.copy() for key, value in self.imf_fields.items()}
            if problem == "mode":
                fields["imf_source_mode"] = np.asarray("full_series")
            elif problem == "history":
                fields["decomposition_history_steps"] = np.int32(40)
            elif problem == "k":
                fields["k"] = np.int32(4)
            elif problem == "station":
                fields["station_ids"] = fields["station_ids"][::-1].copy()
            elif problem == "duplicate":
                fields["input_start_indices"][0] = fields["input_start_indices"][1]
            else:
                fields["samples"][0, 1, 2, 0] = 1
            np.savez_compressed(self.imf_path, **fields)
            with self.subTest(problem=problem):
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_changed_xy_source_hash_is_rejected(self):
        # 即使資料值沒改，來源檔已換版本時也必須重新確認快取來源。
        np.savez_compressed(self.xy_path, **self.xy_fields, note=np.asarray("changed version"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load()

    def test_inconsistent_target_indices_are_rejected(self):
        # 標籤不能因 off-by-one 而變成另一個提前量。
        fields = {key: value.copy() for key, value in self.xy_fields.items()}
        fields["target_indices"][0] += 1
        np.savez_compressed(self.xy_path, **fields)
        with self.assertRaisesRegex(ValueError, "target_indices"):
            self.load()

    def test_zero_imf_baseline_does_not_need_an_imf_file(self):
        # k=0 的 P 只剩原始觀測值，其他輸入輸出軸保持不變。
        data = load_samples(self.xy_path, None, num_imfs=0)
        self.assertEqual(data.imfs.shape[2], 0)
        dataset = AGSTNDataset(data, np.arange(3))
        self.assertEqual(tuple(dataset.P.shape), (3, 4, 2, 1))
        prediction = AGSTN(2, 4, num_imfs=0)(dataset.X, dataset.A_norm, dataset.P)
        self.assertEqual(tuple(prediction.shape), (3, 2, 1))

    def test_no_imf_switch_uses_one_gcn_feature_and_is_saved(self):
        # --no-imf 將 P 的最後一軸固定為 1，並把解析後設定寫入 checkpoint。
        args = build_parser().parse_args(["--no-imf", "--num-imfs", "3"])
        self.assertFalse(args.use_imf)
        self.assertEqual(effective_num_imfs(args), 0)
        data = load_samples(self.xy_path, None, num_imfs=effective_num_imfs(args))
        dataset = AGSTNDataset(data, np.arange(3))
        self.assertEqual(tuple(dataset.P.shape), (3, 4, 2, 1))
        model = AGSTN(2, 4, num_imfs=effective_num_imfs(args))
        self.assertEqual(model.cnn_branch.gcn.blocks[0].in_features, 1)
        prediction = model(dataset.X, dataset.A_norm, dataset.P)
        self.assertEqual(tuple(prediction.shape), (3, 2, 1))

    def test_epoch_metrics_weight_the_last_small_batch_correctly(self):
        # 36 筆配 batch=5，尾端只有一筆；不能直接平均各 batch 的 MSE。
        data = self.load()
        dataset = AGSTNDataset(data, np.arange(len(data.X_raw)))
        model = AGSTN(2, 4)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        metrics = run_epoch(model, DataLoader(dataset, batch_size=5), torch.device("cpu"), phase="test")
        truth = data.Y.astype(np.float64)
        self.assertAlmostEqual(metrics["mse"], float(np.mean(truth**2)), places=12)
        self.assertAlmostEqual(metrics["mae"], float(np.mean(np.abs(truth))), places=12)

    def test_invalid_training_arguments_are_rejected(self):
        # 不合法參數應在建立任何實驗輸出之前失敗。
        args = build_parser().parse_args(["--train-ratio", "0.8", "--val-ratio", "0.3"])
        with self.assertRaisesRegex(ValueError, "ratio"):
            validate_arguments(args)

    def test_direct_cli_saves_best_checkpoint_metrics_and_reproducible_predictions(self):
        # 從非專案目錄直接啟動，驗證 import bootstrap、debug 與所有輸出檔案。
        script = Path(__file__).resolve().parents[1] / "train.py"
        output = self.folder / "runs"
        completed = subprocess.run(
            [sys.executable, str(script), "--samples-dir", str(self.folder), "--tau", "4",
             "--epochs", "2", "--patience", "1", "--batch-size", "8", "--device", "cpu",
             "--lr-step-size", "1", "--lr-gamma", "0.5", "--output-dir", str(output), "--debug"],
            cwd=self.folder, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("[train] X=", completed.stdout)
        runs = list(output.iterdir())
        self.assertEqual(len(runs), 1)
        run = runs[0]
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["data_standardization"], "none")
        with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual(len(history), 2)
        self.assertAlmostEqual(float(history[1]["learning_rate"]), 0.0005)
        self.assertAlmostEqual(metrics["best_val_mse"], min(float(row["val_mse"]) for row in history))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["epoch"], metrics["best_epoch"])
        model = AGSTN(**checkpoint["model_kwargs"]).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        data = self.load()
        with np.load(run / "split_indices.npz", allow_pickle=False) as splits:
            test_indices = splits["test"]
        dataset = AGSTNDataset(data, test_indices)
        with torch.no_grad():
            expected = model(dataset.X, dataset.A_norm, dataset.P).numpy()
        with np.load(run / "test_predictions.npz", allow_pickle=False) as prediction:
            np.testing.assert_allclose(prediction["y_pred"], expected, rtol=1e-5, atol=1e-6)
            error = prediction["y_pred"].astype(np.float64) - prediction["y_true"]
            self.assertAlmostEqual(metrics["test_mae"], float(np.mean(np.abs(error))), places=12)
            self.assertAlmostEqual(metrics["test_rmse"], float(np.sqrt(np.mean(error**2))), places=12)
            np.testing.assert_array_equal(prediction["target_indices"], data.target_indices[test_indices])
        self.assertTrue((run / "test_predictions.csv").is_file())
        self.assertTrue((run / "split_manifest.json").is_file())
        self.assertTrue((run / "training_curves.png").is_file())
        self.assertEqual(metrics["stopped_epoch"], 2)
        self.assertEqual(metrics["training_curve"], "training_curves.png")
        self.assertTrue((run / "test_ranking_metrics.csv").is_file())
        self.assertTrue(0 <= metrics["test_ndcg"] <= 1)
        self.assertIsNone(metrics["test_p_at_5"])  # 此合成測試只有兩站，不能當成 P@5。

    def test_early_stop_plots_all_completed_epochs_and_marks_best_checkpoint(self):
        # 控制 validation MSE，在 epoch=4 觸發 patience=2，最佳存檔應停留在 epoch=2。
        validation_losses = iter([10.0, 9.0, 9.5, 9.8])

        def controlled_epoch(model, loader, device, *, phase, optimizer=None, **kwargs):
            # test 仍使用真實評估路徑；僅控制 train/val 以穩定重現早停。
            if phase == "test":
                return run_epoch(model, loader, device, phase=phase, **kwargs)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (sum(parameter.sum() for parameter in model.parameters()) * 0).backward()
                optimizer.step()
                return {"mse": 12.0, "grad_norm": 0.0}
            value = next(validation_losses)
            return {"mse": value, "mae": value**0.5, "rmse": value**0.5}

        args = build_parser().parse_args([
            "--samples-dir", str(self.folder), "--tau", "4", "--epochs", "10",
            "--patience", "2", "--device", "cpu", "--output-dir", str(self.folder / "early_runs"),
        ])
        with contextlib.redirect_stdout(io.StringIO()), \
                patch("AGSTN_custom.train.run_epoch", side_effect=controlled_epoch), \
                patch("AGSTN_custom.train.plot_training_curves", wraps=plot_training_curves) as plot:
            metrics = run_training(args)
        self.assertTrue(metrics["early_stopped"])
        self.assertEqual(metrics["epochs_ran"], 4)
        self.assertEqual(metrics["stopped_epoch"], 4)
        self.assertEqual(metrics["best_epoch"], 2)
        history, best, output = plot.call_args.args
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])
        self.assertEqual(best, 2)
        self.assertTrue(plot.call_args.kwargs["early_stopped"])
        self.assertTrue(output.is_file())
        checkpoint = torch.load(Path(metrics["run_dir"]) / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["epoch"], best)


if __name__ == "__main__":
    # 可單獨執行此檔，也可由 unittest discover 收集。
    unittest.main()
