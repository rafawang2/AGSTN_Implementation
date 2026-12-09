"""獨立 test 程式驗收：固定切分、來源一致、純推論與 CLI 輸出。"""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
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

from AGSTN_custom.dataset import AGSTNDataset, load_samples, split_by_target_time
from AGSTN_custom.evaluate import build_parser, run_evaluation
from AGSTN_custom.model import AGSTN
from AGSTN_custom.train import _split_manifest


def setUpModule():
    # 小矩陣使用單執行緒，測試結束後再還原全域設定。
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    # 測試不應影響使用者其他訓練工作。
    torch.set_num_threads(_previous_threads)


class EvaluationTests(unittest.TestCase):
    """在暫存目錄建立可精算資料與 checkpoint，不修改正式資料或已訓練權重。"""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.run_dir = self.folder / "run"
        self.run_dir.mkdir()
        self.xy_path = self.folder / "air_quality_tensor_2025_pm25_tau4_delta1.npz"
        self.imf_path = self.folder / "imf_samples_pm25_tau4_k3.npz"
        tau, T = 4, 35
        values = (np.arange(2 * T).reshape(2, T) / 10 + 1).astype(np.float32)
        starts = np.arange(T - tau, dtype=np.int64)
        X = np.stack([values[:, s:s + tau] for s in starts])
        Y = np.stack([values[:, s + tau:s + tau + 1] for s in starts])
        origin = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=8)))
        metadata = {
            "tau": np.int32(tau), "measurement_code": np.asarray("PM2.5"),
            "station_ids": np.asarray(["47", "58"]), "station_names": np.asarray(["美濃", "小港"]),
            "timestamps": np.asarray([(origin + timedelta(hours=i)).isoformat() for i in range(T)]),
            "input_start_indices": starts,
        }
        np.savez_compressed(self.xy_path, **metadata, X=X, Y=Y, delta=np.int32(1), target_indices=starts + tau)
        # 單調合成序列用零 IMF 與原訊號 residue，僅測讀取及推論契約。
        self.imf_fields = {
            **metadata, "samples": np.zeros((len(starts), 2, 3, tau), dtype=np.float32), "residue": X,
            "original_imf_counts": np.zeros((len(starts), 2), dtype=np.int16),
            "imf_mask": np.zeros((len(starts), 2, 3), dtype=bool), "k": np.int32(3),
            "imf_source_mode": np.asarray("causal_window"), "decomposition_history_steps": np.int32(tau),
            "input_end_indices": starts + tau - 1, "source_sample_files": np.asarray([str(self.xy_path)]),
            "source_sample_sha256": np.asarray([hashlib.sha256(self.xy_path.read_bytes()).hexdigest()]),
            "source_sample_deltas": np.array([1]), "trials": np.int32(3),
            "noise_width": np.float64(0.05), "seed": np.uint64(42),
        }
        np.savez_compressed(self.imf_path, **self.imf_fields)
        self.data = load_samples(self.xy_path, self.imf_path)
        self.splits = split_by_target_time(self.data)
        self.saved_splits = {
            **self.splits, "target_indices": self.data.target_indices,
            "input_start_indices": self.data.input_start_indices,
            "timestamps": self.data.timestamps, "station_ids": self.data.station_ids,
        }
        np.savez_compressed(self.run_dir / "split_indices.npz", **self.saved_splits)
        self.model_kwargs = {"num_nodes": 2, "tau": 4, "num_imfs": 3, "gcn_hidden_dim": None,
                             "lstm_hidden_dim": None, "cnn_kernel_size": 3}
        torch.manual_seed(123)
        self.model = AGSTN(**self.model_kwargs).eval()
        self.config = {
            "model_kwargs": self.model_kwargs.copy(), "data_standardization": "none", "scaler": None,
            "provenance": self.data.provenance.copy(), "splits": _split_manifest(self.data, self.splits),
            "arguments": {"measurement": "pm25", "delta": 1, "tau": 4, "num_imfs": 3,
                          "gcn_hidden_dim": None, "lstm_hidden_dim": None, "cnn_kernel_size": 3,
                          "batch_size": 8, "seed": 123},
        }
        self.save_checkpoint()

    def save_checkpoint(self):
        # 使用與 train.py 相同的必要 checkpoint 欄位。
        torch.save({"model_kwargs": self.model_kwargs, "model_state_dict": self.model.state_dict(),
                    "epoch": 7, "config": self.config}, self.run_dir / "best.pt")

    def arguments(self, *extra):
        # batch=3 會產生不滿三筆的尾端 batch，連同誤差加權一起測試。
        return build_parser().parse_args(["--run-dir", str(self.run_dir), "--device", "cpu", "--batch-size", "3", *extra])

    def evaluate(self, *extra):
        # 保留測試輸出簡潔，評估時本身不會建立 optimizer。
        with contextlib.redirect_stdout(io.StringIO()):
            return run_evaluation(self.arguments(*extra))

    def test_saved_test_set_predictions_and_metrics_are_reproducible_without_training(self):
        # 阻止任何重新切分或建立 optimizer 的行為；評估仍必須成功。
        checkpoint_bytes = (self.run_dir / "best.pt").read_bytes()
        split_bytes = (self.run_dir / "split_indices.npz").read_bytes()
        with patch("AGSTN_custom.dataset.split_by_target_time", side_effect=AssertionError("must not resplit")), \
                patch("torch.optim.Adam", side_effect=AssertionError("must not train")):
            metrics = self.evaluate("--debug")
        output = Path(metrics["evaluation_dir"])
        self.assertEqual(metrics["best_epoch"], 7)
        self.assertEqual(metrics["test_samples"], len(self.splits["test"]))
        self.assertEqual(metrics["data_standardization"], "none")
        dataset = AGSTNDataset(self.data, self.splits["test"])
        with torch.no_grad():
            expected = self.model(dataset.X, dataset.A_norm, dataset.P).numpy()
        with np.load(output / "test_predictions.npz", allow_pickle=False) as predictions:
            np.testing.assert_allclose(predictions["y_pred"], expected, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(predictions["sample_indices"], self.splits["test"])
            error = predictions["y_pred"].astype(np.float64) - predictions["y_true"]
            self.assertAlmostEqual(metrics["test_mae"], float(np.mean(np.abs(error))), places=12)
            self.assertAlmostEqual(metrics["test_rmse"], float(np.sqrt(np.mean(error**2))), places=12)
        self.assertEqual((self.run_dir / "best.pt").read_bytes(), checkpoint_bytes)
        self.assertEqual((self.run_dir / "split_indices.npz").read_bytes(), split_bytes)
        for name in ("metrics.json", "evaluation_config.json", "test_predictions.csv", "test_indices.npz", "test_ranking_metrics.csv"):
            self.assertTrue((output / name).is_file())
        self.assertTrue(0 <= metrics["test_ndcg"] <= 1)
        self.assertIsNone(metrics["test_p_at_5"])

    def test_corrupt_or_repartitioned_splits_are_rejected(self):
        # 保留原 checkpoint 的 manifest，改 split 檔必須被偵測到。
        for issue in ("overlap", "bounds", "order", "manifest", "targets"):
            fields = {key: value.copy() for key, value in self.saved_splits.items()}
            if issue == "overlap":
                fields["test"][0] = fields["train"][0]
            elif issue == "bounds":
                fields["test"][-1] = len(self.data.X_raw)
            elif issue == "order":
                fields["test"] = fields["test"][::-1]
            elif issue == "manifest":
                fields["train"] = np.append(fields["train"], fields["val"][0])
                fields["val"] = fields["val"][1:]
            else:
                fields["target_indices"] += 1
            np.savez_compressed(self.run_dir / "split_indices.npz", **fields)
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.evaluate()
        self.assertFalse((self.run_dir / "evaluations").exists())

    def test_imf_content_must_match_the_trained_checkpoint(self):
        # 即使改動的只是分解參數 metadata，也不能當成原訓練資料版本。
        self.imf_fields["noise_width"] = np.float64(0.1)
        np.savez_compressed(self.imf_path, **self.imf_fields)
        with self.assertRaisesRegex(ValueError, "imf_sha256"):
            self.evaluate()

    def test_scaled_checkpoint_is_not_silently_evaluated_with_raw_data(self):
        # 未來標準化版本必須搭配相應轉換，不能默默以第一版 raw 資料評估。
        self.config["data_standardization"] = "zscore"
        self.save_checkpoint()
        with self.assertRaisesRegex(ValueError, "standardization"):
            self.evaluate()

    def test_identical_relocated_data_can_be_used(self):
        # 內容不變時允許資料搬家，不要求快取中的舊絕對路徑仍存在。
        moved = self.folder / "moved"
        moved.mkdir()
        for path in (self.xy_path, self.imf_path):
            shutil.copy2(path, moved / path.name)
            path.unlink()  # 只移除本測試產生的暫存來源。
        metrics = self.evaluate("--samples-dir", str(moved))
        config = json.loads((Path(metrics["evaluation_dir"]) / "evaluation_config.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(config["provenance"]["xy_path"]).parent, moved)

    def test_direct_cli_works_from_another_working_directory(self):
        # 實際啟動獨立程式，驗證 main guard 與 import bootstrap。
        script = Path(__file__).resolve().parents[1] / "evaluate.py"
        completed = subprocess.run(
            [sys.executable, str(script), "--run-dir", str(self.run_dir), "--device", "cpu", "--debug"],
            cwd=self.folder, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("[test] X=", completed.stdout)
        self.assertIn("Test MSE=", completed.stdout)
        outputs = list((self.run_dir / "evaluations").iterdir())
        self.assertEqual(len(outputs), 1)
        self.assertTrue((outputs[0] / "metrics.json").is_file())


if __name__ == "__main__":
    # 可獨立執行此測試，不需先跑正式資料的訓練。
    unittest.main()
