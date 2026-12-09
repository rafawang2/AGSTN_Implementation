"""曲線驗收：實際停止長度、最佳存檔標記、單一 epoch 與舊紀錄補畫。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np

from AGSTN_custom.plotting import plot_run_directory, plot_training_curves


class PlottingTests(unittest.TestCase):
    """以真實 Matplotlib Figure 檢查資料與圖檔，不依賴 GUI 或截圖比對。"""

    def setUp(self):
        # val 最低點故意不等於最佳存檔點，模擬 min_delta 的影響。
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.history = [
            {"epoch": i, "train_mse": train, "val_mse": val}
            for i, (train, val) in enumerate(zip([12, 11, 10, 9, 8], [10, 9.8, 9.4, 9.3, 9.2]), start=1)
        ]

    def test_curves_end_at_recorded_epoch_and_mark_actual_checkpoint(self):
        # 指定實際 best=3，不能自動改標成 validation argmin 所在的 epoch=5。
        figure = Figure()
        output = self.folder / "training_curves.png"
        with patch("AGSTN_custom.plotting.Figure", return_value=figure):
            self.assertEqual(plot_training_curves(self.history, 3, output, early_stopped=True), output)
        axis = figure.axes[0]
        lines = {line.get_label(): line for line in axis.lines}
        np.testing.assert_array_equal(lines["Train MSE"].get_xdata(), [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(lines["Validation MSE"].get_ydata(), [10, 9.8, 9.4, 9.3, 9.2])
        self.assertLessEqual(axis.get_xlim()[1], 5.5)
        self.assertIn("Early stop at epoch 5", axis.get_title())
        np.testing.assert_allclose(axis.collections[0].get_offsets(), [[3, 9.4]])
        self.assertIn("Best checkpoint: epoch 3", axis.get_legend_handles_labels()[1])
        self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_single_epoch_is_drawn_without_singular_axis_limits(self):
        # 一個 epoch 的快速除錯也必須能正常輸出，best 與最後 epoch 會重合。
        figure = Figure()
        with patch("AGSTN_custom.plotting.Figure", return_value=figure):
            plot_training_curves(self.history[:1], 1, self.folder / "single.png")
        self.assertEqual(figure.axes[0].get_xlim(), (0.5, 1.5))
        self.assertIn("Training end at epoch 1", figure.axes[0].get_title())

    def test_existing_run_infers_early_stop_without_retraining(self):
        # 舊版 metrics 沒有 early_stopped；history=5、原定 epochs=200 即可推知早停。
        with (self.folder / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "train_mse", "val_mse"])
            writer.writeheader()
            writer.writerows(self.history)
        (self.folder / "metrics.json").write_text(json.dumps({"best_epoch": 3, "epochs_ran": 5}), encoding="utf-8")
        (self.folder / "config.json").write_text(json.dumps({"arguments": {
            "epochs": 200, "measurement": "pm25", "delta": 1, "tau": 6, "num_imfs": 3,
        }}), encoding="utf-8")
        figure = Figure()
        with patch("AGSTN_custom.plotting.Figure", return_value=figure):
            output = plot_run_directory(self.folder)
        self.assertTrue(output.is_file())
        self.assertIn("Early stop at epoch 5", figure.axes[0].get_title())
        self.assertLessEqual(figure.axes[0].get_xlim()[1], 5.5)

    def test_invalid_history_or_missing_checkpoint_is_rejected(self):
        # 不完整、非有限與錯誤順序的資料不能畫出看似有效的曲線。
        cases = (
            ([], 1), ([{"epoch": 1, "train_mse": 2}], 1),
            ([{"epoch": 1, "train_mse": float("nan"), "val_mse": 2}], 1),
            ([{"epoch": 0, "train_mse": 1, "val_mse": 2}], 0),
            (self.history[::-1], 3), (self.history, 9), (self.history, True),
        )
        for history, best in cases:
            with self.subTest(best=best, history=history):
                with self.assertRaises(ValueError):
                    plot_training_curves(history, best, self.folder / "invalid.png")


if __name__ == "__main__":
    # 可獨立執行圖表測試，不需要載入正式訓練資料。
    unittest.main()
