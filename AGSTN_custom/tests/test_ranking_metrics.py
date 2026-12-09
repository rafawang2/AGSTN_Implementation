"""排序指標驗收：手算、逐時間平均、同分、空相關性與 Top-k 邊界。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from AGSTN_custom.ranking_metrics import compute_ranking_metrics, format_ranking_metrics, save_ranking_metrics


class RankingMetricTests(unittest.TestCase):
    """用六個測站的小例子手算，避免只檢查輸出範圍而漏掉公式錯誤。"""

    def setUp(self):
        # 真實值由高到低，前五站為原始欄索引 0..4。
        self.truth = np.array([[6, 5, 4, 3, 2, 1]], dtype=np.float64)

    def test_perfect_order_is_one_and_inputs_are_not_modified(self):
        # 同時覆蓋模型輸出的 (S,N,1) 排列。
        truth = self.truth[..., None].copy()
        prediction = truth.copy()
        result = compute_ranking_metrics(truth, prediction)
        self.assertEqual(result["ndcg"], 1.0)
        self.assertEqual(result["ndcg_at_k"], 1.0)
        self.assertEqual(result["precision_at_k"], 1.0)
        np.testing.assert_array_equal(truth, self.truth[..., None])
        np.testing.assert_array_equal(prediction, truth)

    def test_reverse_order_matches_hand_calculation(self):
        # 反向排序的 Top-5 仍會交集四站；P@5=4/5，與 NDCG 的位置折扣不同。
        result = compute_ranking_metrics(self.truth, -self.truth)
        discounts = 1 / np.log2(np.arange(1, 7) + 1)
        expected = np.dot([1, 2, 3, 4, 5, 6], discounts) / np.dot([6, 5, 4, 3, 2, 1], discounts)
        expected_at_5 = np.dot([1, 2, 3, 4, 5], discounts[:5]) / np.dot([6, 5, 4, 3, 2], discounts[:5])
        self.assertAlmostEqual(result["ndcg"], expected, places=14)
        self.assertAlmostEqual(result["ndcg_at_k"], expected_at_5, places=14)
        self.assertEqual(result["precision_at_k"], 0.8)

    def test_scores_are_macro_averaged_over_target_times(self):
        # 第二個時間點量綱放大 100 倍，也不能因此取得較大的時間平均權重。
        truth = np.concatenate((self.truth, 100 * self.truth))
        prediction = np.concatenate((self.truth, -self.truth))
        result = compute_ranking_metrics(truth, prediction)
        reverse = compute_ranking_metrics(self.truth, -self.truth)
        self.assertAlmostEqual(result["ndcg"], (1 + reverse["ndcg"]) / 2)
        self.assertAlmostEqual(result["precision_at_k"], 0.9)
        self.assertEqual(result["ndcg_per_sample"].shape, (2,))

    def test_prediction_ties_average_gain_across_cutoff(self):
        # 最後三站的預測相同；即使第六站落在 @5 之外，也要納入同分組平均。
        prediction = np.array([[3, 2, 1, 0, 0, 0]], dtype=float)
        result = compute_ranking_metrics(self.truth, prediction)
        discounts = 1 / np.log2(np.arange(1, 7) + 1)
        expected = np.dot([6, 5, 4, 2, 2, 2], discounts) / np.dot(self.truth[0], discounts)
        expected_at_5 = np.dot([6, 5, 4, 2, 2], discounts[:5]) / np.dot(self.truth[0, :5], discounts[:5])
        self.assertAlmostEqual(result["ndcg"], expected)
        self.assertAlmostEqual(result["ndcg_at_k"], expected_at_5)
        np.testing.assert_array_equal(result["predicted_top_k"], [[0, 1, 2, 3, 4]])

    def test_all_prediction_ties_use_expected_dcg(self):
        # NDCG 對原始站序的排列不敏感；P@5 的同分則明確使用固定站序。
        result = compute_ranking_metrics(self.truth, np.zeros_like(self.truth))
        discounts = 1 / np.log2(np.arange(1, 7) + 1)
        expected = 3.5 * discounts.sum() / np.dot(self.truth[0], discounts)
        self.assertAlmostEqual(result["ndcg"], expected)
        reordered = compute_ranking_metrics(self.truth[:, ::-1], np.zeros_like(self.truth))
        self.assertAlmostEqual(reordered["ndcg"], result["ndcg"])

    def test_constant_and_zero_relevance_have_explicit_policy(self):
        # 相等的正 relevance 不在乎名次；全零 IDCG 的時間點採 0 並保留在平均中。
        truth = np.array([[2] * 6, [0] * 6], dtype=float)
        prediction = np.tile(np.arange(6), (2, 1)).astype(float)
        with np.errstate(all="raise"):
            result = compute_ranking_metrics(truth, prediction)
        np.testing.assert_allclose(result["ndcg_per_sample"], [1, 0])
        self.assertEqual(result["ndcg"], 0.5)
        self.assertEqual(result["zero_relevance_samples"], 1)

    def test_fewer_than_five_stations_is_not_mislabeled_as_p_at_five(self):
        # 小型模型單元測試常只有兩站；完整 NDCG 仍有效，但 P@5/@5 不適用。
        result = compute_ranking_metrics(np.array([[2., 1.]]), np.array([[2., 1.]]))
        self.assertEqual(result["ndcg"], 1.0)
        self.assertIsNone(result["precision_at_k"])
        self.assertIsNone(result["ndcg_at_k"])

    def test_extreme_finite_relevance_does_not_overflow_gain_sums(self):
        # 線性 gain 的共同縮放不可改變分數，也不能改寫原始數值。
        values = np.finfo(np.float64).max / np.arange(1, 7)
        truth = values[None]
        with np.errstate(all="raise"):
            result = compute_ranking_metrics(truth, truth.copy())
        self.assertEqual(result["ndcg"], 1.0)
        self.assertEqual(result["precision_at_k"], 1.0)
        np.testing.assert_array_equal(truth[0], values)

    def test_csv_exports_per_time_scores_and_station_ids(self):
        # 保存逐時間點分數，讓使用者可以從預測檔人工重算平均值。
        truth = np.concatenate((self.truth, self.truth))
        prediction = np.concatenate((self.truth, -self.truth))
        ids = np.array(["47", "50", "51", "52", "53", "58"])
        with tempfile.TemporaryDirectory() as directory:
            summary = save_ranking_metrics(
                Path(directory), truth, prediction, sample_indices=np.array([4, 6]),
                target_indices=np.array([10, 12]), target_timestamps=np.array(["t10", "t12"]), station_ids=ids,
            )
            self.assertAlmostEqual(summary["test_p_at_5"], 0.9)
            self.assertEqual(summary["ranking_definitions"]["precision_minimum"], 0.8)
            self.assertIn("P@5=0.900000", format_ranking_metrics(summary))
            json.dumps(summary, allow_nan=False)
            with (Path(directory) / "test_ranking_metrics.csv").open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["target_index"], "12")
            self.assertEqual(float(rows[1]["p_at_5"]), 0.8)
            self.assertEqual(json.loads(rows[0]["true_top_5_station_ids"]), ["47", "50", "51", "52", "53"])
            self.assertEqual(json.loads(rows[1]["predicted_top_5_station_ids"]), ["58", "53", "52", "51", "50"])

    def test_invalid_shapes_values_and_cutoffs_are_rejected(self):
        # 負預測合法，但真實 relevance 必須非負，不能用 Z-score 標籤直接算此版本。
        cases = (
            (self.truth, np.ones((2, 6)), 5), (-self.truth, self.truth, 5),
            (np.empty((0, 6)), np.empty((0, 6)), 5),
            (np.ones((2, 3, 2)), np.ones((2, 3, 2)), 5),
            (self.truth, np.full((1, 6), np.nan), 5),
            (self.truth.astype(bool), self.truth, 5),
            (self.truth, self.truth.astype(complex), 5),
            (self.truth, self.truth, 0), (self.truth, self.truth, True),
        )
        for truth, prediction, k in cases:
            with self.subTest(k=k, shape=truth.shape), self.assertRaises(ValueError):
                compute_ranking_metrics(truth, prediction, top_k=k)


if __name__ == "__main__":
    # 排序指標只依賴 NumPy，可獨立於模型與正式資料執行。
    unittest.main()
