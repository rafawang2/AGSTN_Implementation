"""逐個預測時間點計算測站排序指標，最後對時間點取平均。

已確認定義：P@5 為真實／預測 Top-5 的交集比例；NDCG 以非負真實值
作為線性 gain，預設涵蓋全部測站，另報 NDCG@5。
這裡的 top_k 是排序截斷數，與 IMF 分量數 num_imfs 完全獨立。
"""

from __future__ import annotations

# Same ranking definitions as AGSTN_custom for comparable experiments.

import csv
import json
from numbers import Integral
from pathlib import Path

import numpy as np


def _as_scores(values: np.ndarray, name: str) -> np.ndarray:
    """接受 (S,N) 或單步預測的 (S,N,1)，拒絕不明確的多步／空資料。"""
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real numeric NumPy ndarray.")
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError(f"{name} must have nonempty shape (S,N) or (S,N,1).")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} becomes nonfinite after float64 conversion.")
    return values


def compute_ranking_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, *, top_k: int = 5,
) -> dict:
    """回傳平均分數、逐時間點分數與 Top-k 測站的原始欄索引。

    NDCG = sum(rel[predicted_rank] / log2(rank+1)) / ideal_DCG，rank 從 1 起算。
    NDCG 對相同預測分數的整組 gain 取平均，包含跨越 cutoff 的同分組。
    P@k 則以原資料站序打破同分，取得恰好 k 站，維持可重現的集合比較。
    N<k 時 P@k/NDCG@k 回傳 None，不把 P@N 誤標成 P@k。
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    top_k = int(top_k)
    truth, prediction = _as_scores(y_true, "y_true"), _as_scores(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have identical shapes.")
    if (truth < 0).any():
        raise ValueError("y_true relevance must be nonnegative; use original-unit targets.")
    S, N = truth.shape
    true_order = np.argsort(-truth, axis=1, kind="stable")
    predicted_order = np.argsort(-prediction, axis=1, kind="stable")

    # 線性 NDCG 對每列的共同正比例縮放不變。先除最大值，避免極大 gain 求和溢位。
    # 只縮放計分用的暫存 gain，不更動原資料、模型輸入或 P@k 的排序依據。
    maxima = truth.max(axis=1, keepdims=True)
    with np.errstate(under="ignore"):
        relevance = np.divide(truth, maxima, out=np.zeros_like(truth), where=maxima > 0)
    sorted_gains = np.take_along_axis(relevance, predicted_order, axis=1)
    sorted_scores = np.take_along_axis(prediction, predicted_order, axis=1)
    ideal_gains = np.take_along_axis(relevance, true_order, axis=1)

    # 相同預測分數形成同分組；加上列偏移，讓不同時間點的群組 ID 不會混在一起。
    begins_group = np.ones((S, N), dtype=bool)
    begins_group[:, 1:] = sorted_scores[:, 1:] != sorted_scores[:, :-1]
    group_ids = np.cumsum(begins_group, axis=1) - 1 + np.arange(S)[:, None] * N
    sums = np.bincount(group_ids.ravel(), weights=sorted_gains.ravel(), minlength=S * N)
    counts = np.bincount(group_ids.ravel(), minlength=S * N)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    expected_gains = means[group_ids]
    discounts = 1.0 / np.log2(np.arange(N, dtype=np.float64) + 2.0)

    def ndcg_at(cutoff: int) -> np.ndarray:
        """全零真實值的 IDCG=0，定義該時間點 NDCG=0，且仍納入時間平均。"""
        dcg = (expected_gains[:, :cutoff] * discounts[:cutoff]).sum(axis=1)
        ideal = (ideal_gains[:, :cutoff] * discounts[:cutoff]).sum(axis=1)
        return np.clip(np.divide(dcg, ideal, out=np.zeros(S), where=ideal > 0), 0.0, 1.0)

    ndcg = ndcg_at(N)
    available = N >= top_k
    precision = truncated_ndcg = true_top = predicted_top = None
    if available:
        true_top, predicted_top = true_order[:, :top_k], predicted_order[:, :top_k]
        relevant = np.zeros((S, N), dtype=bool)
        np.put_along_axis(relevant, true_top, True, axis=1)
        precision = np.take_along_axis(relevant, predicted_top, axis=1).sum(axis=1) / top_k
        truncated_ndcg = ndcg_at(top_k)
    return {
        "ndcg": float(ndcg.mean()), "ndcg_per_sample": ndcg,
        "ndcg_at_k": float(truncated_ndcg.mean()) if available else None,
        "ndcg_at_k_per_sample": truncated_ndcg,
        "precision_at_k": float(precision.mean()) if available else None,
        "precision_at_k_per_sample": precision,
        "true_top_k": true_top, "predicted_top_k": predicted_top,
        "top_k": top_k, "num_nodes": N, "samples": S,
        "zero_relevance_samples": int((maxima[:, 0] == 0).sum()),
    }


def save_ranking_metrics(
    output_dir: Path, y_true: np.ndarray, y_pred: np.ndarray, *,
    sample_indices: np.ndarray, target_indices: np.ndarray,
    target_timestamps: np.ndarray, station_ids: np.ndarray, top_k: int = 5,
) -> dict:
    """輸出逐時間點 CSV，並回傳可合併到 metrics.json 的純 Python 摘要。"""
    result = compute_ranking_metrics(y_true, y_pred, top_k=top_k)
    S, N, k = result["samples"], result["num_nodes"], result["top_k"]
    for name, values in (("sample_indices", sample_indices), ("target_indices", target_indices),
                         ("target_timestamps", target_timestamps)):
        if np.shape(values) != (S,):
            raise ValueError(f"{name} must have shape ({S},).")
    if np.shape(station_ids) != (N,):
        raise ValueError(f"station_ids must have shape ({N},).")
    available = N >= k
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_ranking_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_index", "target_index", "target_time", "ndcg", f"ndcg_at_{k}", f"p_at_{k}",
                         f"true_top_{k}_station_ids", f"predicted_top_{k}_station_ids"])
        for q in range(S):
            true_ids = [str(station_ids[i]) for i in result["true_top_k"][q]] if available else []
            predicted_ids = [str(station_ids[i]) for i in result["predicted_top_k"][q]] if available else []
            writer.writerow([
                int(sample_indices[q]), int(target_indices[q]), str(target_timestamps[q]),
                float(result["ndcg_per_sample"][q]),
                float(result["ndcg_at_k_per_sample"][q]) if available else None,
                float(result["precision_at_k_per_sample"][q]) if available else None,
                json.dumps(true_ids), json.dumps(predicted_ids),
            ])
    return {
        "test_ndcg": result["ndcg"], f"test_ndcg_at_{k}": result["ndcg_at_k"],
        f"test_p_at_{k}": result["precision_at_k"],
        "ranking_definitions": {
            "query": "one target time; items are stations", "aggregation": "mean across target times",
            "ndcg_gain": "linear nonnegative ground-truth sensor value", "ndcg_cutoff": "all stations",
            "ndcg_prediction_ties": "average gain within each exact score tie group",
            "ndcg_zero_idcg": "score 0, included in mean",
            "precision_relevant_set": "ground-truth top-k stations",
            "precision_ties": "original station order, stable descending sort",
            "top_k": k, "num_nodes": N, "top_k_available": available,
            "zero_relevance_samples": result["zero_relevance_samples"],
            "precision_random_baseline": k / N if available else None,
            "precision_minimum": max(0, 2 * k - N) / k if available else None,
        },
    }


def format_ranking_metrics(metrics: dict) -> str:
    """訓練與獨立評估共用顯示方式；不足 k 站時明確標示 N/A。"""
    k = metrics["ranking_definitions"]["top_k"]
    precision, truncated = metrics[f"test_p_at_{k}"], metrics[f"test_ndcg_at_{k}"]
    precision_text = f"{precision:.6f}" if precision is not None else "N/A"
    truncated_text = f"{truncated:.6f}" if truncated is not None else "N/A"
    return f"NDCG={metrics['test_ndcg']:.6f}, NDCG@{k}={truncated_text}, P@{k}={precision_text}"
