"""讀取因果 IMF、對齊 X/Y，並建立 AGSTN 的四個 Dataset 輸出。

除錯順序：load_samples 檢查 NPZ → split_by_target_time 檢查時間邊界
→ AGSTNDataset.__init__ 檢查單筆 A/P → __getitem__ 檢查送入 batch 的資料。
本版保持原始量綱，不擬合或套用資料標準化。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import build_adjacency_matrices, build_feature_tensor


@dataclass(frozen=True)
class SampleBundle:
    """保存已對齊的資料；第一軸均沿用原始 X/Y 檔的樣本順序。"""

    X_raw: np.ndarray                 # (S,N,tau)，建圖與模型觀測值皆使用原始量綱。
    Y: np.ndarray                     # (S,N,1)，單一固定提前量的標籤。
    imfs: np.ndarray                  # (S,N,k,tau)，已依窗口起點對齊。
    imf_mask: np.ndarray              # (S,N,k)，False 位置必須為零。
    input_start_indices: np.ndarray   # (S,)，完整時間軸上的起點，不能當作陣列列號。
    target_indices: np.ndarray        # (S,)，用來做時間切分與匯出預測。
    station_ids: np.ndarray
    station_names: np.ndarray
    timestamps: np.ndarray
    measurement_code: str
    tau: int
    delta: int
    num_imfs: int
    provenance: dict                  # 檔案路徑、雜湊與 EEMD 設定，供結果追溯。


def _read(path: Path, required: set[str]) -> dict[str, np.ndarray]:
    """只取一般數值／字串欄位，不讀取需要 pickle 的 samples tuple 欄位。"""
    with np.load(path, allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path.name} is missing fields: {sorted(missing)}")
        return {name: archive[name] for name in required}


def _integer_field(data: dict, key: str, minimum: int = 1) -> int:
    """拒絕以浮點數、布林或非 scalar 冒充 tau/delta/k。"""
    value = data[key]
    if value.ndim != 0 or value.dtype.kind not in "iu" or int(value) < minimum:
        raise ValueError(f"{key} must be an integer scalar >= {minimum}.")
    return int(value)


def _indices(values: np.ndarray, name: str, size: int) -> np.ndarray:
    """索引必須唯一、非負，但允許跳號與未排序的快取。"""
    if values.shape != (size,) or values.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array with shape ({size},).")
    if (values < 0).any() or len(np.unique(values)) != size:
        raise ValueError(f"{name} must contain unique nonnegative indices.")
    return values.astype(np.int64)


def _float32(values: np.ndarray, name: str) -> np.ndarray:
    """在進入 PyTorch 前攔下缺值、非數值與 float32 轉換溢位。"""
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite real numeric values.")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values after float32 conversion.")
    return result


def _sha256(path: Path) -> str:
    """以實際來源檔案內容核對 IMF，避免誤用先前版本的快取。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_samples(
    xy_path: Path, imf_path: Path | None, *, num_imfs: int = 3,
    expected_measurement: str | None = None, expected_tau: int | None = None,
    expected_delta: int | None = None,
) -> SampleBundle:
    """載入單一測項／delta；所有驗證完成後才回傳可供訓練的資料。

    k=0 可不提供 IMF 檔。k>0 僅接受 causal_window，且 k 必須完全一致，
    不在這裡偷偷截斷其他實驗的快取，也不自動改用年度 IMF。
    """
    if isinstance(num_imfs, bool) or not isinstance(num_imfs, int) or num_imfs < 0:
        raise ValueError("num_imfs must be a nonnegative integer.")
    xy_path = Path(xy_path).resolve()
    xy = _read(xy_path, {
        "X", "Y", "tau", "delta", "measurement_code", "station_ids",
        "station_names", "timestamps", "input_start_indices", "target_indices",
    })
    tau, delta = _integer_field(xy, "tau"), _integer_field(xy, "delta")
    code = str(xy["measurement_code"].item())
    for name, actual, expected in (
        ("measurement_code", code, expected_measurement),
        ("tau", tau, expected_tau), ("delta", delta, expected_delta),
    ):
        if expected is not None and actual != expected:
            raise ValueError(f"X/Y {name}={actual!r} does not match requested {expected!r}.")
    X, Y = _float32(xy["X"], "X"), _float32(xy["Y"], "Y")
    if X.ndim != 3 or min(X.shape) == 0 or X.shape[2] != tau:
        raise ValueError("X must have nonempty shape (S,N,tau).")
    S, N, _ = X.shape
    if Y.shape != (S, N, 1):
        raise ValueError(f"Y must have shape {(S, N, 1)}; got {Y.shape}.")
    starts = _indices(xy["input_start_indices"], "input_start_indices", S)
    targets = _indices(xy["target_indices"], "target_indices", S)
    if not np.array_equal(targets, starts + tau + delta - 1):
        raise ValueError("target_indices disagree with input_start_indices, tau and delta.")
    station_ids, station_names = xy["station_ids"].astype(str), xy["station_names"].astype(str)
    if station_ids.shape != (N,) or station_names.shape != (N,) or len(np.unique(station_ids)) != N:
        raise ValueError("Station metadata must match N and have unique station_ids.")
    timestamps = xy["timestamps"].astype(str)
    if timestamps.ndim != 1 or not len(timestamps) or targets.max() >= len(timestamps):
        raise ValueError("timestamps do not cover all target_indices.")
    try:
        times = [datetime.fromisoformat(stamp) for stamp in timestamps]
        ordered = all(later > earlier for earlier, later in zip(times, times[1:]))
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamps must contain comparable ISO dates.") from exc
    if not ordered:
        raise ValueError("timestamps must be strictly increasing.")
    xy_hash = _sha256(xy_path)
    provenance = {"xy_path": str(xy_path), "xy_sha256": xy_hash, "imf_path": None}

    # k=0 基準依然使用相同四個模型輸出介面，只是 P 的特徵數變成 1。
    if num_imfs == 0:
        imfs = np.empty((S, N, 0, tau), dtype=np.float32)
        mask = np.empty((S, N, 0), dtype=bool)
    else:
        if imf_path is None:
            raise ValueError("A causal IMF file is required when num_imfs > 0.")
        imf_path = Path(imf_path).resolve()
        imf = _read(imf_path, {
            "samples", "residue", "original_imf_counts", "imf_mask", "k", "tau",
            "imf_source_mode", "decomposition_history_steps", "measurement_code",
            "station_ids", "station_names", "timestamps", "input_start_indices",
            "input_end_indices", "source_sample_files", "source_sample_sha256",
            "source_sample_deltas", "trials", "noise_width", "seed",
        })
        if imf["imf_source_mode"].item() != "causal_window":
            raise ValueError("IMF imf_source_mode must be causal_window.")
        if _integer_field(imf, "k") != num_imfs:
            raise ValueError("IMF k does not match num_imfs.")
        if _integer_field(imf, "tau") != tau or _integer_field(imf, "decomposition_history_steps") != tau:
            raise ValueError("IMF tau/decomposition_history_steps must match the X history.")
        for key in ("measurement_code", "station_ids", "station_names", "timestamps"):
            if not np.array_equal(xy[key], imf[key]):
                raise ValueError(f"IMF {key} does not match X/Y.")
        cache = _float32(imf["samples"], "IMF samples")
        if cache.ndim != 4 or cache.shape[1:] != (N, num_imfs, tau) or len(cache) == 0:
            raise ValueError("IMF samples must have shape (windows,N,k,tau).")
        W = len(cache)
        counts, cache_mask = imf["original_imf_counts"], imf["imf_mask"]
        if counts.shape != (W, N) or counts.dtype.kind not in "iu" or (counts < 0).any():
            raise ValueError("original_imf_counts must have nonnegative integer shape (windows,N).")
        if cache_mask.dtype != np.bool_ or cache_mask.shape != (W, N, num_imfs):
            raise ValueError("imf_mask must have boolean shape (windows,N,k).")
        expected_mask = np.arange(num_imfs)[None, None, :] < counts[..., None]
        if not np.array_equal(cache_mask, expected_mask) or (cache[~cache_mask] != 0).any():
            raise ValueError("imf_mask or its zero-padded components are inconsistent.")
        cache_starts = _indices(imf["input_start_indices"], "IMF input_start_indices", W)
        if not np.array_equal(imf["input_end_indices"], cache_starts + tau - 1):
            raise ValueError("IMF input_end_indices do not match their historical windows.")
        if (cache_starts + tau - 1 >= len(timestamps)).any():
            raise ValueError("IMF historical windows exceed timestamps.")

        # 必須透過起點索引 join；快取可能重新排序，或含其他 delta 用到的窗口。
        window_for_start = {int(start): j for j, start in enumerate(cache_starts)}
        missing = [int(start) for start in starts if int(start) not in window_for_start]
        if missing:
            raise ValueError(f"No IMF window for input_start_indices={missing[:5]}.")
        positions = np.array([window_for_start[int(start)] for start in starts])
        hashes, deltas, files = imf["source_sample_sha256"], imf["source_sample_deltas"], imf["source_sample_files"]
        if hashes.ndim != 1 or deltas.shape != hashes.shape or files.shape != hashes.shape:
            raise ValueError("IMF source file/hash/delta metadata have inconsistent shapes.")
        # 核對目前使用的 X/Y 檔；不依賴快取中原電腦的絕對路徑，允許搬移專案。
        if not any(int(d) == delta and str(digest) == xy_hash for d, digest in zip(deltas, hashes)):
            raise ValueError("X/Y source SHA-256 does not match the causal IMF cache; regenerate the cache.")
        imfs, mask = np.ascontiguousarray(cache[positions]), cache_mask[positions].copy()
        residue = _float32(imf["residue"], "IMF residue")
        if residue.shape != (W, N, tau):
            raise ValueError("IMF residue must have shape (windows,N,tau).")
        reconstructed = imfs.sum(axis=2, dtype=np.float64) + residue[positions]
        if not np.allclose(reconstructed, X, rtol=1e-5, atol=1e-4):
            raise ValueError("Aligned IMF plus residue does not reconstruct X.")
        provenance.update({
            "imf_path": str(imf_path), "imf_sha256": _sha256(imf_path),
            "imf_source_mode": "causal_window", "trials": int(imf["trials"]),
            "noise_width": float(imf["noise_width"]), "eemd_seed": int(imf["seed"]),
        })
    return SampleBundle(X, Y, imfs, mask, starts, targets, station_ids, station_names,
                        timestamps, code, tau, delta, num_imfs, provenance)


def split_by_target_time(
    data: SampleBundle, train_ratio: float = 0.7, val_ratio: float = 0.1,
) -> dict[str, np.ndarray]:
    """依標籤時間切分；先切分才允許訓練 DataLoader shuffle。"""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")
    order = np.argsort(data.target_indices, kind="stable")
    train_end = int(len(order) * train_ratio)
    val_end = train_end + int(len(order) * val_ratio)
    if not 0 < train_end < val_end < len(order):
        raise ValueError("Not enough samples for nonempty train/validation/test splits.")
    return {"train": order[:train_end], "val": order[train_end:val_end], "test": order[val_end:]}


class AGSTNDataset(Dataset):
    """預先計算圖與特徵，避免每個 epoch 反覆執行 NumPy 建圖。

    本資料量很小，快取於 CPU 記憶體即可；DataLoader 只負責組裝 batch，
    移至 GPU 的動作統一在 train.run_epoch 執行。
    """

    def __init__(self, data: SampleBundle, sample_indices: np.ndarray) -> None:
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64).copy()
        if self.sample_indices.ndim != 1 or not len(self.sample_indices):
            raise ValueError("Dataset sample_indices must be a nonempty 1D array.")
        if (self.sample_indices < 0).any() or (self.sample_indices >= len(data.X_raw)).any():
            raise ValueError("Dataset sample_indices are out of range.")
        # 適合設斷點處：確認每筆輸入仍是 (N,tau)，IMF 是 (N,k,tau)。
        self.A_norm = torch.from_numpy(np.stack([
            build_adjacency_matrices(data.X_raw[q]) for q in self.sample_indices
        ]))
        self.P = torch.from_numpy(np.stack([
            build_feature_tensor(data.imfs[q], data.X_raw[q]) for q in self.sample_indices
        ]))
        self.X = self.P[..., 0].transpose(1, 2).contiguous()  # (S,N,tau)，與 P 同尺度。
        self.Y = torch.from_numpy(data.Y[self.sample_indices].copy())

    def __len__(self) -> int:
        """長度是此 split 的樣本數，不是完整時間軸長度。"""
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        """不加 batch 軸；預設 collate 會組成 (B,N,tau) 等張量。"""
        return self.X[index], self.A_norm[index], self.P[index], self.Y[index]
