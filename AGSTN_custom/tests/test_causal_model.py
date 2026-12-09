# 資料整合驗收：快取稽核、獨立重算、模型更新及未來資訊不變性。
"""Audit real causal caches and feed unscaled samples into the AGSTN model."""

from __future__ import annotations

import contextlib
import hashlib
import io
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from AGSTN_custom import build_adjacency_matrices, build_feature_tensor
from AGSTN_custom.model import AGSTN
from GenerateIMF.eemd import eemd_decompose
from GenerateIMF.make_causal_imf_samples import SampleInput, compute_causal_samples


SAMPLE_DIR = Path(__file__).resolve().parents[2] / "DataPreprocess/data/air_quality/samples"


def setUpModule():
    # 暫時縮減 PyTorch 執行緒，讓小型矩陣測試穩定且快速。
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    # 測試結束後還原原本的執行緒設定，避免影響其他模組。
    torch.set_num_threads(_previous_threads)


def _read(path, keys=None):
    # 讀取指定 NPZ 欄位，禁止 pickle，避免誤讀原始 samples tuple。
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (archive.files if keys is None else keys)}


def _model_inputs(X_raw, imfs):
    # 逐筆呼叫真正的前處理函數，再沿新 batch 軸堆疊。
    A = torch.from_numpy(np.stack([build_adjacency_matrices(x) for x in X_raw]))
    P = torch.from_numpy(np.stack([
        build_feature_tensor(imf, x) for imf, x in zip(imfs, X_raw)
    ]))
    X = P[..., 0].transpose(1, 2).contiguous()
    return X, A, P


class CausalCacheModelTests(unittest.TestCase):
    # 使用正式因果快取；class 屬性累積稽核與模型測試結果供報告取用。
    audit_results = []
    model_results = []
    recomputed_signals = 0

    @classmethod
    def setUpClass(cls):
        # 一次載入兩個正式快取；沒有本機資料時明確略過，不改用年度 IMF。
        paths = {slug: SAMPLE_DIR / f"imf_samples_{slug}_tau6_k3.npz" for slug in ("pm25", "so2")}
        if not all(path.is_file() for path in paths.values()):
            raise unittest.SkipTest("Local causal IMF caches are unavailable.")
        cls.caches = {slug: _read(path) for slug, path in paths.items()}
        cls.audit_results = []
        cls.model_results = []
        cls.recomputed_signals = 0

    def pair(self, slug, delta):
        # 以窗口起點 join X/Y 與 IMF，並核對測項、站序、時間與標籤提前量。
        cache = self.caches[slug]
        xy = _read(
            SAMPLE_DIR / f"air_quality_tensor_2025_{slug}_tau6_delta{delta}.npz",
            ("X", "Y", "measurement_code", "tau", "delta", "station_ids", "station_names",
             "timestamps", "input_start_indices", "target_indices"),
        )
        self.assertEqual(xy["measurement_code"].item(), cache["measurement_code"].item())
        self.assertEqual(int(xy["tau"]), int(cache["tau"]))
        self.assertEqual(int(xy["delta"]), delta)
        for key in ("station_ids", "station_names", "timestamps"):
            np.testing.assert_array_equal(xy[key], cache[key])
        starts = cache["input_start_indices"]
        self.assertEqual(len(np.unique(starts)), len(starts))
        mapping = {int(start): j for j, start in enumerate(starts)}
        positions = np.array([mapping[int(start)] for start in xy["input_start_indices"]])
        tau = int(xy["tau"])
        np.testing.assert_array_equal(cache["input_end_indices"][positions], xy["input_start_indices"] + tau - 1)
        np.testing.assert_array_equal(xy["target_indices"], xy["input_start_indices"] + tau + delta - 1)
        self.assertTrue((xy["target_indices"] < len(xy["timestamps"])).all())
        self.assertTrue((xy["target_indices"] >= 0).all())
        return xy, positions

    def test_cache_contract_hashes_alignment_padding_and_reconstruction(self):
        # 全面檢查來源雜湊、有限值、遮罩補零與分量加 residue 的重建誤差。
        for slug, cache in self.caches.items():
            with self.subTest(measurement=slug):
                self.assertEqual(cache["imf_source_mode"].item(), "causal_window")
                self.assertEqual(int(cache["decomposition_history_steps"]), 6)
                self.assertEqual(int(cache["k"]), 3)
                self.assertEqual(int(cache["tau"]), 6)
                np.testing.assert_array_equal(cache["axis_order"], ["window", "station", "imf", "time"])
                for value in cache.values():
                    self.assertFalse(value.dtype.hasobject)
                samples, mask, counts = cache["samples"], cache["imf_mask"], cache["original_imf_counts"]
                S, N, k, tau = samples.shape
                self.assertEqual(samples.dtype, np.float32)
                self.assertTrue(np.isfinite(samples).all())
                self.assertEqual(mask.shape, (S, N, k))
                self.assertEqual(mask.dtype, np.bool_)
                self.assertEqual(counts.shape, (S, N))
                self.assertIn(counts.dtype.kind, "iu")
                self.assertTrue((counts >= 0).all())
                self.assertEqual(cache["residue"].shape, (S, N, tau))
                self.assertTrue(np.isfinite(cache["residue"]).all())
                np.testing.assert_array_equal(mask, np.arange(k)[None, None, :] < counts[..., None])
                np.testing.assert_array_equal(samples[~mask], 0)
                np.testing.assert_array_equal(cache["input_end_indices"], cache["input_start_indices"] + tau - 1)
                for path, digest in zip(cache["source_sample_files"], cache["source_sample_sha256"], strict=True):
                    self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest)
                errors = []
                for delta in (1, 5):
                    xy, positions = self.pair(slug, delta)
                    self.assertEqual(xy["X"].shape, (len(positions), N, tau))
                    self.assertEqual(xy["Y"].shape, (len(positions), N, 1))
                    self.assertTrue(np.isfinite(xy["X"]).all() and np.isfinite(xy["Y"]).all())
                    reconstructed = samples[positions].sum(axis=2, dtype=np.float64) + cache["residue"][positions]
                    error = float(np.max(np.abs(reconstructed - xy["X"])))
                    self.assertLessEqual(error, 1e-4)
                    errors.append(error)
                self.assertEqual(max(errors), float(cache["max_reconstruction_error"]))
                unique, frequencies = np.unique(counts, return_counts=True)
                self.audit_results.append({
                    "measurement": cache["measurement_code"].item(), "shape": list(samples.shape), "num_imfs": k,
                    "actual_imf_counts": {int(n): int(f) for n, f in zip(unique, frequencies)},
                    "zero_padding_fraction": float((~mask).mean()),
                    "max_reconstruction_error": max(errors), "sha256_verified": True,
                })

    def test_cached_imfs_match_independent_eemd_recomputation(self):
        # 抽取首／中／尾窗口及分量最多的案例，以相同種子獨立重算 EEMD。
        for slug, cache in self.caches.items():
            xy, positions = self.pair(slug, 1)
            X = xy["X"]
            # Every station at the first, middle and last window, plus the
            # window/station with the highest actual mode count.
            selected = {(q, i) for q in (0, len(X) // 2, len(X) - 1) for i in range(X.shape[1])}
            peak_j, peak_i = np.unravel_index(np.argmax(cache["original_imf_counts"]), cache["original_imf_counts"].shape)
            peak_q = np.flatnonzero(positions == peak_j)
            if len(peak_q):
                selected.add((int(peak_q[0]), int(peak_i)))
            for q, i in sorted(selected):
                with self.subTest(measurement=slug, window=q, station=i):
                    expected = np.zeros((3, X.shape[2]), dtype=np.float32)
                    count = 0
                    if np.ptp(X[q, i]) != 0:
                        result = eemd_decompose(
                            X[q, i], trials=int(cache["trials"]),
                            noise_width=float(cache["noise_width"]), seed=int(cache["seed"]),
                        )
                        count = result.available_imfs
                        keep = min(3, count)
                        expected[:keep] = result.imfs[:keep]
                    self.assertEqual(int(cache["original_imf_counts"][positions[q], i]), count)
                    np.testing.assert_array_equal(cache["samples"][positions[q], i], expected)
                    type(self).recomputed_signals += 1

    def check_model(self, device):
        # 四組實際資料各組 batch=32，檢查 forward、有限梯度、Adam 更新與單筆 batch。
        for slug, cache in self.caches.items():
            for delta in (1, 5):
                with self.subTest(device=device, measurement=slug, delta=delta):
                    xy, positions = self.pair(slug, delta)
                    q = np.linspace(0, len(positions) - 1, 32, dtype=int)
                    raw_X = xy["X"][q]
                    imfs = cache["samples"][positions[q]]
                    before_X, before_imfs = raw_X.copy(), imfs.copy()
                    X, A, P = [tensor.to(device) for tensor in _model_inputs(raw_X, imfs)]
                    Y = torch.from_numpy(xy["Y"][q]).to(device)
                    self.assertEqual(tuple(P.shape), (32, 6, 6, 4))
                    torch.testing.assert_close(X, P[..., 0].transpose(1, 2), rtol=0, atol=0)
                    torch.testing.assert_close(A, A.transpose(-1, -2), rtol=1e-5, atol=1e-6)
                    torch.manual_seed(123)
                    model = AGSTN(num_nodes=6, tau=6, num_imfs=3).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                    before = {name: p.detach().clone() for name, p in model.named_parameters()}
                    optimizer.zero_grad()
                    prediction = model(X, A, P)
                    self.assertEqual(prediction.shape, Y.shape)
                    loss = nn.functional.mse_loss(prediction, Y)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    optimizer.step()
                    changed = sum(not torch.equal(before[name], p) for name, p in model.named_parameters())
                    self.assertGreater(changed, 0)
                    with torch.no_grad():
                        after = nn.functional.mse_loss(model(X, A, P), Y)
                        self.assertTrue(torch.isfinite(after))
                        self.assertEqual(tuple(model(X[:1], A[:1], P[:1]).shape), (1, 6, 1))
                        attention = model.attention_adjust.weights(X)
                        self.assertTrue(torch.isfinite(attention).all())
                        self.assertTrue(((attention >= 0) & (attention <= 1)).all())
                    np.testing.assert_array_equal(raw_X, before_X)
                    np.testing.assert_array_equal(imfs, before_imfs)
                    self.model_results.append({
                        "measurement": cache["measurement_code"].item(), "delta": delta,
                        "device": device, "batch_size": 32, "num_imfs": 3, "prediction_shape": list(prediction.shape),
                        "loss_before_one_step": loss.item(), "loss_after_one_step": after.item(),
                        "parameters_with_finite_gradients": len(list(model.parameters())),
                        "updated_parameters": changed,
                        "attention_min": attention.min().item(), "attention_max": attention.max().item(),
                        "attention_near_zero_fraction": (attention < 1e-4).float().mean().item(),
                        "attention_near_one_fraction": (attention > 1 - 1e-4).float().mean().item(),
                    })

    def test_model_cpu_forward_backward_and_optimizer_step(self):
        # 以 CPU 跑完整的實際資料模型介面驗收。
        self.check_model("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable.")
    def test_model_cuda_forward_backward_and_optimizer_step(self):
        # GPU 可用時使用相同案例，驗證張量與參數的 device 一致。
        self.check_model("cuda")


class FutureInvarianceTests(unittest.TestCase):
    # 用合成序列改動／追加未來值，確認歷史窗口特徵與預測不變。
    @staticmethod
    def source(values):
        # 由合成時間序列建出逐窗口輸入；最後一點保留為 delta=1 的標籤位置。
        N, T = values.shape
        tau = 6
        X = np.lib.stride_tricks.sliding_window_view(values, tau, axis=1)[:, :T - tau].transpose(1, 0, 2)
        return SampleInput(
            measurement_code="PM2.5", measurement_name="synthetic", X=X, tau=tau,
            starts=np.arange(len(X)), station_ids=np.arange(N).astype(str),
            station_names=np.arange(N).astype(str), timestamps=np.arange(T).astype(str),
            counties=None, source_tensor="synthetic", source_files=(), source_deltas=(1,),
        )

    def test_future_changes_and_appends_preserve_past_imfs_and_model_inputs(self):
        # 比較未來擾動與未來追加前後的 IMF、A、P，以及同一模型的歷史預測。
        values = np.array([
            [1, 4, 2, 5, 1, 6, 3, 7, 2, 5, 4, 8, 1, 7],
            [5, 2, 6, 1, 7, 3, 5, 2, 8, 1, 6, 3, 9, 2],
        ], dtype=np.float32)
        original = self.source(values)
        changed_values = values.copy()
        changed_values[:, 8:] += 1000  # Origin for window q=2 ends at index 7.
        changed = self.source(changed_values)
        appended = self.source(np.concatenate((values, np.full((2, 4), 2000, dtype=np.float32)), axis=1))
        settings = dict(k=3, trials=3, noise_width=0.05, seed=42, workers=1, chunk_size=3)
        with contextlib.redirect_stdout(io.StringIO()):
            first = compute_causal_samples(original, **settings)
            future = compute_causal_samples(changed, **settings)
            longer = compute_causal_samples(appended, **settings)
        for baseline, perturbed, extended in zip(first, future, longer):
            np.testing.assert_array_equal(baseline[:3], perturbed[:3])
            np.testing.assert_array_equal(baseline, extended[:len(baseline)])
        inputs = _model_inputs(original.X[2:3], first[0][2:3])
        torch.manual_seed(123)
        model = AGSTN(2, 6).eval()
        with torch.no_grad():
            prediction = model(*inputs)
            for source, decomposition in ((changed, future), (appended, longer)):
                other_inputs = _model_inputs(source.X[2:3], decomposition[0][2:3])
                for expected, actual in zip(inputs, other_inputs):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(model(*other_inputs), prediction, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
