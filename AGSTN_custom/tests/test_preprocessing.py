# 前處理驗收：先看手算案例，再看軸順序、記憶體與輸入拒絕條件。
"""Acceptance checks for single-sample graph and feature preprocessing."""

from __future__ import annotations

import unittest

import numpy as np

from AGSTN_custom import build_adjacency_matrices, build_feature_tensor


RTOL = 1e-5
ATOL = 1e-6


def assert_output(test, output, shape, *inputs):
    # 共用驗收條件：shape、float32、可寫、C-contiguous 與不共享輸入記憶體。
    test.assertEqual(output.shape, shape)
    test.assertEqual(output.dtype, np.dtype(np.float32))
    test.assertTrue(output.flags.c_contiguous)
    test.assertTrue(output.flags.writeable)
    test.assertTrue(output.flags.owndata)
    test.assertTrue(np.isfinite(output).all())
    for original in inputs:
        test.assertFalse(np.shares_memory(output, original))


class AdjacencyTests(unittest.TestCase):
    # 建圖測試依序涵蓋手算結果、數值極端與記憶體獨立性。
    def test_calculable_examples(self):
        # 以同向、反向、零向量及單站等可手算案例核對每個時間片。
        cases = (
            (np.array([[1, 2], [2, 4]]), np.full((2, 2), 0.5)),
            (np.array([[1, 0], [-1, 0]]), np.eye(2)),
            (np.array([[0, 0], [1, 2]]), np.eye(2)),
            (np.zeros((3, 4)), np.eye(3)),
            (np.array([[2, -3, 4]]), np.ones((1, 1))),
            (np.zeros((1, 1)), np.ones((1, 1))),
        )
        for X, expected in cases:
            with self.subTest(X=X.tolist()):
                original = X.copy()
                result = build_adjacency_matrices(X)
                assert_output(self, result, (X.shape[1], len(X), len(X)), X)
                for matrix in result:
                    np.testing.assert_allclose(matrix, expected, rtol=RTOL, atol=ATOL)
                np.testing.assert_array_equal(X, original)

    def test_symmetric_degree_normalization_with_unequal_degrees(self):
        # 不等 degree 的圖可區分對稱正規化與錯誤的逐列機率正規化。
        X = np.array([[1, 0], [1, 1], [0, 1]])
        cosine = 1.0 / np.sqrt(2.0)
        outer_degree = 1.0 + cosine
        middle_degree = 1.0 + 2.0 * cosine
        edge = cosine / np.sqrt(outer_degree * middle_degree)
        expected = np.array([
            [1.0 / outer_degree, edge, 0.0],
            [edge, 1.0 / middle_degree, edge],
            [0.0, edge, 1.0 / outer_degree],
        ])
        result = build_adjacency_matrices(X)
        np.testing.assert_allclose(result[0], expected, rtol=RTOL, atol=ATOL)
        self.assertFalse(np.allclose(result[0].sum(axis=1), 1.0))
        self.assertTrue((result >= 0).all())
        np.testing.assert_allclose(result, result.transpose(0, 2, 1), rtol=RTOL, atol=ATOL)

    def test_tau_one_keeps_positive_and_negative_nodes_separate(self):
        # 時間軸只有一點仍合法，負 cosine 的邊應截為零。
        X = np.array([[1], [2], [-3], [0]])
        expected = np.eye(4)
        expected[:2, :2] = 0.5
        result = build_adjacency_matrices(X)
        assert_output(self, result, (1, 4, 4), X)
        np.testing.assert_allclose(result[0], expected, rtol=RTOL, atol=ATOL)

    def test_extreme_scales_and_subnormal_observations(self):
        # 開啟嚴格浮點錯誤檢查，驗證逐列縮放可處理極大／極小有限值。
        huge = np.finfo(np.float64).max
        tiny = np.nextafter(0.0, 1.0)
        cases = (
            np.array([[huge, huge / 2], [huge / 2, huge / 4]]),
            np.array([[tiny, 2 * tiny], [2 * tiny, 4 * tiny]]),
            np.array([[1e-300, 2e-300], [1e300, 2e300]]),
        )
        for X in cases:
            with self.subTest(X=X.tolist()), np.errstate(all="raise"):
                result = build_adjacency_matrices(X)
                np.testing.assert_allclose(result, 0.5, rtol=RTOL, atol=ATOL)

    def test_negligible_cross_similarity_can_underflow_to_zero(self):
        # 小到無法用 float32 表示的邊可以變零，但不能產生 NaN/Inf 或例外。
        tiny = np.nextafter(0.0, 1.0)
        X = np.array([[1.0, 0.0], [tiny, 1.0]])
        with np.errstate(all="raise"):
            result = build_adjacency_matrices(X)
        np.testing.assert_array_equal(result, np.repeat(np.eye(2)[None], 2, axis=0))

    def test_integer_limits_do_not_overflow_before_row_scaling(self):
        # 整數極值必須先轉浮點再取絕對值與縮放，避免 signed integer overflow。
        for dtype in (np.int64, np.uint64):
            value = np.iinfo(dtype).min if dtype == np.int64 else np.iinfo(dtype).max
            X = np.full((2, 3), value, dtype=dtype)
            with self.subTest(dtype=dtype), np.errstate(all="raise"):
                result = build_adjacency_matrices(X)
                np.testing.assert_allclose(result, 0.5, rtol=RTOL, atol=ATOL)

    def test_time_slices_and_calls_have_independent_storage(self):
        # 修改一個時間片或一次呼叫的輸出，不應影響其他時間片或輸入。
        X = np.array([[1.0, 2, 3], [2, 3, 4]], dtype=np.float32)
        original = X.copy()
        result = build_adjacency_matrices(X)
        second = build_adjacency_matrices(X)
        assert_output(self, result, (3, 2, 2), X)
        self.assertFalse(np.shares_memory(result, second))
        for t in range(1, len(result)):
            self.assertFalse(np.shares_memory(result[0], result[t]))
            np.testing.assert_array_equal(result[0], result[t])
        result[0, 0, 0] = -99
        np.testing.assert_array_equal(result[1:], second[1:])
        np.testing.assert_array_equal(X, original)

    def test_noncontiguous_readonly_inputs_are_unchanged(self):
        # 使用非連續、唯讀 NumPy 切片，確認函數不會就地修改來源。
        backing = np.arange(32, dtype=np.float64).reshape(4, 8)
        before = backing.copy()
        X = backing[::2, ::-2]
        X.flags.writeable = False
        self.assertFalse(X.flags.c_contiguous)
        result = build_adjacency_matrices(X)
        assert_output(self, result, (4, 2, 2), X, backing)
        expected = build_adjacency_matrices(X.copy())
        np.testing.assert_array_equal(result, expected)
        result[:] = 0
        np.testing.assert_array_equal(backing, before)

    def test_float64_conversion_overflow_is_rejected_when_available(self):
        # 只有平台提供更寬浮點格式時，才檢查轉 float64 的溢位拒絕條件。
        if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
            self.skipTest("This platform has no floating dtype wider than float64.")
        X = np.full((1, 2), np.finfo(np.longdouble).max, dtype=np.longdouble)
        with np.errstate(all="raise"):
            with self.assertRaisesRegex(ValueError, "X.*float64"):
                build_adjacency_matrices(X)


class FeatureTests(unittest.TestCase):
    # 特徵測試重點是 time/node/feature 軸順序與原始值所在位置。
    def test_calculable_example(self):
        # 用需求文件的小矩陣確認原始觀測值永遠放在特徵索引 0。
        X = np.array([[10, 20], [30, 40]])
        IMF_all = np.array([[[1, 2]], [[3, 4]]])
        P = build_feature_tensor(IMF_all, X)
        assert_output(self, P, (2, 2, 2), X, IMF_all)
        np.testing.assert_array_equal(P, [[[10, 1], [30, 3]], [[20, 2], [40, 4]]])

    def test_unequal_axes_and_order_of_every_feature(self):
        # 使用 N=2、k=3、tau=4，逐個索引檢查，避免相等軸長掩蓋轉置錯誤。
        X = 10 * np.arange(2)[:, None] + np.arange(4)
        IMF_all = (
            100 * np.arange(2)[:, None, None]
            + 10 * np.arange(3)[None, :, None]
            + np.arange(4)
        )
        before_X, before_imfs = X.copy(), IMF_all.copy()
        P = build_feature_tensor(IMF_all, X)
        assert_output(self, P, (4, 2, 4), X, IMF_all)
        for t in range(4):
            for i in range(2):
                np.testing.assert_array_equal(
                    P[t, i], [10 * i + t, 100 * i + t, 100 * i + 10 + t, 100 * i + 20 + t]
                )
        np.testing.assert_array_equal(X, before_X)
        np.testing.assert_array_equal(IMF_all, before_imfs)

    def test_zero_imfs_returns_independent_original_feature(self):
        # k=0 仍須回傳新陣列，而不是直接回傳共享記憶體的 X.T。
        X = np.arange(8, dtype=np.float32).reshape(2, 4)
        IMF_all = np.empty((2, 0, 4), dtype=np.float32)
        P = build_feature_tensor(IMF_all, X)
        assert_output(self, P, (4, 2, 1), X, IMF_all)
        np.testing.assert_array_equal(P[:, :, 0], X.T)
        P[:] = -1
        np.testing.assert_array_equal(X, np.arange(8).reshape(2, 4))

    def test_single_station_and_single_time_step(self):
        # 確認單站、單時間點與空 IMF 軸都保留完整三維 P。
        for N, k, tau in ((1, 3, 1), (1, 2, 4), (2, 3, 1), (1, 0, 1)):
            with self.subTest(N=N, k=k, tau=tau):
                X = np.arange(N * tau).reshape(N, tau)
                imfs = np.arange(N * k * tau).reshape(N, k, tau)
                P = build_feature_tensor(imfs, X)
                assert_output(self, P, (tau, N, k + 1), X, imfs)
                np.testing.assert_array_equal(P[:, :, 0], X.T)
                np.testing.assert_array_equal(P[:, :, 1:], imfs.transpose(2, 0, 1))

    def test_noncontiguous_readonly_inputs_and_output_mutation(self):
        # 修改 P 後，底層原始 X/IMF backing array 必須保持原樣。
        X_backing = np.arange(32, dtype=np.float64).reshape(4, 8)
        imf_backing = np.arange(192, dtype=np.float32).reshape(4, 6, 8)
        before_X, before_imfs = X_backing.copy(), imf_backing.copy()
        X, imfs = X_backing[::2, ::-2], imf_backing[::2, ::2, ::-2]
        X.flags.writeable = False
        imfs.flags.writeable = False
        self.assertFalse(X.flags.c_contiguous)
        self.assertFalse(imfs.flags.c_contiguous)
        P = build_feature_tensor(imfs, X)
        assert_output(self, P, (4, 2, 4), X_backing, imf_backing)
        np.testing.assert_array_equal(P[:, :, 0], X.T)
        np.testing.assert_array_equal(P[:, :, 1:], imfs.transpose(2, 0, 1))
        P[:] = -99
        np.testing.assert_array_equal(X_backing, before_X)
        np.testing.assert_array_equal(imf_backing, before_imfs)

    def test_padding_and_mask_are_preserved(self):
        # 補零與遮罩交由上游保存，特徵函數只保留其數值與排列。
        X = np.arange(8).reshape(2, 4)
        imfs = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        mask = np.array([[True, True, False], [True, False, False]])
        imfs[~mask] = 0
        before_imfs, before_mask = imfs.copy(), mask.copy()
        P = build_feature_tensor(imfs, X)
        np.testing.assert_array_equal(P[:, :, 1:].transpose(1, 2, 0)[~mask], 0)
        np.testing.assert_array_equal(imfs, before_imfs)
        np.testing.assert_array_equal(mask, before_mask)

    def test_repeated_calls_have_independent_storage(self):
        # 兩次呼叫產生各自的輸出，不能重用同一個可變緩衝區。
        X = np.ones((2, 4), dtype=np.float32)
        imfs = np.ones((2, 3, 4), dtype=np.float32)
        first = build_feature_tensor(imfs, X)
        second = build_feature_tensor(imfs, X)
        self.assertFalse(np.shares_memory(first, second))
        first[:] = 0
        np.testing.assert_array_equal(second, 1)

    def test_representable_values_round_to_float32(self):
        # 驗證可表示值的捨入與極小值轉零符合 float32 轉換規則。
        X = np.array([[1.0 / 3, -np.finfo(np.float32).max]], dtype=np.float64)
        imfs = np.array([[[np.pi, 1e-300]]])
        with np.errstate(all="raise"):
            P = build_feature_tensor(imfs, X)
        np.testing.assert_array_equal(P[:, :, 0], X.T.astype(np.float32))
        np.testing.assert_array_equal(P[:, :, 1:], imfs.transpose(2, 0, 1).astype(np.float32))


class InputValidationTests(unittest.TestCase):
    # 輸入契約測試把 dtype、shape、有限值與兩參數不一致分開驗證。
    def test_supported_integer_and_floating_dtypes(self):
        # 逐一測試允許的有號整數、無號整數與實浮點型別。
        dtypes = (
            np.int8, np.int16, np.int32, np.int64,
            np.uint8, np.uint16, np.uint32, np.uint64,
            np.float16, np.float32, np.float64, np.longdouble,
        )
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                X = np.arange(1, 9, dtype=dtype).reshape(2, 4)
                imfs = np.arange(24, dtype=dtype).reshape(2, 3, 4)
                assert_output(self, build_adjacency_matrices(X), (4, 2, 2), X)
                P = build_feature_tensor(imfs, X)
                assert_output(self, P, (4, 2, 4), X, imfs)
                np.testing.assert_allclose(P[:, :, 0], X.T, rtol=RTOL, atol=ATOL)
                np.testing.assert_allclose(P[:, :, 1:], imfs.transpose(2, 0, 1), rtol=RTOL, atol=ATOL)

    def test_invalid_X_is_rejected_by_both_functions(self):
        # 兩個前處理函數對錯誤 X 必須給一致且帶參數名稱的 ValueError。
        cases = (
            ([[1, 2]], "ndarray"),
            (None, "ndarray"),
            (np.array(1), "2-dimensional"),
            (np.ones(4), "2-dimensional"),
            (np.ones((1, 2, 4)), "2-dimensional"),
            (np.empty((0, 4)), "station"),
            (np.empty((2, 0)), "time"),
            (np.ones((2, 4), dtype=bool), "dtype"),
            (np.ones((2, 4), dtype=complex), "dtype"),
            (np.full((2, 4), "1"), "dtype"),
            (np.full((2, 4), b"1"), "dtype"),
            (np.ones((2, 4), dtype=object), "dtype"),
            (np.zeros((2, 4), dtype="datetime64[h]"), "dtype"),
            (np.zeros((2, 4), dtype="timedelta64[h]"), "dtype"),
            (np.full((2, 4), np.nan), "finite"),
            (np.full((2, 4), np.inf), "finite"),
            (np.full((2, 4), -np.inf), "finite"),
        )
        imfs = np.ones((2, 3, 4))
        for function in (build_adjacency_matrices, lambda X: build_feature_tensor(imfs, X)):
            for X, reason in cases:
                with self.subTest(function=function, reason=reason, X=repr(X)):
                    with self.assertRaisesRegex(ValueError, f"X.*{reason}"):
                        function(X)

    def test_invalid_IMF_all_is_rejected(self):
        # 檢查錯誤 IMF 維度、dtype 與 NaN/Inf，包含空 IMF 軸的 dtype。
        cases = (
            ([[[1, 2]]], "ndarray"),
            (None, "ndarray"),
            (np.array(1), "3-dimensional"),
            (np.ones((2, 4)), "3-dimensional"),
            (np.ones((1, 2, 3, 4)), "3-dimensional"),
            (np.empty((0, 3, 4)), "station"),
            (np.empty((2, 3, 0)), "time"),
            (np.ones((2, 3, 4), dtype=bool), "dtype"),
            (np.empty((2, 0, 4), dtype=bool), "dtype"),
            (np.ones((2, 3, 4), dtype=complex), "dtype"),
            (np.full((2, 3, 4), "1"), "dtype"),
            (np.full((2, 3, 4), b"1"), "dtype"),
            (np.ones((2, 3, 4), dtype=object), "dtype"),
            (np.full((2, 3, 4), np.nan), "finite"),
            (np.full((2, 3, 4), np.inf), "finite"),
            (np.full((2, 3, 4), -np.inf), "finite"),
        )
        for imfs, reason in cases:
            with self.subTest(reason=reason, IMF_all=repr(imfs)):
                with self.assertRaisesRegex(ValueError, f"IMF_all.*{reason}"):
                    build_feature_tensor(imfs, np.ones((2, 4)))

    def test_station_and_time_mismatch_have_explicit_errors(self):
        # N 或 tau 不一致時，訊息必須指出測站軸或時間軸。
        for shape, reason in (((3, 3, 4), "station"), ((2, 3, 5), "time"), ((2, 0, 5), "time")):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, f"IMF_all and X.*{reason}"):
                    build_feature_tensor(np.ones(shape), np.ones((2, 4)))

    def test_feature_float32_conversion_overflow_names_the_input(self):
        # 輸入本身有限但轉 float32 溢位時，指出是 X 還是 IMF_all。
        too_large = 2.0 * np.finfo(np.float32).max
        for sign in (1, -1):
            for name in ("X", "IMF_all"):
                X, imfs = np.ones((2, 4)), np.ones((2, 3, 4))
                (X if name == "X" else imfs).flat[0] = sign * too_large
                original_X, original_imfs = X.copy(), imfs.copy()
                with self.subTest(name=name, sign=sign), np.errstate(all="raise"):
                    with self.assertRaisesRegex(ValueError, f"{name}.*float32"):
                        build_feature_tensor(imfs, X)
                np.testing.assert_array_equal(X, original_X)
                np.testing.assert_array_equal(imfs, original_imfs)


if __name__ == "__main__":
    unittest.main()
