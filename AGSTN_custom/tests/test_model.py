# 模型驗收：依序核對數學運算、張量形狀、獨立參數與梯度傳播。
"""Numerical, gradient and interface checks for the unscaled AGSTN baseline."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from AGSTN_custom import build_adjacency_matrices, build_feature_tensor
from AGSTN_custom.model import (
    AGSTN, AttentionAdjust, CNNBranch, GCNBlock, LSTMBranch, MultiGraphGCN,
)


SAMPLE_DIR = Path(__file__).resolve().parents[2] / "DataPreprocess/data/air_quality/samples"


def setUpModule():
    # 暫時縮減 PyTorch 執行緒，讓小型矩陣測試穩定且快速。
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    # 測試結束後還原原本的執行緒設定，避免影響其他模組。
    torch.set_num_threads(_previous_threads)


def make_batch(B=2, N=5, tau=6, k=3):
    # 建立可重現的原始量綱輸入，使用正式 NumPy 函數產生 A/P。
    """Assemble raw-unit tensors using the real single-sample preprocessing."""
    generator = np.random.default_rng(17)
    observations = generator.uniform(0.1, 2.0, (B, N, tau))
    imfs = generator.normal(0.0, 0.2, (B, N, k, tau))
    A = torch.from_numpy(np.stack([build_adjacency_matrices(x) for x in observations]))
    P = torch.from_numpy(np.stack([
        build_feature_tensor(imf, x) for imf, x in zip(imfs, observations)
    ]))
    X = P[..., 0].transpose(1, 2).contiguous()
    return X, A, P


class ModelTests(unittest.TestCase):
    # 模型單元測試涵蓋各層形狀、手算數值、參數獨立性與梯度。
    def setUp(self):
        # 每個模型案例使用相同初始化種子，避免測試順序改變結果。
        torch.manual_seed(123)

    def test_required_intermediate_shapes(self):
        # 使用 N 不等於 tau 的案例，以 hooks 檢查 GCN、CNN、LSTM 中間形狀。
        model = AGSTN(5, 6, 3, gcn_hidden_dim=16, lstm_hidden_dim=8)
        X, A, P = make_batch(k=3)
        captured = {}

        def capture(name):
            # 產生指定名稱的 forward hook，收集可人工核對的中間形狀。
            def hook(module, inputs, output):
                # 只記錄輸出 shape，不修改 forward 的輸入或輸出。
                captured[name] = tuple(output.shape)
            return hook

        def capture_lstm(module, inputs, output):
            # LSTM 回傳 tuple，必須從 sequence 取最後時間步再記錄形狀。
            sequence, _ = output
            captured["lstm_last"] = tuple(sequence[:, -1, :].shape)

        handles = [
            model.cnn_branch.gcn.register_forward_hook(capture("H")),
            model.cnn_branch.conv.register_forward_hook(capture("conv")),
            model.cnn_branch.register_forward_hook(capture("c_hat")),
            model.lstm_branch.lstm.register_forward_hook(capture_lstm),
            model.lstm_branch.register_forward_hook(capture("r_hat")),
        ]
        try:
            prediction = model(X, A, P)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(captured, {
            "H": (2, 5, 6), "conv": (10, 1, 4), "c_hat": (2, 5, 1),
            "lstm_last": (2, 8), "r_hat": (2, 5, 1),
        })
        self.assertEqual(tuple(prediction.shape), (2, 5, 1))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_default_uses_three_imfs_and_node_sized_hidden_layers(self):
        # 確認預設 k=3、特徵數=4，以及兩種 hidden size 都預設為 N。
        model = AGSTN(num_nodes=6, tau=6)
        self.assertEqual(model.num_imfs, 3)
        self.assertEqual(model.cnn_branch.gcn.hidden_dim, 6)
        self.assertEqual(model.lstm_branch.hidden_dim, 6)
        X, A, P = make_batch(N=6)
        self.assertEqual(tuple(P.shape), (2, 6, 6, 4))
        self.assertEqual(tuple(model(X, A, P).shape), (2, 6, 1))

    def test_singleton_axes_zero_imfs_and_kernel_boundary(self):
        # 驗證 B=1、N=1、k=0、tau=q，避免 squeeze 誤刪必要軸。
        cases = ((1, 5, 6, 4, 3), (2, 1, 4, 4, 3), (1, 1, 3, 0, 3), (1, 1, 1, 4, 1))
        for B, N, tau, k, q in cases:
            with self.subTest(B=B, N=N, tau=tau, k=k, q=q):
                model = AGSTN(N, tau, k, cnn_kernel_size=q)
                result = model(*make_batch(B, N, tau, k))
                self.assertEqual(tuple(result.shape), (B, N, 1))
                self.assertTrue(torch.isfinite(result).all())

    def test_gcn_matches_hand_calculation_without_extra_self_loops(self):
        # 以固定權重手算兩層 GCN，確認模型沒有再次加自環或正規化。
        block = GCNBlock(2, 2)
        with torch.no_grad():
            block.linear1.weight.copy_(torch.eye(2))
            block.linear2.weight.copy_(torch.tensor([[2.0, -1.0]]))
        A = torch.tensor([[[0.75, 0.25], [0.25, 0.75]]])
        P = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]])
        expected = torch.tensor([[[2.5625], [4.1875]]])
        torch.testing.assert_close(block(A, P), expected)
        self.assertIsNone(block.linear1.bias)
        self.assertIsNone(block.linear2.bias)
        with torch.no_grad():
            block.linear2.weight.fill_(-1)
        torch.testing.assert_close(block(A, P), torch.zeros_like(expected))

    def test_gcn_time_positions_own_registered_parameters(self):
        # 檢查每個時間位置的參數物件與儲存空間獨立，且出現在 state_dict。
        gcn = MultiGraphGCN(5, 6, 3, hidden_dim=16)
        self.assertIsInstance(gcn.blocks, nn.ModuleList)
        parameters = list(gcn.parameters())
        self.assertEqual(len({id(parameter) for parameter in parameters}), 12)
        self.assertEqual(len({parameter.data_ptr() for parameter in parameters}), 12)
        self.assertEqual(sum(parameter.numel() for parameter in parameters), 6 * 16 * (3 + 2))
        self.assertEqual(len(gcn.state_dict()), 12)
        for j in range(6):
            self.assertIn(f"blocks.{j}.linear1.weight", gcn.state_dict())
            self.assertIn(f"blocks.{j}.linear2.weight", gcn.state_dict())
        with torch.no_grad():
            for j, block in enumerate(gcn.blocks):
                block.linear1.weight.fill_(1)
                block.linear2.weight.fill_(j + 1)
        A = torch.eye(5).expand(2, 6, 5, 5)
        P = torch.ones(2, 6, 5, 4)
        H = gcn(A, P)
        expected = (64 * torch.arange(1, 7, dtype=torch.float32)).expand(2, 5, 6)
        torch.testing.assert_close(H, expected)

    def test_cnn_is_shared_temporal_convolution_and_global_average(self):
        # 手算時間卷積與平均池化，並確認改動另一測站不會造成卷積跨站混合。
        branch = CNNBranch(2, 4, 0, gcn_hidden_dim=1, cnn_kernel_size=2)
        with torch.no_grad():
            for block in branch.gcn.blocks:
                block.linear1.weight.fill_(1)
                block.linear2.weight.fill_(1)
            branch.conv.weight.copy_(torch.tensor([[[1.0, 2.0]]]))
            branch.conv.bias.fill_(0.5)
        A = torch.eye(2).expand(1, 4, 2, 2)
        P = torch.tensor([[[[1.0], [10.0]], [[2.0], [10.0]], [[3.0], [10.0]], [[4.0], [10.0]]]])
        result = branch(A, P)
        torch.testing.assert_close(result, torch.tensor([[[8.5], [30.5]]]))
        changed = P.clone()
        changed[:, :, 1] *= 2
        torch.testing.assert_close(branch(A, changed)[:, 0], result[:, 0])

    def test_attention_matches_hand_calculation_and_preserves_negative_output(self):
        # 手算 sigmoid 門控，確認不是 softmax，且不額外截斷負預測。
        attention = AttentionAdjust(2)
        with torch.no_grad():
            attention.projection.weight.copy_(torch.tensor([[1.0, -1.0]]))
        X = torch.tensor([[[1.0, 1.0], [2.0, 0.0]]])
        ensemble = torch.tensor([[[-2.0], [4.0]]])
        gates = attention.weights(X)
        expected_gates = torch.tensor([[[0.5], [0.88079708]]])
        torch.testing.assert_close(gates, expected_gates)
        self.assertTrue(((gates >= 0) & (gates <= 1)).all())
        self.assertGreater(gates.sum().item(), 1.0)
        torch.testing.assert_close(attention(X, ensemble), expected_gates * ensemble)
        self.assertIsNone(attention.projection.bias)

    def test_ensemble_uses_mean_before_attention(self):
        # 把分支設為常數，確認先取平均再乘上 attention。
        model = AGSTN(2, 4)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.cnn_branch.conv.bias.fill_(2)
            model.lstm_branch.head.bias.fill_(4)
        X, A, P = make_batch(N=2, tau=4)
        torch.testing.assert_close(model(X, A, P), torch.full((2, 2, 1), 1.5))
        with torch.no_grad():
            model.cnn_branch.conv.bias.fill_(-2)
            model.lstm_branch.head.bias.fill_(-4)
        torch.testing.assert_close(model(X, A, P), torch.full((2, 2, 1), -1.5))

    def test_forward_backward_and_optimizer_step_reach_every_parameter(self):
        # 檢查 loss、所有參數梯度與 optimizer step；梯度允許為零但不能是 None/NaN。
        model = AGSTN(5, 6, 3, gcn_hidden_dim=16, lstm_hidden_dim=8)
        X, A, P = make_batch()
        target = 0.5 * X[:, :, -1:] + 0.1
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        optimizer.zero_grad()
        prediction = model(X, A, P)
        self.assertEqual(prediction.shape, target.shape)
        loss = nn.functional.mse_loss(prediction, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertTrue(any(
            not torch.equal(before[name], parameter) for name, parameter in model.named_parameters()
        ))

    def test_tiny_dataset_can_be_overfit_without_data_scaling(self):
        # 以少量未標準化資料反覆訓練，確認模型具備基本擬合能力。
        model = AGSTN(2, 4, gcn_hidden_dim=8, lstm_hidden_dim=8)
        X, A, P = make_batch(B=4, N=2, tau=4)
        target = 0.5 + 0.1 * X[:, :, -1:]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        initial_loss = nn.functional.mse_loss(model(X, A, P), target).item()
        for _ in range(200):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(X, A, P), target)
            loss.backward()
            optimizer.step()
        final_loss = nn.functional.mse_loss(model(X, A, P), target).item()
        self.assertLess(final_loss, initial_loss * 0.01)
        self.assertLess(final_loss, 1e-3)

    def test_lstm_does_not_retain_state_between_calls(self):
        # 在兩次相同輸入間插入另一窗口，確認 LSTM 沒有跨呼叫殘留 state。
        branch = LSTMBranch(3, hidden_dim=8).eval()
        X = torch.randn(2, 3, 6)
        with torch.no_grad():
            first = branch(X)
            branch(torch.randn(1, 3, 6))
            second = branch(X)
        torch.testing.assert_close(first, second)

    def test_noncontiguous_inputs_are_supported_and_unchanged(self):
        # 使用轉置與展開的非連續張量，確認模型不依賴 contiguous 或改寫輸入。
        model = AGSTN(2, 4)
        P = torch.randn(2, 2, 4, 4).permute(0, 3, 1, 2)
        X = P[..., 0].transpose(1, 2)
        A = torch.eye(2).expand(2, 4, 2, 2)
        self.assertFalse(P.is_contiguous())
        self.assertFalse(A.is_contiguous())
        before = [value.clone() for value in (X, A, P)]
        prediction = model(X, A, P)
        self.assertEqual(tuple(prediction.shape), (2, 2, 1))
        for value, original in zip((X, A, P), before):
            torch.testing.assert_close(value, original)

    def test_incomplete_imfs_are_zero_padded_to_three_before_model(self):
        # 模擬測站只有兩個或零個 IMF，先補成 k=3，再檢查模型介面。
        X_raw = np.arange(8, dtype=np.float32).reshape(2, 4)
        # Station 0 has two components; station 1 has none.
        IMF_all = np.zeros((2, 3, 4), dtype=np.float32)
        IMF_all[0, :2] = [[1, 2, 3, 4], [-1, -2, -3, -4]]
        P = torch.from_numpy(build_feature_tensor(IMF_all, X_raw)).unsqueeze(0)
        A = torch.from_numpy(build_adjacency_matrices(X_raw)).unsqueeze(0)
        X = P[..., 0].transpose(1, 2).contiguous()
        self.assertEqual(tuple(P.shape), (1, 4, 2, 4))
        torch.testing.assert_close(P[:, :, 0, 3:], torch.zeros(1, 4, 1))
        torch.testing.assert_close(P[:, :, 1, 1:], torch.zeros(1, 4, 3))
        torch.testing.assert_close(X, torch.from_numpy(X_raw).unsqueeze(0))
        self.assertEqual(tuple(AGSTN(2, 4)(X, A, P).shape), (1, 2, 1))

    def test_state_dict_restores_all_registered_modules(self):
        # 將全部權重載入另一個模型，確認預測可還原，沒有漏註冊模組。
        model = AGSTN(2, 4)
        X, A, P = make_batch(N=2, tau=4)
        prediction = model(X, A, P)
        restored = AGSTN(2, 4)
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(X, A, P), prediction)
        self.assertEqual(len(model.cnn_branch.gcn.blocks), 4)

    def test_double_precision_follows_model_dtype(self):
        # 整個模型與輸入一起轉 double 時，輸出也應使用 float64。
        model = AGSTN(2, 4).double()
        inputs = [value.double() for value in make_batch(N=2, tau=4)]
        prediction = model(*inputs)
        self.assertEqual(prediction.dtype, torch.float64)

    def test_invalid_configuration_is_rejected(self):
        # 逐一拒絕無效的節點數、時間長度、IMF 數、hidden size 與 kernel。
        invalid = (
            ({"num_nodes": 0}, "num_nodes"), ({"num_nodes": True}, "num_nodes"),
            ({"tau": 0}, "tau"), ({"tau": 2}, "tau.*cnn_kernel_size"),
            ({"tau": 3.5}, "tau"), ({"num_imfs": -1}, "num_imfs"),
            ({"num_imfs": True}, "num_imfs"), ({"gcn_hidden_dim": 0}, "hidden_dim"),
            ({"lstm_hidden_dim": 0}, "hidden_dim"), ({"cnn_kernel_size": 0}, "cnn_kernel_size"),
        )
        for overrides, message in invalid:
            settings = {"num_nodes": 2, "tau": 4}
            settings.update(overrides)
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, message):
                    AGSTN(**settings)

    def test_invalid_input_shapes_types_and_finite_values_are_rejected(self):
        # 逐一破壞張量 shape、dtype 或有限值，確認錯誤指出對應參數。
        model = AGSTN(2, 4)
        inputs = make_batch(N=2, tau=4)
        invalid = (
            (0, [[1.0]], "X.*torch.Tensor"),
            (0, torch.ones(2, 4), "X.*shape"),
            (0, torch.ones(2, 3, 4), "X.*shape"),
            (0, torch.empty(0, 2, 4), "X.*non-empty"),
            (0, inputs[0].long(), "X.*floating"),
            (0, inputs[0].to(torch.complex64), "X.*floating"),
            (1, torch.ones(1, 4, 2, 2), "A.*shape"),
            (1, torch.ones(2, 4, 2, 3), "A.*shape"),
            (2, torch.ones(2, 4, 2, 5), "P.*shape"),
            (2, torch.ones(1, 4, 2, 4), "P.*shape"),
            (1, inputs[1].double(), "A.*dtype"),
            (2, inputs[2].double(), "P.*dtype"),
        )
        for index, value, message in invalid:
            changed = list(inputs)
            changed[index] = value
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    model(*changed)
        for index, name in enumerate(("X", "A", "P")):
            for value in (float("nan"), float("inf"), -float("inf")):
                changed = [item.clone() for item in inputs]
                changed[index].reshape(-1)[0] = value
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, f"{name}.*finite"):
                        model(*changed)

    def test_attention_rejects_accidental_broadcasting(self):
        # 錯誤的 ensemble 維度必須報錯，不能靠 broadcasting 產生意外軸。
        attention = AttentionAdjust(4)
        for wrong_shape in ((2, 3), (2, 1, 1), (2, 3, 3), (1, 3, 1)):
            with self.subTest(shape=wrong_shape):
                with self.assertRaisesRegex(ValueError, "X_ens.*shape"):
                    attention(torch.ones(2, 3, 4), torch.ones(wrong_shape))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable.")
    def test_cuda_forward_backward_and_device_validation(self):
        # 檢查 GPU 梯度，並故意把 A 留在 CPU，確認 device 錯配被攔下。
        model = AGSTN(2, 4).cuda()
        inputs = [value.cuda() for value in make_batch(N=2, tau=4)]
        prediction = model(*inputs)
        self.assertEqual(prediction.device.type, "cuda")
        prediction.square().mean().backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        inputs[1] = inputs[1].cpu()
        with self.assertRaisesRegex(ValueError, "A.*device"):
            model(*inputs)


class ExistingSamplesTests(unittest.TestCase):
    # 以本機兩個測項與兩種提前量確認實際檔案可直接接上模型。
    @unittest.skipUnless(SAMPLE_DIR.is_dir(), "Local causal sample files are unavailable.")
    def test_both_measurements_and_leads_with_three_causal_imfs(self):
        # 以正式 k=3 因果快取的首尾窗口測試 PM2.5/SO2 與 delta=1/5。
        """Only per-window causal IMF caches are accepted by this check."""
        for slug in ("pm25", "so2"):
            imf_path = SAMPLE_DIR / f"imf_samples_{slug}_tau6_k3.npz"
            if not imf_path.is_file():
                self.skipTest(f"Missing local fixture: {imf_path.name}")
            with np.load(imf_path, allow_pickle=False) as imf:
                self.assertEqual(imf["imf_source_mode"].item(), "causal_window")
                self.assertEqual(int(imf["decomposition_history_steps"]), int(imf["tau"]))
                self.assertEqual(int(imf["k"]), 3)
                imf_samples = imf["samples"]
                starts = imf["input_start_indices"]
                self.assertEqual(len(np.unique(starts)), len(starts))
                window_for_start = {int(start): j for j, start in enumerate(starts)}
                for delta in (1, 5):
                    with self.subTest(measurement=slug, delta=delta):
                        xy_path = SAMPLE_DIR / f"air_quality_tensor_2025_{slug}_tau6_delta{delta}.npz"
                        with np.load(xy_path, allow_pickle=False) as xy:
                            self.assertEqual(xy["measurement_code"].item(), imf["measurement_code"].item())
                            self.assertEqual(int(xy["tau"]), int(imf["tau"]))
                            self.assertEqual(int(xy["delta"]), delta)
                            np.testing.assert_array_equal(xy["station_ids"], imf["station_ids"])
                            np.testing.assert_array_equal(xy["timestamps"], imf["timestamps"])
                            raw_X, raw_Y = xy["X"], xy["Y"]
                            sample_starts = xy["input_start_indices"]
                            targets = xy["target_indices"]
                            A_batch, P_batch, Y_batch = [], [], []
                            N, tau = raw_X.shape[1:]
                            for q in (0, len(raw_X) - 1):
                                start = int(sample_starts[q])
                                j = window_for_start[start]
                                self.assertEqual(int(imf["input_end_indices"][j]), start + tau - 1)
                                self.assertEqual(int(targets[q]), start + tau + delta - 1)
                                IMF_all = imf_samples[j].copy()
                                self.assertEqual(IMF_all.shape, (N, 3, tau))
                                np.testing.assert_array_equal(IMF_all[~imf["imf_mask"][j]], 0)
                                A_batch.append(build_adjacency_matrices(raw_X[q]))
                                P_batch.append(build_feature_tensor(IMF_all, raw_X[q]))
                                Y_batch.append(raw_Y[q])
                            A = torch.from_numpy(np.stack(A_batch))
                            P = torch.from_numpy(np.stack(P_batch))
                            X = P[..., 0].transpose(1, 2).contiguous()
                            Y = torch.from_numpy(np.stack(Y_batch))
                            np.testing.assert_array_equal(X.numpy(), raw_X[[0, len(raw_X) - 1]])
                            self.assertEqual(tuple(P.shape), (2, tau, N, 4))
                            prediction = AGSTN(N, tau)(X, A, P)
                            self.assertEqual(prediction.shape, Y.shape)
                            self.assertTrue(torch.isfinite(nn.functional.mse_loss(prediction, Y)))


if __name__ == "__main__":
    unittest.main()
