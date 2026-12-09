"""Batch-first PyTorch AGSTN modules for fixed-lead, single-step prediction.

人工除錯資料流：P/A → MultiGraphGCN → CNNBranch，X → LSTMBranch，
兩分支平均後再由 X 計算 attention。所有 forward 都保留 batch 與 node 軸。

The first baseline uses observations and three IMF components in their original
units. IMF selection/zero padding, graph construction and feature assembly take
place before the model; no data scaling, file loading or EEMD occurs here.
"""

from __future__ import annotations

from numbers import Integral

import torch
from torch import Tensor, nn


__all__ = [
    "GCNBlock", "MultiGraphGCN", "CNNBranch", "LSTMBranch",
    "AttentionAdjust", "AGSTN",
]


def _integer(value: int, name: str, minimum: int = 1) -> int:
    """初始化時檢查維度；bool 雖是 Python int 的子類，仍須明確拒絕。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}.")
    return int(value)


def _check_tensor(
    value: Tensor, name: str, shape: tuple[int | None, ...], *, finite: bool = False,
) -> None:
    """檢查張量契約；shape 中的 None 表示該軸可變，錯誤會指出實際形狀。"""
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a torch.Tensor.")
    if value.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(value.shape, shape)
    ):
        raise ValueError(f"{name} must have shape {shape}; got {tuple(value.shape)}.")
    if any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have non-empty batch, node and time/feature axes.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must have a real floating dtype; got {value.dtype}.")
    if finite and not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")


def _check_compatible(value: Tensor, name: str, reference: Tensor, reference_name: str) -> None:
    """提前攔下 CPU/CUDA 或 float32/float64 混用，不在模型內偷偷轉換。"""
    if value.dtype != reference.dtype:
        raise ValueError(
            f"{name} must have the same dtype as {reference_name}; "
            f"got {value.dtype} and {reference.dtype}."
        )
    if value.device != reference.device:
        raise ValueError(
            f"{name} must be on the same device as {reference_name}; "
            f"got {value.device} and {reference.device}."
        )


class GCNBlock(nn.Module):
    """Two bias-free graph convolutions, each followed by ReLU.

    ``forward(A, P)`` maps ``(B,N,N), (B,N,in_features)`` to ``(B,N,1)``.
    A is already self-looped and symmetrically normalized by preprocessing.
    """

    def __init__(self, in_features: int, hidden_dim: int) -> None:
        # 數學 W 的排列為 (in,out)；nn.Linear.weight 實際存成 (out,in)。
        super().__init__()
        self.in_features = _integer(in_features, "in_features")
        self.hidden_dim = _integer(hidden_dim, "hidden_dim")
        self.linear1 = nn.Linear(self.in_features, self.hidden_dim, bias=False)
        self.linear2 = nn.Linear(self.hidden_dim, 1, bias=False)

    def forward(self, A: Tensor, P: Tensor) -> Tensor:
        """單個時間位置：先聚合鄰居，再線性映射與 ReLU，重複兩次。"""
        _check_tensor(P, "P", (None, None, self.in_features))
        B, N, _ = P.shape
        _check_tensor(A, "A", (B, N, N))
        _check_compatible(A, "A", P, "P")
        _check_compatible(P, "P", self.linear1.weight, "GCN parameters")
        hidden = torch.relu(self.linear1(torch.bmm(A, P)))  # (B,N,k+1) → (B,N,F)
        return torch.relu(self.linear2(torch.bmm(A, hidden)))  # (B,N,F) → (B,N,1)


class MultiGraphGCN(nn.Module):
    """Independent GCN parameters per historical position; output ``(B,N,tau)``."""

    def __init__(
        self, num_nodes: int, tau: int, num_imfs: int = 3,
        hidden_dim: int | None = None,
    ) -> None:
        # 每個歷史位置建立新的 GCNBlock；不能用 [block] * tau 共享同一物件。
        super().__init__()
        self.num_nodes = _integer(num_nodes, "num_nodes")
        self.tau = _integer(tau, "tau")
        self.num_imfs = _integer(num_imfs, "num_imfs", minimum=0)
        self.hidden_dim = self.num_nodes if hidden_dim is None else _integer(hidden_dim, "hidden_dim")
        self.blocks = nn.ModuleList([
            GCNBlock(self.num_imfs + 1, self.hidden_dim) for _ in range(self.tau)
        ])

    def forward(self, A: Tensor, P: Tensor) -> Tensor:
        """按時間位置 j 選取 A/P，再依原有時間順序合併為 H。"""
        _check_tensor(P, "P", (None, self.tau, self.num_nodes, self.num_imfs + 1))
        _check_tensor(A, "A", (P.shape[0], self.tau, self.num_nodes, self.num_nodes))
        return torch.cat([  # tau 個 (B,N,1) 沿最後一軸串接成 (B,N,tau)。
            block(A[:, j], P[:, j]) for j, block in enumerate(self.blocks)
        ], dim=-1)


class CNNBranch(nn.Module):
    """GCN embeddings followed by a shared temporal Conv1d and global mean."""

    def __init__(
        self, num_nodes: int, tau: int, num_imfs: int = 3,
        gcn_hidden_dim: int | None = None, cnn_kernel_size: int = 3,
    ) -> None:
        # 只沿時間卷積；所有測站共用一組 (1,1,q) kernel，不沿站序滑動。
        super().__init__()
        self.tau = _integer(tau, "tau")
        self.cnn_kernel_size = _integer(cnn_kernel_size, "cnn_kernel_size")
        if self.tau < self.cnn_kernel_size:
            raise ValueError(
                f"tau must be >= cnn_kernel_size; got {self.tau} < {self.cnn_kernel_size}."
            )
        self.gcn = MultiGraphGCN(num_nodes, self.tau, num_imfs, gcn_hidden_dim)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.cnn_kernel_size, bias=True)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, A: Tensor, P: Tensor) -> Tensor:
        """可在 H、convolved 設斷點，檢查 GCN → CNN 的軸順序。"""
        H = self.gcn(A, P)
        B, N, _ = H.shape
        convolved = self.conv(H.reshape(B * N, 1, self.tau))  # (B*N,1,tau-q+1)
        return self.pool(convolved).reshape(B, N, 1)  # 全域平均時間軸，保留每站一個值。


class LSTMBranch(nn.Module):
    """One multivariate LSTM over all nodes; each call starts from zero state."""

    def __init__(self, num_nodes: int, hidden_dim: int | None = None) -> None:
        # 一個 multivariate LSTM 同時接收 N 個測站，非每站各建一個 LSTM。
        super().__init__()
        self.num_nodes = _integer(num_nodes, "num_nodes")
        self.hidden_dim = self.num_nodes if hidden_dim is None else _integer(hidden_dim, "hidden_dim")
        self.lstm = nn.LSTM(
            input_size=self.num_nodes, hidden_size=self.hidden_dim,
            num_layers=1, batch_first=True, bidirectional=False,
        )
        self.head = nn.Linear(self.hidden_dim, self.num_nodes)

    def forward(self, X: Tensor) -> Tensor:
        """時間成為中間軸；每次呼叫省略初始 state，讓窗口各自從零開始。"""
        _check_tensor(X, "X", (None, self.num_nodes, None))
        _check_compatible(X, "X", self.lstm.weight_ih_l0, "LSTM parameters")
        output, _ = self.lstm(X.transpose(1, 2))  # (B,N,tau) → (B,tau,N) → (B,tau,D_r)
        return self.head(output[:, -1, :]).unsqueeze(-1)  # 最後時間步 → (B,N,1)


class AttentionAdjust(nn.Module):
    """Shared temporal Linear + sigmoid gate, without node-axis softmax."""

    def __init__(self, tau: int) -> None:
        # 一組時間權重供所有測站共用；不使用 bias 或測站軸 softmax。
        super().__init__()
        self.tau = _integer(tau, "tau")
        self.projection = nn.Linear(self.tau, 1, bias=False)

    def weights(self, X: Tensor) -> Tensor:
        """回傳每站門控 (B,N,1)；數值在 [0,1]，站與站的和不必為 1。"""
        _check_tensor(X, "X", (None, None, self.tau))
        _check_compatible(X, "X", self.projection.weight, "attention parameters")
        return torch.sigmoid(self.projection(X))

    def forward(self, X: Tensor, X_ens: Tensor) -> Tensor:
        """明確要求 ensemble 與 gate 同形狀，避免廣播成 (B,N,N)。"""
        attention = self.weights(X)
        _check_tensor(X_ens, "X_ens", (X.shape[0], X.shape[1], 1))
        _check_compatible(X_ens, "X_ens", X, "X")
        return attention * X_ens


class AGSTN(nn.Module):
    """CNN/LSTM ensemble with a shared temporal attention adjustment.

    Parameters
    ----------
    num_nodes, tau:
        Fixed station count and historical window length. ``tau`` must be at
        least ``cnn_kernel_size``.
    num_imfs:
        Fixed IMF feature count, default 3. Keep the first components in their
        existing order; missing components must be zero-padded upstream.
        ``num_imfs=0`` is also supported.
    gcn_hidden_dim, lstm_hidden_dim:
        Hidden sizes, defaulting independently to ``num_nodes``.
    cnn_kernel_size:
        Shared temporal convolution size, default 3.

    Inputs
    ------
    X: (B,N,tau), A: (B,tau,N,N), P: (B,tau,N,num_imfs+1).
        Finite floating tensors on the same device and dtype as the model.
        The default dtype is float32. A is the precomputed normalized graph;
        P contains observations first, then IMF features. The caller must keep
        X identical to ``P[..., 0].transpose(1, 2)``. The first baseline uses
        original units; this module never fits or applies a data scaler.

    Output
    ------
    X_hat: (B,N,1).
        One value at the dataset's fixed lead delta, preserving batch/node
        axes even when B or N is 1. Y is used only by the external loss.
    """

    def __init__(
        self, num_nodes: int, tau: int, num_imfs: int = 3,
        gcn_hidden_dim: int | None = None, lstm_hidden_dim: int | None = None,
        cnn_kernel_size: int = 3,
    ) -> None:
        # 模型僅接收已備妥的張量；檔案讀取與資料尺度交由 Dataset/訓練入口。
        super().__init__()
        self.num_nodes = _integer(num_nodes, "num_nodes")
        self.tau = _integer(tau, "tau")
        self.num_imfs = _integer(num_imfs, "num_imfs", minimum=0)
        self.cnn_branch = CNNBranch(
            self.num_nodes, self.tau, self.num_imfs, gcn_hidden_dim, cnn_kernel_size,
        )
        self.lstm_branch = LSTMBranch(self.num_nodes, lstm_hidden_dim)
        self.attention_adjust = AttentionAdjust(self.tau)

    def forward(self, X: Tensor, A: Tensor, P: Tensor) -> Tensor:
        """整體模型斷點入口；先驗證資料，再算兩分支與 attention。Y 不參與此處。"""
        _check_tensor(X, "X", (None, self.num_nodes, self.tau), finite=True)
        B = X.shape[0]
        _check_tensor(A, "A", (B, self.tau, self.num_nodes, self.num_nodes), finite=True)
        _check_tensor(P, "P", (B, self.tau, self.num_nodes, self.num_imfs + 1), finite=True)
        _check_compatible(A, "A", X, "X")
        _check_compatible(P, "P", X, "X")
        c_hat = self.cnn_branch(A, P)
        r_hat = self.lstm_branch(X)
        X_ens = (c_hat + r_hat) / 2  # 規格要求取平均；兩個預測分支必須使用相同尺度。
        X_hat = self.attention_adjust(X, X_ens)
        _check_tensor(X_hat, "X_hat", (B, self.num_nodes, 1), finite=True)
        return X_hat
