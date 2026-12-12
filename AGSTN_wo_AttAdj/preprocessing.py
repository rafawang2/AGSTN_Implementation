"""Build AGSTN graphs and features from one historical sample.

單筆資料介面：X 為 (N,tau)，IMF 為 (N,k,tau)，本檔不接受 batch 軸。
除錯時先看輸入驗證，再看建圖縮放／degree，最後核對 P 的特徵排列。

Inputs contain no batch dimension. File loading, causal IMF decomposition,
alignment, scaling and batching belong to the upstream data pipeline.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _validate_array(values: np.ndarray, name: str, ndim: int) -> np.ndarray:
    """共用輸入驗證：測站／時間不可空，但 IMF 中間軸允許 k=0。"""
    if not isinstance(values, np.ndarray):
        raise ValueError(f"{name} must be a NumPy ndarray.")
    values = np.asarray(values)
    if values.ndim != ndim:
        raise ValueError(
            f"{name} must be {ndim}-dimensional; got shape {values.shape}."
        )
    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must have an integer or real floating dtype; "
            f"got {values.dtype}."
        )
    if values.shape[0] == 0:
        raise ValueError(f"{name} must have a non-empty station axis (N > 0).")
    if values.shape[-1] == 0:
        raise ValueError(f"{name} must have a non-empty time axis (tau > 0).")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return values


def build_adjacency_matrices(X: np.ndarray) -> NDArray[np.float32]:
    """Return a static normalized graph at each time step of one sample.

    Parameters
    ----------
    X:
        Finite integer or real floating ndarray of shape ``(N, tau)``, with
        ``N, tau > 0``. Use historical observations in their original units.

    Returns
    -------
    numpy.ndarray
        Shape ``(tau, N, N)``, dtype ``float32``. The output is writable,
        C-contiguous and independent of X. Time slices start with identical
        values and occupy separate memory.

    Raises
    ------
    ValueError
        If X violates the input contract or a numerical conversion/operation
        produces non-finite values.

    Notes
    -----
    Cosines use float64 row scaling to handle very large or small observations.
    Zero rows have no connections to other nodes. Negative similarities are
    clipped to zero, self-loop weights are set to one, and the graph receives
    symmetric degree normalization. Normalized row sums need not equal one.
    """
    X = _validate_array(X, "X", ndim=2)
    _, tau = X.shape

    # 先以 float64 計算 cosine；較寬浮點 dtype 轉換後仍須檢查溢位。
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        values = X.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("X contains non-finite values after float64 conversion.")

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # 先逐列除以最大絕對值才平方，避免極大值溢位或極小值整列下溢。
        scales = np.max(np.abs(values), axis=1, keepdims=True)
        unit_rows = np.zeros(values.shape, dtype=np.float64)
        np.divide(values, scales, out=unit_rows, where=scales != 0)
        norms = np.sqrt(np.sum(unit_rows * unit_rows, axis=1, keepdims=True))
        np.divide(unit_rows, norms, out=unit_rows, where=norms != 0)

        adjacency = unit_rows @ unit_rows.T  # 一次算出所有測站配對的 cosine。
    if not np.isfinite(adjacency).all():
        raise ValueError("X produced non-finite cosine similarities.")

    np.clip(adjacency, -1.0, 1.0, out=adjacency)
    np.maximum(adjacency, 0.0, out=adjacency)
    # 對角線直接設成 1，等價於先移除 cosine 自環，再恰好加入一次 I。
    np.fill_diagonal(adjacency, 1.0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        inverse_sqrt_degrees = 1.0 / np.sqrt(adjacency.sum(axis=1))
        adjacency *= inverse_sqrt_degrees[:, None]
        adjacency *= inverse_sqrt_degrees[None, :]
    if not np.isfinite(adjacency).all():
        raise ValueError("X produced a non-finite normalized adjacency matrix.")

    # 先轉單張圖再複製，省下 tau 份 float64 暫存；repeat 保證各時間片獨立。
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        adjacency = adjacency.astype(np.float32)
    if not np.isfinite(adjacency).all():
        raise ValueError("X produced non-finite adjacency values after float32 conversion.")
    return np.repeat(adjacency[None, :, :], tau, axis=0)


def build_feature_tensor(
    IMF_all: np.ndarray, X: np.ndarray,
) -> NDArray[np.float32]:
    """Combine observations and ordered IMF components for one sample.

    Parameters
    ----------
    IMF_all:
        Finite integer or real floating ndarray of shape ``(N, k, tau)``.
        ``k=0`` is supported. Upstream zero padding is preserved.
    X:
        Finite integer or real floating ndarray of shape ``(N, tau)``, with
        ``N, tau > 0``. Station and time axes must match IMF_all.

    Returns
    -------
    numpy.ndarray
        Writable, C-contiguous float32 array of shape ``(tau, N, k + 1)``
        with independent storage. ``P[t, i, 0] = X[i, t]`` and
        ``P[t, i, m + 1] = IMF_all[i, m, t]`` after float32 conversion.

    Raises
    ------
    ValueError
        If an input violates the contract, station/time sizes differ, or
        float32 conversion produces non-finite values.

    Notes
    -----
    No IMF decomposition, reordering or standardization occurs here. The
    caller must supply causally generated, semantically aligned components.
    """
    X = _validate_array(X, "X", ndim=2)
    IMF_all = _validate_array(IMF_all, "IMF_all", ndim=3)
    if IMF_all.shape[0] != X.shape[0]:
        raise ValueError(
            "IMF_all and X must have the same station count N; "
            f"got {IMF_all.shape[0]} and {X.shape[0]}."
        )
    if IMF_all.shape[2] != X.shape[1]:
        raise ValueError(
            "IMF_all and X must have the same time length tau; "
            f"got {IMF_all.shape[2]} and {X.shape[1]}."
        )

    N, tau = X.shape
    k = IMF_all.shape[1]
    P = np.empty((tau, N, k + 1), dtype=np.float32, order="C")
    # 新配置的 P 依序放原始值、IMF；transpose 只改軸，不排序站序或分量。
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        P[:, :, 0] = X.T
        P[:, :, 1:] = IMF_all.transpose(2, 0, 1)
    if not np.isfinite(P[:, :, 0]).all():
        raise ValueError("X contains non-finite values after float32 conversion.")
    if not np.isfinite(P[:, :, 1:]).all():
        raise ValueError("IMF_all contains non-finite values after float32 conversion.")
    return P
