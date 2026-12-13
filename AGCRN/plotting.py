"""繪製實際完成的訓練曲線，標示最佳 checkpoint 與停止 epoch。

補畫既有訓練結果：
    python -m AGCRN.plotting --run-dir "AGCRN/outputs/training/實驗資料夾"

使用非互動式 FigureCanvasAgg，只寫入圖檔，不彈出視窗或改動全域 backend。
"""

from __future__ import annotations

# Adapted from AGSTN_custom.plotting for the AGCRN experiment format.

import argparse
from collections.abc import Iterable, Mapping
import csv
import json
from numbers import Integral
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np


def _history_arrays(history) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """支援記憶體中的 epoch dict，或直接讀取 history.csv。"""
    if isinstance(history, (str, Path)):
        with Path(history).open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = list(history)
    if not rows:
        raise ValueError("history must contain at least one completed epoch.")
    try:
        values = np.array([[row[key] for key in ("epoch", "train_mse", "val_mse")] for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("history requires numeric epoch, train_mse and val_mse fields.") from exc
    if not np.isfinite(values).all():
        raise ValueError("history must contain only finite epochs and losses.")
    epochs, train, val = values.T
    if (epochs < 1).any() or (epochs != np.floor(epochs)).any() or (np.diff(epochs) <= 0).any():
        raise ValueError("history epochs must be positive, strictly increasing integers.")
    if (train < 0).any() or (val < 0).any():
        raise ValueError("history MSE values must be nonnegative.")
    return epochs.astype(np.int64), train, val


def plot_training_curves(
    history: Iterable[Mapping] | str | Path, best_epoch: int, output_path: str | Path,
    *, early_stopped: bool = False, title: str = "AGCRN training curves",
) -> Path:
    """畫 train/validation MSE，到最後一筆已完成的 epoch 為止。

    best_epoch 必須傳入實際 best.pt 的 epoch；不可直接以 val 的 argmin 取代，
    因為 min_delta 可能讓最低曲線點與真正保存的 checkpoint 不同。
    回傳圖檔路徑；預設由訓練入口保存為 training_curves.png。
    """
    epochs, train, val = _history_arrays(history)
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, Integral):
        raise ValueError("best_epoch must be an integer present in history.")
    best_positions = np.flatnonzero(epochs == best_epoch)
    if len(best_positions) != 1:
        raise ValueError("best_epoch must identify one completed epoch in history.")
    best_index = int(best_positions[0])
    stopped_epoch = int(epochs[-1])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 不使用 pyplot 的全域 Figure registry，訓練結束或在無 GUI 的環境也能畫圖。
    figure = Figure(figsize=(10, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    axis.plot(epochs, train, color="#2563eb", linewidth=1.8, label="Train MSE")
    axis.plot(epochs, val, color="#e88916", linewidth=1.8, label="Validation MSE")
    end_label = "Early stop" if early_stopped else "Training end"
    axis.axvline(stopped_epoch, color="#64748b", linestyle=":", linewidth=1.3,
                 label=f"{end_label}: epoch {stopped_epoch}")
    axis.axvline(best_epoch, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.7)
    axis.scatter([best_epoch], [val[best_index]], color="#dc2626", edgecolors="white",
                 marker="*", s=180, linewidths=0.7, zorder=5,
                 label=f"Best checkpoint: epoch {best_epoch}")
    axis.annotate(
        f"Best checkpoint\nEpoch {best_epoch} | val MSE = {val[best_index]:.6g}",
        xy=(best_epoch, val[best_index]), xycoords="data",
        xytext=(0.58, 0.52), textcoords="axes fraction", fontsize=10, color="#b91c1c",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#fecaca", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "linewidth": 1.0},
    )
    # 僅留半個 epoch 的視覺邊距，絕不延伸到 args.epochs 的未完成區段。
    axis.set_xlim(float(epochs[0]) - 0.5, stopped_epoch + 0.5)
    axis.set_ylim(bottom=0)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean squared error (MSE)")
    axis.set_title(f"{title}\n{end_label} at epoch {stopped_epoch}")
    axis.grid(alpha=0.22)
    axis.legend(loc="upper right", fontsize=9)
    figure.savefig(output_path, dpi=200, facecolor="white")
    return output_path


def plot_run_directory(run_dir: str | Path) -> Path:
    """從既有 history/config/metrics 補畫，不需重新訓練或讀取測試集。"""
    run_dir = Path(run_dir).resolve()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    arguments = config["arguments"]
    epochs, _, _ = _history_arrays(run_dir / "history.csv")
    # 舊版 metrics 沒記錄 early_stopped，依實際長度與原定最大 epoch 判斷。
    early_stopped = metrics.get("early_stopped", int(epochs[-1]) < int(arguments["epochs"]))
    title = f"AGCRN | {arguments['measurement']} | delta={arguments['delta']} | tau={arguments['tau']}"
    return plot_training_curves(
        run_dir / "history.csv", int(metrics["best_epoch"]), run_dir / "training_curves.png",
        early_stopped=bool(early_stopped), title=title,
    )


def main(argv: list[str] | None = None) -> int:
    """提供既有訓練資料夾補畫曲線的簡單 CLI。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(f"Saved training curves: {plot_run_directory(args.run_dir)}")
    return 0


if __name__ == "__main__":
    main()
