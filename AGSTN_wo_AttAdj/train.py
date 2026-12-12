"""AGSTN 無 Attention adjustment 消融實驗：CNN 與 LSTM 預測取平均。

使用原始量綱、k=3、依標籤時間切分。

在專案根目錄執行：
    python AGSTN_wo_AttAdj/train.py --measurement pm25 --delta 1
快速檢查資料流：
    python AGSTN_wo_AttAdj/train.py --epochs 1 --debug

不使用 IMF 的對照實驗：
    python AGSTN_wo_AttAdj/train.py --measurement pm25 --delta 1 --no-imf

人工除錯可依序在 load_samples、AGSTNDataset、run_epoch 與 AGSTN.forward
設斷點；--debug 會印出第一個 batch 的形狀並啟用 autograd 異常追蹤。
"""

from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# 同時支援直接執行 train.py 與 python -m AGSTN_wo_AttAdj.train。
# 路徑依程式所在位置決定，因此從其他工作目錄啟動也能找到套件與資料。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AGSTN_wo_AttAdj.dataset import AGSTNDataset, SampleBundle, load_samples, split_by_target_time
from AGSTN_wo_AttAdj.model import AGSTN
from AGSTN_wo_AttAdj.plotting import plot_training_curves
from AGSTN_wo_AttAdj.ranking_metrics import format_ranking_metrics, save_ranking_metrics


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLES_DIR = PACKAGE_DIR.parent / "DataPreprocess/data/air_quality/samples"
MEASUREMENTS = {"pm25": "PM2.5", "so2": "SO2"}


def effective_num_imfs(args: argparse.Namespace) -> int:
    """將「是否使用 IMF」解析成模型實際採用的 IMF 數量。

    ``--num-imfs`` 保留原本選擇 k 的功能；``--no-imf`` 則優先將模型
    的 IMF 特徵數設為 0。這樣 checkpoint 內的 model_kwargs 會直接反映
    真正的輸入維度，而不是只靠訓練時的隱藏旗標推斷。
    """
    return int(args.num_imfs) if getattr(args, "use_imf", True) else 0


def build_parser() -> argparse.ArgumentParser:
    """所有實驗參數集中於 CLI；預設值對應目前已確認的第一版。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement", choices=tuple(MEASUREMENTS), default="pm25")
    parser.add_argument("--delta", type=int, default=1, help="固定預測提前量；現有資料為 1 或 5")
    parser.add_argument("--tau", type=int, default=6)
    parser.add_argument("--num-imfs", "--k", dest="num_imfs", type=int, default=3)
    # --no-imf 是無 IMF 對照組；--num-imfs 仍可在使用 IMF 時選擇 k。
    imf_group = parser.add_mutually_exclusive_group()
    imf_group.add_argument("--use-imf", dest="use_imf", action="store_true", help="使用因果 IMF 特徵（預設）")
    imf_group.add_argument("--no-imf", dest="use_imf", action="store_false", help="停用 IMF，GCN 每個節點只接收 X^t 一個特徵")
    parser.set_defaults(use_imf=True)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--xy-path", type=Path, help="可覆寫自動選取的 X/Y NPZ")
    parser.add_argument("--imf-path", type=Path, help="可覆寫自動選取的因果 IMF NPZ")
    parser.add_argument("--gcn-hidden-dim", type=int)
    parser.add_argument("--lstm-hidden-dim", type=int)
    parser.add_argument("--cnn-kernel-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=0.001)
    parser.add_argument("--lr-step-size", type=int, default=5)
    parser.add_argument("--lr-gamma", type=float, default=0.7)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=0.0, help="驗證 MSE 至少改善多少才更新最佳權重")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0, help="Windows 除錯建議使用 0")
    parser.add_argument("--num-threads", type=int, default=1, help="小型圖預設使用一個 CPU 計算執行緒")
    parser.add_argument("--grad-clip", type=float, help="選用梯度裁切上限；預設不裁切")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "outputs/training")
    parser.add_argument("--debug", action="store_true", help="印出 batch 形狀、追蹤 autograd 異常")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """先檢查參數，再載入資料或建立輸出資料夾。"""
    for name in ("delta", "tau", "cnn_kernel_size", "epochs", "batch_size", "lr_step_size", "patience", "num_threads"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be >= 1.")
    for name in ("gcn_hidden_dim", "lstm_hidden_dim"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise ValueError(f"{name} must be >= 1.")
    if args.tau < args.cnn_kernel_size:
        raise ValueError("tau must be >= cnn_kernel_size.")
    if args.num_imfs < 0 or args.num_workers < 0 or not 0 <= args.seed <= 2**32 - 1:
        raise ValueError("num_imfs/num_workers must be nonnegative; seed must fit uint32.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if not np.isfinite(args.lr_gamma) or not 0 < args.lr_gamma <= 1:
        raise ValueError("lr_gamma must be finite and in (0,1].")
    if not np.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative.")
    if args.grad_clip is not None and (not np.isfinite(args.grad_clip) or args.grad_clip <= 0):
        raise ValueError("grad_clip must be finite and positive.")
    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1 and args.train_ratio + args.val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")


def seed_everything(seed: int) -> None:
    """固定模型初始化、shuffle 與 CUDA 種子，並避免 cuDNN 自動選演算法。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """worker 各自有可重現的 Python/NumPy RNG；必須放頂層才能在 Windows pickle。"""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _jsonable(value):
    """設定中的 Path 轉字串，checkpoint 也只保存 tensor 與基本 Python 型別。"""
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: dict) -> None:
    """禁止輸出 NaN/Inf，讓結果檔可以被一般 JSON 工具讀取。"""
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _split_manifest(data: SampleBundle, splits: dict) -> dict:
    """同時記錄樣本列號與真實目標時間；跨 split 的歷史窗口重疊是允許的。"""
    manifest = {}
    for name, indices in splits.items():
        targets = data.target_indices[indices]
        manifest[name] = {
            "samples": len(indices), "first_target_index": int(targets[0]),
            "last_target_index": int(targets[-1]),
            "first_target_time": str(data.timestamps[targets[0]]),
            "last_target_time": str(data.timestamps[targets[-1]]),
        }
    return manifest


def run_epoch(
    model: AGSTN, loader: DataLoader, device: torch.device, *, phase: str,
    optimizer: torch.optim.Optimizer | None = None, grad_clip: float | None = None,
    debug: bool = False, collect_predictions: bool = False,
) -> dict:
    """optimizer 存在時訓練，否則純評估；以元素數加權避免尾端小 batch 失真。"""
    training = optimizer is not None
    model.train(training)
    squared_error = absolute_error = 0.0
    elements = samples = 0
    station_squared = station_absolute = None
    predictions, targets = [], []
    gradient_norms = []
    for batch_index, batch in enumerate(loader):
        # 第一個適合設斷點的位置：四個張量分別為 X、A_norm、P、Y。
        X, A, P, Y = [tensor.to(device, non_blocking=device.type == "cuda") for tensor in batch]
        if debug and batch_index == 0:
            print(f"[{phase}] X={tuple(X.shape)} A={tuple(A.shape)} P={tuple(P.shape)} Y={tuple(Y.shape)} device={device}", flush=True)
        try:
            # set_detect_anomaly 使用 context manager，離開此 batch 後會還原設定。
            anomaly_context = torch.autograd.set_detect_anomaly(True) if debug and training else contextlib.nullcontext()
            with torch.set_grad_enabled(training), anomaly_context:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                prediction = model(X, A, P)
                if prediction.shape != Y.shape:
                    raise ValueError(f"Prediction {prediction.shape} does not match Y {Y.shape}.")
                loss = nn.functional.mse_loss(prediction, Y)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("MSE is NaN/Inf.")
                if training:
                    loss.backward()
                    if debug:
                        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
                        if missing:
                            raise RuntimeError(f"Missing gradients: {missing}")
                    # 沒指定 grad_clip 時上限為 inf，只檢查梯度有限，不改變梯度。
                    norm = nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip if grad_clip is not None else float("inf"),
                        error_if_nonfinite=True,
                    )
                    gradient_norms.append(float(norm))
                    optimizer.step()
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            raise RuntimeError(f"{phase} batch {batch_index} failed: {exc}") from exc

        # 用 float64 統計誤差；模型與資料仍維持 float32，不改動訓練尺度。
        error = (prediction.detach().double() - Y.detach().double()).squeeze(-1)
        by_station_squared = error.square().sum(dim=0).cpu().numpy()
        by_station_absolute = error.abs().sum(dim=0).cpu().numpy()
        station_squared = by_station_squared if station_squared is None else station_squared + by_station_squared
        station_absolute = by_station_absolute if station_absolute is None else station_absolute + by_station_absolute
        squared_error += float(by_station_squared.sum())
        absolute_error += float(by_station_absolute.sum())
        elements += Y.numel()
        samples += len(Y)
        if collect_predictions:
            predictions.append(prediction.detach().cpu().numpy())
            targets.append(Y.detach().cpu().numpy())
    if elements == 0:
        raise ValueError(f"{phase} DataLoader is empty.")
    metrics = {
        "mse": squared_error / elements, "mae": absolute_error / elements,
        "rmse": float(np.sqrt(squared_error / elements)), "samples": samples,
        "station_mae": (station_absolute / samples).tolist(),
        "station_rmse": np.sqrt(station_squared / samples).tolist(),
        "grad_norm": float(np.mean(gradient_norms)) if gradient_norms else None,
    }
    if collect_predictions:
        metrics["y_pred"] = np.concatenate(predictions)
        metrics["y_true"] = np.concatenate(targets)
    return metrics


def _save_predictions(run_dir: Path, data: SampleBundle, indices: np.ndarray, result: dict) -> None:
    """按測試集目標時間輸出預測；NPZ 保留軸，CSV 每列對應一個測站／目標時間。"""
    target_indices = data.target_indices[indices]
    np.savez_compressed(
        run_dir / "test_predictions.npz", y_pred=result["y_pred"], y_true=result["y_true"],
        sample_indices=indices, input_start_indices=data.input_start_indices[indices],
        target_indices=target_indices, target_timestamps=data.timestamps[target_indices],
        station_ids=data.station_ids, station_names=data.station_names,
        measurement_code=np.asarray(data.measurement_code), delta=np.int32(data.delta),
        tau=np.int32(data.tau), k=np.int32(data.num_imfs),
    )
    with (run_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target_time", "target_index", "sample_index", "station_id", "station_name", "y_true", "y_pred"])
        for row, q in enumerate(indices):
            target = int(target_indices[row])
            for i, station_id in enumerate(data.station_ids):
                writer.writerow([data.timestamps[target], target, int(q), station_id, data.station_names[i],
                                 float(result["y_true"][row, i, 0]), float(result["y_pred"][row, i, 0])])


def run_training(args: argparse.Namespace) -> dict:
    """完整執行一個測項與提前量；test 僅在選好最佳 validation checkpoint 後使用。"""
    validate_arguments(args)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    num_imfs = effective_num_imfs(args)
    xy_path = args.xy_path or args.samples_dir / f"air_quality_tensor_2025_{args.measurement}_tau{args.tau}_delta{args.delta}.npz"
    imf_path = args.imf_path or args.samples_dir / f"imf_samples_{args.measurement}_tau{args.tau}_k{num_imfs}.npz"
    data = load_samples(
        xy_path, imf_path if num_imfs else None, num_imfs=num_imfs,
        expected_measurement=MEASUREMENTS[args.measurement], expected_tau=args.tau, expected_delta=args.delta,
    )
    splits = split_by_target_time(data, args.train_ratio, args.val_ratio)
    manifest = _split_manifest(data, splits)
    print(f"Data: {data.measurement_code}, delta={data.delta}, tau={data.tau}, k={data.num_imfs}; "
          f"IMF={'on' if num_imfs else 'off'}; data standardization: none", flush=True)
    print(f"Device: {device}; precomputing graphs/features for {len(data.X_raw)} samples...", flush=True)
    datasets = {name: AGSTNDataset(data, indices) for name, indices in splits.items()}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        name: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=name == "train", drop_last=False,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
            generator=generator if name == "train" else None,
        ) for name, dataset in datasets.items()
    }
    for name, split in manifest.items():
        print(f"{name}: {split['samples']} samples; targets {split['first_target_time']} -> {split['last_target_time']}", flush=True)
    model_kwargs = {
        "num_nodes": data.X_raw.shape[1], "tau": args.tau, "num_imfs": num_imfs,
        "gcn_hidden_dim": args.gcn_hidden_dim, "lstm_hidden_dim": args.lstm_hidden_dim,
        "cnn_kernel_size": args.cnn_kernel_size,
    }
    model = AGSTN(**model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

    # 每次訓練使用新資料夾，避免覆寫前一次實驗。時間明確採台灣 UTC+8。
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.output_dir.resolve() / f"{args.measurement}_delta{args.delta}_tau{args.tau}_k{num_imfs}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    # 保存解析後的設定，確保 --no-imf 的 checkpoint 能被 evaluate.py 原樣還原。
    saved_arguments = dict(vars(args))
    saved_arguments["num_imfs"] = num_imfs
    saved_arguments["use_imf"] = bool(num_imfs > 0)
    config = _jsonable({
        "model_variant": "AGSTN_wo_AttAdj",
        "arguments": saved_arguments, "model_kwargs": model_kwargs, "data_standardization": "none",
        "scaler": None, "device": str(device), "splits": manifest, "provenance": data.provenance,
        "environment": {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda},
    })
    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "split_manifest.json", manifest)
    np.savez_compressed(
        run_dir / "split_indices.npz", **splits, target_indices=data.target_indices,
        input_start_indices=data.input_start_indices, timestamps=data.timestamps, station_ids=data.station_ids,
    )
    print(f"Output: {run_dir}", flush=True)
    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    history = []
    early_stopped = False  # 與跑滿 epochs 分開記錄，讓曲線標題能說明停止原因。
    fields = ["epoch", "learning_rate", "train_mse", "val_mse", "val_mae", "val_rmse", "grad_norm", "seconds"]
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, loaders["train"], device, phase="train", optimizer=optimizer,
                              grad_clip=args.grad_clip, debug=args.debug)
            val = run_epoch(model, loaders["val"], device, phase="val", debug=args.debug)
            scheduler.step()
            row = {"epoch": epoch, "learning_rate": learning_rate, "train_mse": train["mse"],
                   "val_mse": val["mse"], "val_mae": val["mae"], "val_rmse": val["rmse"],
                   "grad_norm": train["grad_norm"], "seconds": time.perf_counter() - started}
            history.append(row)
            writer.writerow(row)
            stream.flush()  # 即使人工中斷訓練，也能查看已完成的 epoch。
            improved = val["mse"] < best_loss - args.min_delta
            if improved:
                best_loss, best_epoch, stale_epochs = val["mse"], epoch, 0
                checkpoint = {
                    "epoch": epoch, "val_mse": best_loss, "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(), "config": config,
                }
                temporary = run_dir / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(run_dir / "best.pt")
            else:
                stale_epochs += 1
            print(f"Epoch {epoch:03d}/{args.epochs}: train MSE={train['mse']:.6f} val MSE={val['mse']:.6f} "
                  f"val MAE={val['mae']:.6f} lr={learning_rate:.6g}{' [best]' if improved else ''}", flush=True)
            if stale_epochs >= args.patience:
                early_stopped = True
                print(f"Early stopping after {stale_epochs} epochs without validation improvement.", flush=True)
                break

    # 直接使用實際累積的 history，包含最佳 checkpoint 之後等待 patience 的 epochs。
    # best_epoch 沿用存檔時的值，避免 min_delta 造成標記與 best.pt 不一致。
    curve_path = plot_training_curves(
        history, best_epoch, run_dir / "training_curves.png", early_stopped=early_stopped,
        title=f"AGSTN_wo_AttAdj | {data.measurement_code} | delta={data.delta} | tau={data.tau} | k={data.num_imfs}",
    )

    # 人工除錯可在此確認 best_epoch；不能用 test loss 來挑 checkpoint。
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = run_epoch(model, loaders["test"], device, phase="test", debug=args.debug, collect_predictions=True)
    _save_predictions(run_dir, data, splits["test"], test)
    # 排序指標只在最佳權重選定後的 test set 計算，不參與 early stopping。
    ranking = save_ranking_metrics(
        run_dir, test["y_true"], test["y_pred"], sample_indices=splits["test"],
        target_indices=data.target_indices[splits["test"]],
        target_timestamps=data.timestamps[data.target_indices[splits["test"]]], station_ids=data.station_ids,
    )
    metrics = {
        "model_variant": "AGSTN_wo_AttAdj",
        "run_dir": str(run_dir), "best_epoch": best_epoch, "epochs_ran": len(history),
        "stopped_epoch": int(history[-1]["epoch"]), "early_stopped": early_stopped,
        "training_curve": curve_path.name,
        "best_val_mse": best_loss, "test_mse": test["mse"], "test_mae": test["mae"],
        "test_rmse": test["rmse"], "test_samples": test["samples"], "data_standardization": "none",
        **ranking,
        "station_metrics": [{"station_id": str(station_id), "station_name": str(data.station_names[i]),
                             "mae": test["station_mae"][i], "rmse": test["station_rmse"][i]}
                            for i, station_id in enumerate(data.station_ids)],
    }
    _write_json(run_dir / "metrics.json", metrics)
    print(f"Best epoch: {best_epoch}; test MAE={test['mae']:.6f}, RMSE={test['rmse']:.6f}", flush=True)
    print(format_ranking_metrics(metrics), flush=True)
    print(f"Saved checkpoint, curves, history, metrics and test predictions to: {run_dir}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    """CLI 入口；參數錯誤給簡短提示，執行期錯誤保留 traceback 供人工 debug。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    run_training(args)
    return 0


if __name__ == "__main__":
    # Windows 多程序 DataLoader 必須由這個 guard 保護，避免 worker 重跑整個訓練。
    raise SystemExit(main())
