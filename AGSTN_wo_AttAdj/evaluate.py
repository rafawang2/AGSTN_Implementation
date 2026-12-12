"""獨立測試已訓練的無 Attention AGSTN；使用原本的 test split，不重新訓練或切分。

使用方式：
    python AGSTN_wo_AttAdj/evaluate.py --run-dir "AGSTN_wo_AttAdj/outputs/training/實驗資料夾"

除錯順序：讀 best.pt → 核對資料來源 → 驗證原本切分 → forward → 匯出誤差與預測。
本版對應原始量綱模型，與 train.py 相同，不另外標準化輸入或標籤。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# 與 train.py 一樣，支援直接執行完整路徑，或 python -m AGSTN_wo_AttAdj.evaluate。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AGSTN_wo_AttAdj.dataset import AGSTNDataset, SampleBundle, _sha256, load_samples
from AGSTN_wo_AttAdj.model import AGSTN
from AGSTN_wo_AttAdj.ranking_metrics import format_ranking_metrics, save_ranking_metrics
from AGSTN_wo_AttAdj.train import (
    DEFAULT_SAMPLES_DIR, MEASUREMENTS, _save_predictions, _write_json,
    run_epoch, seed_everything, seed_worker,
)


def build_parser() -> argparse.ArgumentParser:
    """測項、模型大小與時間切分一律從 checkpoint 還原，CLI 只控制評估環境。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="含 best.pt 與 split_indices.npz 的訓練資料夾")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, help="預設沿用該次訓練的 batch size")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--samples-dir", type=Path, help="搬移資料後，指定目前 X/Y 與 IMF 所在資料夾")
    parser.add_argument("--xy-path", type=Path, help="個別覆寫 X/Y 路徑；內容雜湊仍必須相同")
    parser.add_argument("--imf-path", type=Path, help="個別覆寫 IMF 路徑；內容雜湊仍必須相同")
    parser.add_argument("--output-dir", type=Path, help="輸出根目錄，預設為原訓練資料夾/evaluations")
    parser.add_argument("--debug", action="store_true", help="印出 test 第一個 batch 的 shape")
    return parser


def _data_path(saved_path: str, override: Path | None, samples_dir: Path | None) -> Path:
    """優先使用指定路徑，其次使用原路徑；搬移專案時可由目前 samples 位置找同名檔。"""
    if override is not None:
        return override.resolve()
    # 同時理解 Windows 與 POSIX 路徑中記錄的檔名，方便搬移整個專案。
    filename = saved_path.replace("\\", "/").rsplit("/", 1)[-1]
    if samples_dir is not None:
        return (samples_dir / filename).resolve()
    original = Path(saved_path)
    return original.resolve() if original.is_file() else (DEFAULT_SAMPLES_DIR / filename).resolve()


def load_saved_splits(run_dir: Path, data: SampleBundle, manifest: dict) -> dict[str, np.ndarray]:
    """驗證並使用原始列號，不能依當下比例重新算另一份 test set。"""
    required = {"train", "val", "test", "target_indices", "input_start_indices", "timestamps", "station_ids"}
    with np.load(run_dir / "split_indices.npz", allow_pickle=False) as archive:
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Saved split file is missing fields: {sorted(missing)}")
        saved = {name: archive[name] for name in required}
    for name in ("target_indices", "input_start_indices", "timestamps", "station_ids"):
        if not np.array_equal(saved[name], getattr(data, name)):
            raise ValueError(f"Saved split {name} does not match the current dataset.")
    S = len(data.X_raw)
    splits = {}
    for name in ("train", "val", "test"):
        indices = saved[name]
        if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu":
            raise ValueError(f"Saved {name} indices must be nonempty 1D integers.")
        if (indices < 0).any() or (indices >= S).any() or len(np.unique(indices)) != len(indices):
            raise ValueError(f"Saved {name} indices contain duplicates or out-of-range values.")
        indices = indices.astype(np.int64)
        targets = data.target_indices[indices]
        if (np.diff(targets) <= 0).any():
            raise ValueError(f"Saved {name} indices are not in target-time order.")
        splits[name] = indices
    combined = np.concatenate(list(splits.values()))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Saved train/val/test splits overlap.")
    if len(combined) != S:
        raise ValueError("Saved splits do not cover the original dataset.")
    if not (data.target_indices[splits["train"][-1]] < data.target_indices[splits["val"][0]]
            and data.target_indices[splits["val"][-1]] < data.target_indices[splits["test"][0]]):
        raise ValueError("Saved train/val/test boundaries are not chronological.")
    for name, indices in splits.items():
        targets = data.target_indices[indices]
        actual = {
            "samples": len(indices), "first_target_index": int(targets[0]), "last_target_index": int(targets[-1]),
            "first_target_time": str(data.timestamps[targets[0]]), "last_target_time": str(data.timestamps[targets[-1]]),
        }
        if name not in manifest or any(manifest[name].get(key) != value for key, value in actual.items()):
            raise ValueError(f"Saved {name} split does not match the checkpoint split manifest.")
    return splits


def run_evaluation(args: argparse.Namespace) -> dict:
    """只對 best.pt 做推論；無 optimizer、backward 或權重更新。"""
    if args.num_threads < 1 or args.num_workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        raise ValueError("num_threads/batch_size must be positive and num_workers nonnegative.")
    run_dir = args.run_dir.resolve()
    checkpoint_path = run_dir / "best.pt"
    # 先在 CPU 還原，避免載入時隱式要求原訓練電腦的 GPU。
    # 雜湊與載入使用同一份 bytes，即使另一個程序更新 best.pt，也不會混記版本。
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    required = {"config", "model_kwargs", "model_state_dict", "epoch"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint is missing fields: {sorted(required - set(checkpoint))}")
    config = checkpoint["config"]
    if config.get("data_standardization") != "none" or config.get("scaler") is not None:
        raise ValueError("This evaluator supports data_standardization='none' checkpoints only.")
    model_kwargs = checkpoint["model_kwargs"]
    if model_kwargs != config["model_kwargs"]:
        raise ValueError("Checkpoint model_kwargs do not match its saved training configuration.")
    training_args, provenance = config["arguments"], config["provenance"]
    required_sources = {"xy_path", "xy_sha256"}
    if model_kwargs["num_imfs"]:
        required_sources.update({"imf_path", "imf_sha256"})
    if not required_sources.issubset(provenance):
        raise ValueError("Checkpoint is missing the trained dataset provenance.")
    # 舊 checkpoint 沒有 use_imf 欄位時視為原本的 IMF 模式；新 checkpoint
    # 則以保存的旗標解析有效 k，避免 --no-imf 搭配 --num-imfs 3 時誤判。
    expected_num_imfs = int(training_args["num_imfs"]) if training_args.get("use_imf", True) else 0
    for key in ("tau", "gcn_hidden_dim", "lstm_hidden_dim", "cnn_kernel_size"):
        if model_kwargs[key] != training_args[key]:
            raise ValueError(f"Checkpoint model {key} does not match its training arguments.")
    if model_kwargs["num_imfs"] != expected_num_imfs:
        raise ValueError("Checkpoint model num_imfs does not match its training arguments.")
    xy_path = _data_path(provenance["xy_path"], args.xy_path, args.samples_dir)
    imf_path = None
    if model_kwargs["num_imfs"]:
        imf_path = _data_path(provenance["imf_path"], args.imf_path, args.samples_dir)
    data = load_samples(
        xy_path, imf_path, num_imfs=model_kwargs["num_imfs"],
        expected_measurement=MEASUREMENTS[training_args["measurement"]],
        expected_tau=model_kwargs["tau"], expected_delta=training_args["delta"],
    )
    if data.X_raw.shape[1] != model_kwargs["num_nodes"]:
        raise ValueError("Checkpoint num_nodes does not match the dataset station count.")
    for key in ("xy_sha256", "imf_sha256"):
        if key in provenance and data.provenance.get(key) != provenance[key]:
            raise ValueError(f"Current data {key} does not match the trained checkpoint.")
    splits = load_saved_splits(run_dir, data, config["splits"])
    test_indices = splits["test"]
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(args.num_threads)
    seed_everything(int(training_args["seed"]))
    batch_size = args.batch_size if args.batch_size is not None else int(training_args["batch_size"])
    dataset = AGSTNDataset(data, test_indices)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    model = AGSTN(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    first, last = data.target_indices[test_indices[[0, -1]]]
    print(f"Checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']})", flush=True)
    print(f"Test: {data.measurement_code}, delta={data.delta}, {len(test_indices)} samples; device={device}", flush=True)
    print(f"Targets: {data.timestamps[first]} -> {data.timestamps[last]}", flush=True)
    # 共用 train 的誤差計算與匯出格式；optimizer=None 加 inference_mode 保證純推論。
    with torch.inference_mode():
        result = run_epoch(model, loader, device, phase="test", debug=args.debug, collect_predictions=True)

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output_root = args.output_dir.resolve() if args.output_dir is not None else run_dir / "evaluations"
    output = output_root / f"test_{stamp}_{device.type}"
    output.mkdir(parents=True, exist_ok=False)
    _save_predictions(output, data, test_indices, result)
    # 每個預測時間點比較 N 個測站，不能把所有時間／測站攤平成一個排序。
    ranking = save_ranking_metrics(
        output, result["y_true"], result["y_pred"], sample_indices=test_indices,
        target_indices=data.target_indices[test_indices],
        target_timestamps=data.timestamps[data.target_indices[test_indices]], station_ids=data.station_ids,
    )
    metrics = {
        "model_variant": "AGSTN_wo_AttAdj",
        "source_run_dir": str(run_dir), "evaluation_dir": str(output),
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "best_epoch": int(checkpoint["epoch"]), "measurement_code": data.measurement_code,
        "delta": data.delta, "tau": data.tau, "num_imfs": data.num_imfs,
        "device": str(device), "batch_size": batch_size, "data_standardization": "none",
        "test_samples": result["samples"], "test_first_target_time": str(data.timestamps[first]),
        "test_last_target_time": str(data.timestamps[last]),
        "test_mse": result["mse"], "test_mae": result["mae"], "test_rmse": result["rmse"],
        **ranking,
        "station_metrics": [{"station_id": str(station_id), "station_name": str(data.station_names[i]),
                             "mae": result["station_mae"][i], "rmse": result["station_rmse"][i]}
                            for i, station_id in enumerate(data.station_ids)],
    }
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "evaluation_config.json", {
        "model_variant": "AGSTN_wo_AttAdj",
        "arguments": vars(args), "model_kwargs": model_kwargs, "provenance": data.provenance,
        "split_file": str(run_dir / "split_indices.npz"),
        "split_sha256": _sha256(run_dir / "split_indices.npz"),
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__},
    })
    np.savez_compressed(output / "test_indices.npz", test=test_indices, target_indices=data.target_indices[test_indices])
    print(f"Test MSE={result['mse']:.6f}, MAE={result['mae']:.6f}, RMSE={result['rmse']:.6f}", flush=True)
    print(format_ranking_metrics(metrics), flush=True)
    for row in metrics["station_metrics"]:
        print(f"  {row['station_id']} {row['station_name']}: MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}", flush=True)
    print(f"Saved evaluation to: {output}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    """獨立 CLI 入口；保留執行期 traceback，方便人工定位資料或模型問題。"""
    args = build_parser().parse_args(argv)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    # Windows 多程序 DataLoader 也必須由 main guard 保護。
    raise SystemExit(main())
