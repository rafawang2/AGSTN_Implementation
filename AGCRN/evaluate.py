"""Evaluate the saved AGCRN best.pt and original test split.

    python AGCRN/evaluate.py --run-dir "AGCRN/outputs/training/<run>"

Measurement, delta, architecture and normalization come from best.pt.  Results
are written into a new evaluations/test_<timestamp>_<device>/ subdirectory.
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AGCRN.dataset import AGCRNDataset, DEFAULT_SAMPLES_DIR, MEASUREMENTS, ValueScaler, load_samples
from AGCRN.experiment import (
    CHECKPOINT_VERSION, build_model, load_saved_splits, run_epoch, save_test_results,
    seed_everything, seed_worker, select_device, timestamp, write_json,
)
from AGCRN.ranking_metrics import format_ranking_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder containing best.pt and split_indices.npz")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--batch-size", type=int, help="Defaults to the training batch size")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--samples-dir", type=Path, help="Current samples folder if the dataset was relocated")
    parser.add_argument("--xy-path", type=Path, help="Override the X/Y file path; its hash must still match")
    parser.add_argument("--output-dir", type=Path, help="Defaults to <run-dir>/evaluations")
    parser.add_argument("--debug", action="store_true", help="Print the first test batch shape")
    return parser


def _data_path(saved_path: str, override: Path | None, samples_dir: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    filename = saved_path.replace("\\", "/").rsplit("/", 1)[-1]
    if samples_dir is not None:
        return (samples_dir / filename).resolve()
    original = Path(saved_path)
    return original.resolve() if original.is_file() else (DEFAULT_SAMPLES_DIR / filename).resolve()


def run_evaluation(args: argparse.Namespace) -> dict:
    if args.num_threads < 1 or args.num_workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        raise ValueError("num_threads/batch_size must be positive and num_workers nonnegative.")
    run_dir = args.run_dir.resolve()
    checkpoint_path = run_dir / "best.pt"
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    required = {"model", "checkpoint_version", "model_kwargs", "model_state_dict", "config", "epoch"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("Expected an AGCRN train.py best.pt with model settings and data provenance.")
    if checkpoint["model"] != "AGCRN" or checkpoint["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported AGCRN checkpoint model/version.")
    config, model_kwargs = checkpoint["config"], checkpoint["model_kwargs"]
    if config.get("model") != "AGCRN" or config.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Checkpoint configuration has an inconsistent model/version.")
    if model_kwargs != config.get("model_kwargs"):
        raise ValueError("Checkpoint model_kwargs do not match the saved training configuration.")
    training_args, provenance = config["arguments"], config["provenance"]
    if not {"xy_path", "xy_sha256"}.issubset(provenance):
        raise ValueError("Checkpoint is missing trained dataset provenance.")
    for name in ("rnn_units", "num_layers", "embed_dim", "cheb_k"):
        if model_kwargs[name] != training_args[name]:
            raise ValueError(f"Checkpoint model {name} does not match its training arguments.")
    if any(model_kwargs.get(name) != 1 for name in ("input_dim", "output_dim", "horizon")):
        raise ValueError("This evaluator requires a single-target, single-feature AGCRN checkpoint.")
    scaler = ValueScaler.from_state_dict(config["scaler"], model_kwargs["num_nodes"])
    if scaler.name != config.get("data_standardization") or scaler.name != training_args["normalizer"]:
        raise ValueError("Checkpoint scaler does not match the configured normalization.")
    xy_path = _data_path(provenance["xy_path"], args.xy_path, args.samples_dir)
    data = load_samples(
        xy_path, expected_measurement=MEASUREMENTS[training_args["measurement"]],
        expected_tau=training_args["tau"], expected_delta=training_args["delta"],
    )
    if data.provenance["xy_sha256"] != provenance["xy_sha256"]:
        raise ValueError("Current data xy_sha256 does not match the trained checkpoint.")
    if data.X_raw.shape[1] != model_kwargs["num_nodes"]:
        raise ValueError("Checkpoint num_nodes does not match the dataset station count.")
    splits = load_saved_splits(run_dir, data, config["splits"], config["split_sha256"])
    indices = splits["test"]
    torch.set_num_threads(args.num_threads)
    seed_everything(training_args["seed"])
    device = select_device(args.device)
    batch_size = args.batch_size if args.batch_size is not None else training_args["batch_size"]
    loader = DataLoader(
        AGCRNDataset(data, indices, scaler), batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
    )
    model = build_model(model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']})", flush=True)
    print(f"Test: {data.measurement_code}, delta={data.delta}, {len(indices)} samples; device={device}", flush=True)
    with torch.inference_mode():
        result = run_epoch(model, loader, device, scaler, phase="test", loss_name=training_args["loss"],
                           debug=args.debug, collect_predictions=True)

    output_root = args.output_dir.resolve() if args.output_dir is not None else run_dir / "evaluations"
    output = output_root / f"test_{timestamp()}_{device.type}"
    output.mkdir(parents=True, exist_ok=False)
    metrics = {
        "source_run_dir": str(run_dir), "evaluation_dir": str(output),
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "best_epoch": int(checkpoint["epoch"]), "device": str(device), "batch_size": batch_size,
        "data_standardization": scaler.name, **save_test_results(output, data, indices, result),
    }
    write_json(output / "metrics.json", metrics)
    write_json(output / "evaluation_config.json", {
        "arguments": vars(args), "model_kwargs": model_kwargs, "provenance": data.provenance,
        "scaler": scaler.state_dict(), "split_file": str(run_dir / "split_indices.npz"),
        "split_sha256": config["split_sha256"],
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__},
    })
    np.savez_compressed(output / "test_indices.npz", test=indices, target_indices=data.target_indices[indices])
    print(f"Test MSE={result['mse']:.6f}, MAE={result['mae']:.6f}, RMSE={result['rmse']:.6f}", flush=True)
    print(format_ranking_metrics(metrics), flush=True)
    for row in metrics["station_metrics"]:
        print(f"  {row['station_id']} {row['station_name']}: MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}", flush=True)
    print(f"Saved evaluation to: {output}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    run_evaluation(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
