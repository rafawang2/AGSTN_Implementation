"""Train AGCRN on one measurement and one fixed forecast lead.

    python AGCRN/train.py --measurement pm25 --delta 1
    python -m AGCRN.train --measurement so2 --delta 5

X/Y files and chronological splits match AGSTN_custom.  delta=5 predicts one
value five hours after the historical window, with model horizon always 1.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AGCRN.dataset import (
    AGCRNDataset, DEFAULT_SAMPLES_DIR, MEASUREMENTS, ValueScaler,
    load_samples, sha256, split_by_target_time,
)
from AGCRN.experiment import (
    CHECKPOINT_VERSION, build_model, jsonable, run_epoch, save_splits, save_test_results,
    seed_everything, seed_worker, select_device, split_manifest, timestamp, write_json,
)
from AGCRN.plotting import plot_training_curves
from AGCRN.ranking_metrics import format_ranking_metrics


PACKAGE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement", choices=tuple(MEASUREMENTS), default="pm25")
    parser.add_argument("--delta", type=int, choices=(1, 5), default=1, help="Single target 1 or 5 hours ahead")
    parser.add_argument("--tau", type=int, default=6, help="Historical window length; must match the X/Y NPZ")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--xy-path", type=Path, help="Override the automatically selected X/Y NPZ")
    parser.add_argument("--rnn-units", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=10)
    parser.add_argument("--cheb-k", type=int, default=2, help="Graph convolution order (>= 2)")
    parser.add_argument("--normalizer", choices=("std", "none"), default="std", help="Per-station train-only scaling, or raw values")
    parser.add_argument("--loss", choices=("mae", "mse"), default="mae", help="Original-unit loss and validation selection criterion")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=0.003)
    parser.add_argument("--lr-step-size", type=int, default=5)
    parser.add_argument("--lr-gamma", type=float, default=0.7)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=0.0, help="Minimum validation improvement in the selected loss")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "outputs/training")
    parser.add_argument("--debug", action="store_true", help="Print batch shapes and check autograd anomalies")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    for name in ("tau", "rnn_units", "num_layers", "embed_dim", "epochs", "batch_size", "lr_step_size", "patience", "num_threads"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be >= 1.")
    if args.measurement not in MEASUREMENTS or args.delta not in (1, 5):
        raise ValueError("measurement must be pm25/so2 and delta must be 1/5.")
    if args.cheb_k < 2:
        raise ValueError("cheb_k must be >= 2.")
    if args.num_workers < 0 or not 0 <= args.seed <= 2**32 - 1:
        raise ValueError("num_workers must be nonnegative; seed must fit uint32.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if not np.isfinite(args.lr_gamma) or not 0 < args.lr_gamma <= 1:
        raise ValueError("lr_gamma must be finite and in (0,1].")
    if not np.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative.")
    if not np.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("grad_clip must be finite and positive.")
    if not (0 < args.train_ratio < 1 and 0 < args.val_ratio < 1 and args.train_ratio + args.val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")


def run_training(args: argparse.Namespace) -> dict:
    validate_arguments(args)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    device = select_device(args.device)
    xy_path = args.xy_path or args.samples_dir / f"air_quality_tensor_2025_{args.measurement}_tau{args.tau}_delta{args.delta}.npz"
    data = load_samples(
        xy_path, expected_measurement=MEASUREMENTS[args.measurement],
        expected_tau=args.tau, expected_delta=args.delta,
    )
    splits = split_by_target_time(data, args.train_ratio, args.val_ratio)
    manifest = split_manifest(data, splits)
    scaler = ValueScaler.fit(data, splits["train"], args.normalizer)
    datasets = {name: AGCRNDataset(data, indices, scaler) for name, indices in splits.items()}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        name: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=name == "train", drop_last=False,
            num_workers=args.num_workers, pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker,
            generator=generator if name == "train" else None,
        ) for name, dataset in datasets.items()
    }
    model_kwargs = {
        "num_nodes": data.X_raw.shape[1], "input_dim": 1, "output_dim": 1, "horizon": 1,
        "rnn_units": args.rnn_units, "num_layers": args.num_layers,
        "embed_dim": args.embed_dim, "cheb_k": args.cheb_k, "default_graph": True,
    }
    model = build_model(model_kwargs, initialize=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

    run_dir = args.output_dir.resolve() / f"{args.measurement}_delta{args.delta}_tau{args.tau}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=False)
    save_splits(run_dir, data, splits)
    config = jsonable({
        "model": "AGCRN", "checkpoint_version": CHECKPOINT_VERSION,
        "arguments": vars(args), "model_kwargs": model_kwargs, "device": str(device),
        "data_standardization": args.normalizer, "scaler": scaler.state_dict(),
        "loss_units": "original", "selection_metric": f"val_{args.loss}",
        "splits": manifest, "split_sha256": sha256(run_dir / "split_indices.npz"),
        "provenance": data.provenance,
        "environment": {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda},
    })
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "split_manifest.json", manifest)
    print(f"AGCRN: {data.measurement_code}, delta={data.delta}, tau={data.tau}; normalizer={args.normalizer}; device={device}", flush=True)
    for name, split in manifest.items():
        print(f"{name}: {split['samples']} samples; targets {split['first_target_time']} -> {split['last_target_time']}", flush=True)
    print(f"Output: {run_dir}", flush=True)

    best_loss, best_epoch, stale_epochs = float("inf"), 0, 0
    history, early_stopped = [], False
    fields = ["epoch", "learning_rate", "train_loss", "val_loss", "train_mse", "val_mse", "val_mae", "val_rmse", "grad_norm", "seconds"]
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started, learning_rate = time.perf_counter(), optimizer.param_groups[0]["lr"]
            train = run_epoch(model, loaders["train"], device, scaler, phase="train", loss_name=args.loss,
                              optimizer=optimizer, grad_clip=args.grad_clip, debug=args.debug)
            val = run_epoch(model, loaders["val"], device, scaler, phase="val", loss_name=args.loss, debug=args.debug)
            scheduler.step()
            val_loss = val[args.loss]
            row = {
                "epoch": epoch, "learning_rate": learning_rate, "train_loss": train["loss"],
                "val_loss": val_loss, "train_mse": train["mse"], "val_mse": val["mse"],
                "val_mae": val["mae"], "val_rmse": val["rmse"],
                "grad_norm": train["grad_norm"], "seconds": time.perf_counter() - started,
            }
            history.append(row)
            writer.writerow(row)
            stream.flush()
            improved = val_loss < best_loss - args.min_delta
            if improved:
                best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
                checkpoint = {
                    "model": "AGCRN", "checkpoint_version": CHECKPOINT_VERSION,
                    "epoch": epoch, "val_loss": val_loss, "val_mse": val["mse"], "val_mae": val["mae"],
                    "model_kwargs": model_kwargs, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                    "config": config,
                }
                temporary = run_dir / "best.pt.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(run_dir / "best.pt")
            else:
                stale_epochs += 1
            print(f"Epoch {epoch:03d}/{args.epochs}: train {args.loss.upper()}={train['loss']:.6f} "
                  f"val {args.loss.upper()}={val_loss:.6f} val RMSE={val['rmse']:.6f} "
                  f"lr={learning_rate:.6g}{' [best]' if improved else ''}", flush=True)
            if stale_epochs >= args.patience:
                early_stopped = True
                print(f"Early stopping after {stale_epochs} epochs without validation improvement.", flush=True)
                break

    curve = plot_training_curves(
        history, best_epoch, run_dir / "training_curves.png", early_stopped=early_stopped,
        title=f"AGCRN | {data.measurement_code} | delta={data.delta} | tau={data.tau}",
    )
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.inference_mode():
        test = run_epoch(model, loaders["test"], device, scaler, phase="test", loss_name=args.loss,
                         debug=args.debug, collect_predictions=True)
    metrics = {
        "run_dir": str(run_dir), "best_epoch": best_epoch, "epochs_ran": len(history),
        "stopped_epoch": int(history[-1]["epoch"]), "early_stopped": early_stopped,
        "training_curve": curve.name, "selection_metric": config["selection_metric"],
        "best_val_loss": best_loss, "best_val_mse": checkpoint["val_mse"], "best_val_mae": checkpoint["val_mae"],
        "data_standardization": scaler.name,
        **save_test_results(run_dir, data, splits["test"], test),
    }
    write_json(run_dir / "metrics.json", metrics)
    print(f"Best epoch: {best_epoch}; test MAE={test['mae']:.6f}, RMSE={test['rmse']:.6f}", flush=True)
    print(format_ranking_metrics(metrics), flush=True)
    print(f"Saved checkpoint, curves, history, metrics and predictions to: {run_dir}", flush=True)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    run_training(args)
    return 0


if __name__ == "__main__":
    # Required for Windows DataLoader workers.
    raise SystemExit(main())
