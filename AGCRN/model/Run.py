"""Train or evaluate AGCRN from a dataset/configuration file.

Examples (run from the repository root):

    python AGCRN/model/Run.py
    python AGCRN/model/Run.py --dataset AIR_QUALITY_SO2 \
        --config AGCRN/model/AIR_QUALITY_SO2_AGCRN.conf

For an arbitrary dataset, pass ``--data_path`` and optionally ``--data_key``
and ``--data_axis``.  The loader converts the data to
``(time, node, feature)`` before creating windows.
"""

from __future__ import annotations

import argparse
import configparser
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn


MODEL_DIR = Path(__file__).resolve().parent
AGCRN_DIR = MODEL_DIR.parent
if str(AGCRN_DIR) not in sys.path:
    sys.path.insert(0, str(AGCRN_DIR))

from lib.TrainInits import init_seed, print_model_parameters
from lib.dataloader import get_dataloader
from lib.metrics import MAE_torch
from model.AGCRN import AGCRN as Network
from model.BasicTrainer import Trainer


MODEL = "AGCRN"
DEFAULT_DATASET = "AIR_QUALITY_PM25"
DEFAULT_DEVICE = "cuda:0"


def _str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected a boolean value, got {!r}".format(value))


def _config_path(dataset: str, requested: str | None) -> Path:
    if requested:
        candidate = Path(requested).expanduser()
        if not candidate.is_absolute():
            candidate_candidates = (Path.cwd() / candidate, MODEL_DIR / candidate)
            candidate = next((path for path in candidate_candidates if path.exists()), candidate_candidates[0])
    else:
        candidate = MODEL_DIR / "{}_{}.conf".format(dataset, MODEL)
    if not candidate.exists():
        raise FileNotFoundError(
            "Configuration file was not found: {}. Pass --config or create {}.".format(
                candidate, MODEL_DIR / "{}_{}.conf".format(dataset, MODEL)
            )
        )
    return candidate.resolve()


def _read_config() -> tuple[configparser.ConfigParser, Path, str]:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--dataset", default=DEFAULT_DATASET)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args()
    dataset = str(pre_args.dataset)
    config_file = _config_path(dataset, pre_args.config)
    config = configparser.ConfigParser()
    if not config.read(config_file, encoding="utf-8"):
        raise OSError("Unable to read configuration file: {}".format(config_file))
    return config, config_file, dataset


def _get(config, section: str, option: str, fallback, cast=None):
    value = config[section].get(option, fallback) if config.has_section(section) else fallback
    if cast is None:
        return value
    if cast is bool:
        return _str2bool(value)
    if value is None:
        return None
    return cast(value)


def _select_device(requested: str) -> torch.device:
    requested = str(requested).strip().lower()
    if requested in {"auto", "cuda"}:
        requested = DEFAULT_DEVICE
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            print("CUDA is unavailable; falling back to CPU.")
            return torch.device("cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                "Requested {} but only {} CUDA device(s) are available.".format(
                    device, torch.cuda.device_count()
                )
            )
        torch.cuda.set_device(device)
    return device


def masked_mae_loss(scaler, mask_value):
    """MAE loss that optionally evaluates in the original data units."""

    def loss(preds, labels):
        if scaler is not None:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        return MAE_torch(pred=preds, true=labels, mask_value=mask_value)

    return loss


config, config_file, config_dataset = _read_config()

parser = argparse.ArgumentParser(description="Train or evaluate AGCRN")
parser.add_argument("--config", default=str(config_file), type=str)
parser.add_argument("--dataset", default=config_dataset, type=str)
parser.add_argument("--model", default=MODEL, type=str)
parser.add_argument("--mode", default="train", choices=("train", "test"), type=str.lower)
parser.add_argument("--device", default=DEFAULT_DEVICE, type=str, help="cuda:0, cpu or auto")
parser.add_argument("--debug", default=False, type=_str2bool)
parser.add_argument("--cuda", default=True, type=_str2bool, help="kept for compatibility")

# data
explicit_data_path = any(
    argument == "--data_path" or argument.startswith("--data_path=")
    for argument in sys.argv[1:]
)
explicit_data_key = any(
    argument == "--data_key" or argument.startswith("--data_key=")
    for argument in sys.argv[1:]
)
explicit_data_axis = any(
    argument == "--data_axis" or argument.startswith("--data_axis=")
    for argument in sys.argv[1:]
)
default_data_key = _get(config, "data", "data_key", None) if not explicit_data_path or explicit_data_key else None
default_data_axis = _get(config, "data", "data_axis", None) if not explicit_data_path or explicit_data_axis else None
parser.add_argument("--data_path", default=_get(config, "data", "data_path", None), type=str)
parser.add_argument("--data_key", default=default_data_key, type=str)
parser.add_argument("--data_axis", default=default_data_axis, type=str)
parser.add_argument("--data_base_dir", default=str(config_file.parent), type=str)
parser.add_argument("--val_ratio", default=_get(config, "data", "val_ratio", 0.2, float), type=float)
parser.add_argument("--test_ratio", default=_get(config, "data", "test_ratio", 0.2, float), type=float)
parser.add_argument("--lag", default=_get(config, "data", "lag", 12, int), type=int)
parser.add_argument("--horizon", default=_get(config, "data", "horizon", 12, int), type=int)
parser.add_argument("--target_offset", default=_get(config, "data", "target_offset", None, int), type=int)
default_num_nodes = 0 if explicit_data_path else _get(config, "data", "num_nodes", 0, int)
parser.add_argument("--num_nodes", default=default_num_nodes, type=int)
parser.add_argument("--tod", default=_get(config, "data", "tod", False, bool), type=_str2bool)
parser.add_argument("--normalizer", default=_get(config, "data", "normalizer", "std"), type=str)
parser.add_argument("--column_wise", default=_get(config, "data", "column_wise", False, bool), type=_str2bool)
parser.add_argument("--default_graph", default=_get(config, "data", "default_graph", True, bool), type=_str2bool)
parser.add_argument("--single", default=_get(config, "data", "single", False, bool), type=_str2bool)

# model
parser.add_argument("--input_dim", default=_get(config, "model", "input_dim", 1, int), type=int)
parser.add_argument("--output_dim", default=_get(config, "model", "output_dim", 1, int), type=int)
parser.add_argument("--embed_dim", default=_get(config, "model", "embed_dim", 10, int), type=int)
parser.add_argument("--rnn_units", default=_get(config, "model", "rnn_units", 64, int), type=int)
parser.add_argument("--num_layers", default=_get(config, "model", "num_layers", 2, int), type=int)
parser.add_argument("--cheb_k", default=_get(config, "model", "cheb_order", 2, int), type=int)

# train
parser.add_argument("--loss_func", default=_get(config, "train", "loss_func", "mae"), type=str)
parser.add_argument("--seed", default=_get(config, "train", "seed", 10, int), type=int)
parser.add_argument("--batch_size", default=_get(config, "train", "batch_size", 64, int), type=int)
parser.add_argument("--epochs", default=_get(config, "train", "epochs", 100, int), type=int)
parser.add_argument("--lr_init", default=_get(config, "train", "lr_init", 0.003, float), type=float)
parser.add_argument("--lr_decay", default=_get(config, "train", "lr_decay", False, bool), type=_str2bool)
parser.add_argument("--lr_decay_rate", default=_get(config, "train", "lr_decay_rate", 0.3, float), type=float)
parser.add_argument("--lr_decay_step", default=_get(config, "train", "lr_decay_step", "5,20,40,70"), type=str)
parser.add_argument("--early_stop", default=_get(config, "train", "early_stop", True, bool), type=_str2bool)
parser.add_argument("--early_stop_patience", default=_get(config, "train", "early_stop_patience", 15, int), type=int)
parser.add_argument("--grad_norm", default=_get(config, "train", "grad_norm", False, bool), type=_str2bool)
parser.add_argument("--max_grad_norm", default=_get(config, "train", "max_grad_norm", 5, float), type=float)
parser.add_argument("--teacher_forcing", default=False, type=_str2bool)
parser.add_argument("--tf_decay_steps", default=2000, type=int)
parser.add_argument("--real_value", default=_get(config, "train", "real_value", False, bool), type=_str2bool)

# test/log
parser.add_argument("--mae_thresh", default=_get(config, "test", "mae_thresh", None), type=lambda value: None if str(value).lower() == "none" else float(value))
parser.add_argument("--mape_thresh", default=_get(config, "test", "mape_thresh", 0.0, float), type=float)
parser.add_argument("--checkpoint", default=None, type=str)
parser.add_argument("--log_dir", default=None, type=str)
parser.add_argument("--log_step", default=_get(config, "log", "log_step", 20, int), type=int)
parser.add_argument("--plot", default=_get(config, "log", "plot", False, bool), type=_str2bool)
args = parser.parse_args()

if args.target_offset is None:
    args.target_offset = args.horizon
if args.single and args.target_offset < 1:
    raise ValueError("target_offset must be positive.")
if args.single and args.horizon != 1:
    raise ValueError("single-target mode requires --horizon 1; use --target_offset for the forecast lead.")

init_seed(args.seed)
args.device = str(_select_device(args.device))

# Load first so a custom dataset can be validated before the model is built.
train_loader, val_loader, test_loader, scaler = get_dataloader(
    args,
    normalizer=args.normalizer,
    tod=args.tod,
    dow=False,
    weather=False,
    single=args.single,
)
args.num_nodes = int(train_loader.dataset.tensors[0].shape[2])

model = Network(args).to(args.device)
for parameter in model.parameters():
    if parameter.dim() > 1:
        nn.init.xavier_uniform_(parameter)
    else:
        nn.init.uniform_(parameter)
print_model_parameters(model, only_num=False)

loss_name = args.loss_func.strip().lower()
if loss_name == "mask_mae":
    loss = masked_mae_loss(scaler if args.real_value else None, mask_value=0.0)
elif loss_name == "mae":
    loss = torch.nn.L1Loss()
elif loss_name == "mse":
    loss = torch.nn.MSELoss()
else:
    raise ValueError("Unknown loss_func {!r}; choose mae, mse or mask_mae.".format(args.loss_func))
args.loss_func = loss_name

optimizer = torch.optim.Adam(
    params=model.parameters(),
    lr=args.lr_init,
    eps=1.0e-8,
    weight_decay=0,
    amsgrad=False,
)
lr_scheduler = None
if args.lr_decay:
    print("Applying learning rate decay.")
    lr_decay_steps = [int(item) for item in args.lr_decay_step.split(",") if item.strip()]
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer=optimizer,
        milestones=lr_decay_steps,
        gamma=args.lr_decay_rate,
    )

if args.log_dir:
    log_dir = Path(args.log_dir).expanduser()
    if not log_dir.is_absolute():
        log_dir = Path.cwd() / log_dir
else:
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    log_dir = MODEL_DIR / "experiments" / args.dataset / timestamp
args.log_dir = str(log_dir.resolve())
os.makedirs(args.log_dir, exist_ok=True)

trainer = Trainer(
    model,
    loss,
    optimizer,
    train_loader,
    val_loader,
    test_loader,
    scaler,
    args,
    lr_scheduler=lr_scheduler,
)

if args.mode == "train":
    trainer.train()
elif args.mode == "test":
    checkpoint = args.checkpoint or str(Path(args.log_dir) / "best_model.pth")
    if not Path(checkpoint).exists():
        raise FileNotFoundError(
            "Checkpoint was not found: {}. Pass --checkpoint path/to/best_model.pth.".format(checkpoint)
        )
    state_dict = torch.load(checkpoint, map_location=args.device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    print("Load saved model from {}".format(checkpoint))
    trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)
