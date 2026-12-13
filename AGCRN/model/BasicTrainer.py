"""Training and evaluation loop for AGCRN."""

from __future__ import annotations

import copy
import math
import os
import time

import numpy as np
import torch

from lib.logger import get_logger
from lib.metrics import All_Metrics


class Trainer(object):
    def __init__(
        self,
        model,
        loss,
        optimizer,
        train_loader,
        val_loader,
        test_loader,
        scaler,
        args,
        lr_scheduler=None,
    ):
        super(Trainer, self).__init__()
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.args = args
        self.device = torch.device(args.device)
        self.lr_scheduler = lr_scheduler
        self.train_per_epoch = len(train_loader)
        if self.train_per_epoch == 0:
            raise ValueError("The training DataLoader contains no batches.")
        self.val_per_epoch = len(val_loader) if val_loader is not None else 0
        self.best_path = os.path.join(self.args.log_dir, "best_model.pth")
        self.loss_figure_path = os.path.join(self.args.log_dir, "loss.png")

        if not os.path.isdir(args.log_dir):
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)
        self.logger.info("Experiment log path in: {}".format(args.log_dir))
        self.logger.info("Training device: {}".format(self.device))

    def _move_batch(self, data, target):
        non_blocking = self.device.type == "cuda"
        return data.to(self.device, non_blocking=non_blocking), target.to(
            self.device, non_blocking=non_blocking
        )

    def _loss_value(self, output, label):
        """Calculate loss in normalized or original units consistently."""

        # mask_mae performs this conversion in its closure so it can preserve
        # the original mask semantics.  For the ordinary losses both tensors
        # must be converted; converting only the label makes the loss invalid.
        if self.args.real_value and self.args.loss_func != "mask_mae":
            output = self.scaler.inverse_transform(output)
            label = self.scaler.inverse_transform(label)
        return self.loss(output, label)

    def val_epoch(self, epoch, val_dataloader):
        self.model.eval()
        total_val_loss = 0.0
        batches = 0

        with torch.no_grad():
            for data, target in val_dataloader:
                data, target = self._move_batch(data, target)
                data = data[..., : self.args.input_dim]
                label = target[..., : self.args.output_dim]
                output = self.model(data, target, teacher_forcing_ratio=0.0)
                loss = self._loss_value(output, label)
                if torch.isfinite(loss):
                    total_val_loss += loss.item()
                    batches += 1

        if batches == 0:
            raise ValueError("Validation produced no finite loss values.")
        val_loss = total_val_loss / batches
        self.logger.info("**********Val Epoch {}: average Loss: {:.6f}".format(epoch, val_loss))
        return val_loss

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        teacher_forcing_ratio = 1.0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = self._move_batch(data, target)
            data = data[..., : self.args.input_dim]
            label = target[..., : self.args.output_dim]
            self.optimizer.zero_grad(set_to_none=True)

            # teacher_forcing is retained for compatibility with the original
            # encoder-decoder trainer; AGCRN's predictor is non-autoregressive.
            if self.args.teacher_forcing:
                global_step = (epoch - 1) * self.train_per_epoch + batch_idx
                teacher_forcing_ratio = self._compute_sampling_threshold(
                    global_step, self.args.tf_decay_steps
                )

            output = self.model(data, target, teacher_forcing_ratio=teacher_forcing_ratio)
            loss = self._loss_value(output, label)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite training loss at epoch {}, batch {}.".format(epoch, batch_idx)
                )
            loss.backward()

            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()
            total_loss += loss.item()

            if batch_idx % self.args.log_step == 0:
                self.logger.info(
                    "Train Epoch {}: {}/{} Loss: {:.6f}".format(
                        epoch, batch_idx, self.train_per_epoch, loss.item()
                    )
                )

        train_epoch_loss = total_loss / self.train_per_epoch
        self.logger.info(
            "**********Train Epoch {}: averaged Loss: {:.6f}, tf_ratio: {:.6f}".format(
                epoch, train_epoch_loss, teacher_forcing_ratio
            )
        )

        if self.args.lr_decay and self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return train_epoch_loss

    def train(self):
        best_model = None
        best_loss = float("inf")
        not_improved_count = 0
        train_loss_list = []
        val_loss_list = []
        start_time = time.time()

        for epoch in range(1, self.args.epochs + 1):
            train_epoch_loss = self.train_epoch(epoch)
            val_dataloader = self.val_loader if self.val_loader is not None else self.test_loader
            val_epoch_loss = self.val_epoch(epoch, val_dataloader)
            train_loss_list.append(train_epoch_loss)
            val_loss_list.append(val_epoch_loss)

            if train_epoch_loss > 1e6:
                self.logger.warning("Gradient explosion detected. Ending...")
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                not_improved_count = 0
                best_model = copy.deepcopy(self.model.state_dict())
                self.logger.info("*********************************Current best model saved!")
            else:
                not_improved_count += 1

            if self.args.early_stop and not_improved_count >= self.args.early_stop_patience:
                self.logger.info(
                    "Validation performance didn't improve for {} epochs. Training stops.".format(
                        self.args.early_stop_patience
                    )
                )
                break

        training_time = time.time() - start_time
        self.logger.info(
            "Total training time: {:.4f}min, best loss: {:.6f}".format(
                training_time / 60, best_loss
            )
        )

        if best_model is None:
            raise RuntimeError("Training did not produce a valid checkpoint.")
        torch.save(best_model, self.best_path)
        self.logger.info("Saving current best model to {}".format(self.best_path))

        self.model.load_state_dict(best_model)
        return self.test(self.model, self.args, self.test_loader, self.scaler, self.logger)

    def save_checkpoint(self):
        state = {
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.args,
        }
        torch.save(state, self.best_path)
        self.logger.info("Saving current best model to {}".format(self.best_path))

    @staticmethod
    def test(model, args, data_loader, scaler, logger, path=None):
        if path is not None:
            check_point = torch.load(path, map_location=args.device)
            state_dict = check_point["state_dict"] if "state_dict" in check_point else check_point
            model.load_state_dict(state_dict)

        device = next(model.parameters()).device
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for data, target in data_loader:
                data = data.to(device)
                target = target.to(device)
                data = data[..., : args.input_dim]
                label = target[..., : args.output_dim]
                output = model(data, target, teacher_forcing_ratio=0.0)
                y_true.append(label)
                y_pred.append(output)

        y_true = scaler.inverse_transform(torch.cat(y_true, dim=0))
        # Model outputs are produced in normalized units regardless of whether
        # the loss was evaluated in real units, so always inverse-transform them
        # for metrics and saved predictions.
        y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))

        os.makedirs(args.log_dir, exist_ok=True)
        true_path = os.path.join(args.log_dir, "{}_true.npy".format(args.dataset))
        pred_path = os.path.join(args.log_dir, "{}_pred.npy".format(args.dataset))
        np.save(true_path, y_true.detach().cpu().numpy())
        np.save(pred_path, y_pred.detach().cpu().numpy())
        logger.info("Saved predictions to {} and {}".format(pred_path, true_path))

        for horizon in range(y_true.shape[1]):
            mae, rmse, mape, _, _ = All_Metrics(
                y_pred[:, horizon, ...],
                y_true[:, horizon, ...],
                args.mae_thresh,
                args.mape_thresh,
            )
            logger.info(
                "Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                    horizon + 1, mae, rmse, mape * 100
                )
            )
        mae, rmse, mape, _, _ = All_Metrics(
            y_pred, y_true, args.mae_thresh, args.mape_thresh
        )
        logger.info(
            "Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                mae, rmse, mape * 100
            )
        )
        return {"mae": mae, "rmse": rmse, "mape": mape}

    @staticmethod
    def _compute_sampling_threshold(global_step, k):
        """Compute scheduled-sampling probability using inverse sigmoid."""

        if k <= 0:
            return 0.0
        return k / (k + math.exp(global_step / k))
