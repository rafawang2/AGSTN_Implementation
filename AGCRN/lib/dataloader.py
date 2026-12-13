"""Data loading, splitting, normalization and batching for AGCRN."""

from __future__ import annotations

import numpy as np
import torch
import torch.utils.data

from lib.add_window import Add_Window_Horizon
from lib.load_dataset import load_st_dataset
from lib.normalization import (
    ColumnMinMaxScaler,
    MinMax01Scaler,
    MinMax11Scaler,
    NScaler,
    StandardScaler,
)


def _normalizer_name(normalizer) -> str:
    if normalizer is None:
        return "none"
    return str(normalizer).strip().lower()


def normalize_dataset(data, normalizer, column_wise=False, fit_data=None):
    """Normalize ``data`` using statistics from ``fit_data``.

    The original implementation calculated statistics from the complete time
    series, which leaks validation/test information into training.  When
    ``fit_data`` is provided, only the training split is used to fit the
    scaler while the returned data is the requested split.
    """

    data = np.asarray(data, dtype=np.float32)
    reference = data if fit_data is None else np.asarray(fit_data, dtype=np.float32)
    name = _normalizer_name(normalizer)

    if name in {"max01", "minmax01"}:
        if column_wise:
            minimum = reference.min(axis=0, keepdims=True)
            maximum = reference.max(axis=0, keepdims=True)
        else:
            minimum = reference.min()
            maximum = reference.max()
        maximum = np.asarray(maximum)
        minimum = np.asarray(minimum)
        # Constant signals should remain finite instead of producing NaNs.
        maximum = np.where(maximum == minimum, minimum + 1.0, maximum)
        scaler = MinMax01Scaler(minimum, maximum)
        print("Normalize the dataset by MinMax01 Normalization")
    elif name in {"max11", "minmax11"}:
        if column_wise:
            minimum = reference.min(axis=0, keepdims=True)
            maximum = reference.max(axis=0, keepdims=True)
        else:
            minimum = reference.min()
            maximum = reference.max()
        maximum = np.asarray(maximum)
        minimum = np.asarray(minimum)
        maximum = np.where(maximum == minimum, minimum + 1.0, maximum)
        scaler = MinMax11Scaler(minimum, maximum)
        print("Normalize the dataset by MinMax11 Normalization")
    elif name in {"std", "standard", "zscore"}:
        if column_wise:
            mean = reference.mean(axis=0, keepdims=True)
            std = reference.std(axis=0, keepdims=True)
        else:
            mean = reference.mean()
            std = reference.std()
        std = np.where(np.asarray(std) == 0, 1.0, std)
        scaler = StandardScaler(mean, std)
        print("Normalize the dataset by Standard Normalization")
    elif name in {"none", "null"}:
        scaler = NScaler()
        print("Does not normalize the dataset")
    elif name == "cmax":
        scaler = ColumnMinMaxScaler(reference.min(axis=0), reference.max(axis=0))
        print("Normalize the dataset by Column Min-Max Normalization")
    else:
        raise ValueError(
            "Unknown normalizer {!r}. Choose std, max01, max11, cmax or None.".format(normalizer)
        )

    normalized = np.asarray(scaler.transform(data), dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalization produced NaN/Inf values; check the input data and scaler.")
    return normalized, scaler


def split_data_by_days(data, val_days, test_days, interval=60):
    """Split a time series by complete days."""

    if val_days < 0 or test_days < 0:
        raise ValueError("val_days and test_days must be non-negative.")
    steps_per_day = int((24 * 60) / interval)
    test_size = steps_per_day * int(test_days)
    val_size = steps_per_day * int(val_days)
    if test_size + val_size >= len(data):
        raise ValueError("Validation/test days consume the entire dataset.")
    train_data = data[: len(data) - test_size - val_size]
    val_data = data[len(data) - test_size - val_size : len(data) - test_size]
    test_data = data[len(data) - test_size :] if test_size else data[:0]
    return train_data, val_data, test_data


def split_data_by_ratio(data, val_ratio, test_ratio):
    if not 0 <= val_ratio < 1 or not 0 <= test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1.")

    data_len = data.shape[0]
    test_size = int(data_len * test_ratio)
    val_size = int(data_len * val_ratio)
    train_size = data_len - val_size - test_size
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError(
            "The split is too small for this dataset: train={}, val={}, test={}.".format(
                train_size, val_size, test_size
            )
        )
    train_data = data[:train_size]
    val_data = data[train_size : train_size + val_size]
    test_data = data[train_size + val_size :]
    return train_data, val_data, test_data


def data_loader(X, Y, batch_size, shuffle=True, drop_last=False):
    """Create a CPU-backed DataLoader; batches move to the selected device later."""

    if len(X) == 0:
        raise ValueError("Sliding-window conversion produced no samples.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    Y = torch.as_tensor(np.asarray(Y), dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(X, Y)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )


def get_dataloader(args, normalizer="std", tod=False, dow=False, weather=False, single=True):
    """Load a dataset and return train/validation/test DataLoaders.

    ``tod``, ``dow`` and ``weather`` remain in the signature for compatibility
    with the original AGCRN code; this implementation uses the supplied value
    tensor only.
    """

    data = load_st_dataset(
        args.dataset,
        data_path=getattr(args, "data_path", None),
        data_key=getattr(args, "data_key", None),
        data_axis=getattr(args, "data_axis", None),
        base_dir=getattr(args, "data_base_dir", None),
    )
    if getattr(args, "num_nodes", 0) in (None, 0):
        args.num_nodes = data.shape[1]
    elif int(args.num_nodes) != data.shape[1]:
        raise ValueError(
            "num_nodes={} does not match the loaded dataset's node count {}.".format(
                args.num_nodes, data.shape[1]
            )
        )

    required_features = max(int(getattr(args, "input_dim", 1)), int(getattr(args, "output_dim", 1)))
    if data.shape[2] < required_features:
        raise ValueError(
            "Dataset has {} feature(s), but the model requires {}.".format(data.shape[2], required_features)
        )

    if float(args.test_ratio) > 1:
        data_train, data_val, data_test = split_data_by_days(data, args.val_ratio, args.test_ratio)
    else:
        data_train, data_val, data_test = split_data_by_ratio(data, args.val_ratio, args.test_ratio)

    # Fit statistics on the training period only, then apply the same scaler
    # to validation and test periods.
    data_train, scaler = normalize_dataset(data_train, normalizer, args.column_wise, fit_data=data_train)
    data_val = np.asarray(scaler.transform(data_val), dtype=np.float32)
    data_test = np.asarray(scaler.transform(data_test), dtype=np.float32)

    target_offset = int(getattr(args, "target_offset", args.horizon))
    if single and target_offset <= 0:
        raise ValueError("target_offset must be positive in single-target mode.")
    x_tra, y_tra = Add_Window_Horizon(
        data_train, args.lag, args.horizon, single, target_offset=target_offset
    )
    x_val, y_val = Add_Window_Horizon(
        data_val, args.lag, args.horizon, single, target_offset=target_offset
    )
    x_test, y_test = Add_Window_Horizon(
        data_test, args.lag, args.horizon, single, target_offset=target_offset
    )
    print("Train: ", x_tra.shape, y_tra.shape)
    print("Val: ", x_val.shape, y_val.shape)
    print("Test: ", x_test.shape, y_test.shape)

    train_dataloader = data_loader(x_tra, y_tra, args.batch_size, shuffle=True, drop_last=False)
    val_dataloader = data_loader(x_val, y_val, args.batch_size, shuffle=False, drop_last=False)
    test_dataloader = data_loader(x_test, y_test, args.batch_size, shuffle=False, drop_last=False)
    return train_dataloader, val_dataloader, test_dataloader, scaler


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AGCRN dataloader smoke check")
    parser.add_argument("--dataset", default="AIR_QUALITY_PM25")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--data_key", default=None)
    parser.add_argument("--data_axis", default=None)
    parser.add_argument("--num_nodes", default=0, type=int)
    parser.add_argument("--input_dim", default=1, type=int)
    parser.add_argument("--output_dim", default=1, type=int)
    parser.add_argument("--val_ratio", default=0.2, type=float)
    parser.add_argument("--test_ratio", default=0.2, type=float)
    parser.add_argument("--lag", default=6, type=int)
    parser.add_argument("--horizon", default=1, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--column_wise", action="store_true")
    args = parser.parse_args()
    get_dataloader(args, normalizer="std", single=False)
