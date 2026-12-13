"""Dataset loading utilities for AGCRN.

The original AGCRN release only knows about the two PEMS files and assumes
that the array is already laid out as ``(time, node, feature)``.  This module
keeps that behaviour for the PEMS datasets while also accepting common local
formats (NPZ, NPY and CSV) with an explicit axis order.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np


AGCRN_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = AGCRN_DIR.parent


_BUILTIN_DATASETS = {
    "PEMSD4": {
        "path": AGCRN_DIR / "data" / "PeMSD4" / "pems04.npz",
        "key": "data",
        "axis": "time,node,feature",
    },
    "PEMSD8": {
        "path": AGCRN_DIR / "data" / "PeMSD8" / "pems08.npz",
        "key": "data",
        "axis": "time,node,feature",
    },
    # The processed tensors generated in this workspace are stored as
    # (station, time), so they need to be transposed before windowing.
    "AIR_QUALITY_PM25": {
        "path": PROJECT_ROOT
        / "DataPreprocess"
        / "data"
        / "air_quality"
        / "processed"
        / "air_quality_tensor_2025_pm25.npz",
        "key": "values",
        "axis": "station,time",
    },
    "AIR_QUALITY_SO2": {
        "path": PROJECT_ROOT
        / "DataPreprocess"
        / "data"
        / "air_quality"
        / "processed"
        / "air_quality_tensor_2025_so2.npz",
        "key": "values",
        "axis": "station,time",
    },
    "PM25": {
        "path": PROJECT_ROOT
        / "DataPreprocess"
        / "data"
        / "air_quality"
        / "processed"
        / "air_quality_tensor_2025_pm25.npz",
        "key": "values",
        "axis": "station,time",
    },
    "SO2": {
        "path": PROJECT_ROOT
        / "DataPreprocess"
        / "data"
        / "air_quality"
        / "processed"
        / "air_quality_tensor_2025_so2.npz",
        "key": "values",
        "axis": "station,time",
    },
}


def _resolve_path(path: str | os.PathLike[str], base_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve a user path from the command line or a config file."""

    raw = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if raw.is_absolute():
        resolved = raw
    else:
        candidates = []
        if base_dir is not None:
            candidates.append(Path(base_dir) / raw)
        candidates.extend((Path.cwd() / raw, AGCRN_DIR / raw, PROJECT_ROOT / raw))
        resolved = next((candidate for candidate in candidates if candidate.exists()), candidates[0])

    if not resolved.exists():
        raise FileNotFoundError(
            "Dataset file was not found: {}\n"
            "Pass --data_path with a valid NPZ, NPY or CSV file.".format(resolved)
        )
    return resolved.resolve()


def _select_npz_array(path: Path, data_key: str | None) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if data_key:
            if data_key not in archive.files:
                raise KeyError(
                    "Key {!r} is not present in {}. Available keys: {}".format(
                        data_key, path, ", ".join(archive.files)
                    )
                )
            array = archive[data_key]
        else:
            preferred_keys = ("values", "data", "X", "x")
            selected_key = next((key for key in preferred_keys if key in archive.files), None)
            if selected_key is None:
                numeric_keys = [
                    key
                    for key in archive.files
                    if archive[key].dtype != object and archive[key].ndim >= 1
                ]
                if len(numeric_keys) != 1:
                    raise ValueError(
                        "Could not determine the data array in {}. Available keys: {}. "
                        "Pass --data_key explicitly.".format(path, ", ".join(archive.files))
                    )
                selected_key = numeric_keys[0]
            array = archive[selected_key]

    if array.dtype == object:
        raise ValueError(
            "Dataset key {!r} in {} is an object array. Select a numeric array such as "
            "'values', 'data' or 'X'.".format(data_key, path)
        )
    return np.asarray(array)


def _as_float(value: str) -> float:
    value = value.strip()
    if value == "" or value.lower() in {"na", "nan", "null", "none", "-"}:
        return np.nan
    return float(value)


def _load_csv_array(path: Path) -> np.ndarray:
    """Load a numeric matrix, including the wide processed station CSV."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]

    if not rows:
        raise ValueError("CSV dataset is empty: {}".format(path))

    # A fully numeric CSV needs no special handling.
    try:
        return np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError):
        pass

    header = [cell.strip().lower() for cell in rows[0]]
    body = rows[1:]
    if not body:
        raise ValueError("CSV dataset has a header but no data rows: {}".format(path))

    # Prefer columns explicitly named as measurements.  This is the format of
    # air_quality_tensor_2025_pm25.csv: metadata columns are followed by one
    # column per timestamp.
    value_columns = [
        index
        for index, name in enumerate(header)
        if "value" in name or name.startswith("timestamp_")
    ]

    if not value_columns:
        # Otherwise keep columns that are mostly numeric.  This supports a
        # normal CSV with one timestamp column and numeric node columns.
        width = max(len(row) for row in body)
        value_columns = []
        for index in range(width):
            numeric_count = 0
            for row in body:
                if index < len(row):
                    try:
                        _as_float(row[index])
                        numeric_count += 1
                    except ValueError:
                        continue
            if numeric_count >= max(1, int(0.8 * len(body))):
                value_columns.append(index)

    if not value_columns:
        raise ValueError(
            "No numeric value columns were found in {}. "
            "Use an NPZ/NPY file or provide a numeric CSV.".format(path)
        )

    matrix = np.full((len(body), len(value_columns)), np.nan, dtype=np.float32)
    for row_index, row in enumerate(body):
        for column_index, source_index in enumerate(value_columns):
            if source_index < len(row):
                try:
                    matrix[row_index, column_index] = _as_float(row[source_index])
                except ValueError as exc:
                    raise ValueError(
                        "Non-numeric value {!r} at CSV row {}, column {} in {}.".format(
                            row[source_index], row_index + 2, source_index + 1, path
                        )
                    ) from exc
    return matrix


def _normalise_axis_name(axis_order: str | None) -> str:
    if axis_order is None:
        return "auto"
    return str(axis_order).strip().lower().replace(" ", "").replace(";", ",")


def _to_time_node_feature(array: np.ndarray, axis_order: str | None) -> np.ndarray:
    """Convert a loaded array to ``(time, node, feature)``."""

    array = np.asarray(array)
    axis = _normalise_axis_name(axis_order)

    if array.ndim == 1:
        data = array[:, None, None]
    elif array.ndim == 2:
        if axis == "auto":
            # A practical default for common sensor data: the shorter axis is
            # usually the node axis.  Use --data_axis for an ambiguous matrix.
            axis = "station,time" if array.shape[0] < array.shape[1] else "time,station"
        if axis == "station,time":
            data = array.T[:, :, None]
        elif axis == "time,station":
            data = array[:, :, None]
        else:
            raise ValueError(
                "A 2-D dataset requires --data_axis station,time or time,station; got {!r}.".format(
                    axis_order
                )
            )
    elif array.ndim == 3:
        if axis == "auto":
            axis = "time,node,feature"
        tokens = axis.split(",")
        aliases = {"station": "node", "node": "node", "measurement": "feature", "feature": "feature", "time": "time"}
        try:
            canonical_tokens = [aliases[token] for token in tokens]
        except KeyError:
            canonical_tokens = []
        if sorted(canonical_tokens) != ["feature", "node", "time"]:
            raise ValueError(
                "A 3-D dataset requires --data_axis time,node,feature or "
                "station,time,feature; got {!r}.".format(axis_order)
            )
        data = np.transpose(
            array,
            (
                canonical_tokens.index("time"),
                canonical_tokens.index("node"),
                canonical_tokens.index("feature"),
            ),
        )
    else:
        raise ValueError(
            "AGCRN expects a 1-D, 2-D or 3-D numeric array, but got shape {}.".format(array.shape)
        )

    data = np.asarray(data, dtype=np.float32)
    if data.shape[0] == 0 or data.shape[1] == 0 or data.shape[2] == 0:
        raise ValueError("Dataset has an empty time, node or feature dimension: {}.".format(data.shape))
    if not np.isfinite(data).all():
        bad_count = int((~np.isfinite(data)).sum())
        raise ValueError(
            "Dataset contains {} NaN/Inf values. Repair or impute them before AGCRN training.".format(
                bad_count
            )
        )
    return data


def load_st_dataset(
    dataset: str,
    data_path: str | os.PathLike[str] | None = None,
    data_key: str | None = None,
    data_axis: str | None = None,
    base_dir: str | os.PathLike[str] | None = None,
) -> np.ndarray:
    """Load a spatio-temporal dataset as ``(time, node, feature)``.

    Parameters are intentionally optional for compatibility with the original
    ``load_st_dataset(dataset)`` call.  For a custom file, pass ``data_path``;
    for NPZ files with multiple arrays, pass ``data_key``; and use
    ``data_axis`` when the file is not already in time-node-feature order.
    """

    dataset_name = str(dataset)
    builtin = _BUILTIN_DATASETS.get(dataset_name.upper())
    if data_path is None:
        if builtin is None:
            raise ValueError(
                "Unknown dataset {!r}. Pass --data_path to an NPZ, NPY or CSV file.".format(dataset)
            )
        path = builtin["path"]
        selected_key = data_key or builtin["key"]
        selected_axis = data_axis or builtin["axis"]
    else:
        path = _resolve_path(data_path, base_dir=base_dir)
        selected_key = data_key
        selected_axis = data_axis or "auto"

    path = _resolve_path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        array = _select_npz_array(path, selected_key)
    elif suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix == ".csv":
        array = _load_csv_array(path)
    else:
        raise ValueError(
            "Unsupported dataset extension {!r}. Use .npz, .npy or .csv.".format(path.suffix)
        )

    data = _to_time_node_feature(array, selected_axis)
    print(
        "Load {} from {} shaped: {} | min={:.6g}, max={:.6g}, mean={:.6g}, median={:.6g}".format(
            dataset_name,
            path,
            data.shape,
            float(data.min()),
            float(data.max()),
            float(data.mean()),
            float(np.median(data)),
        )
    )
    return data
