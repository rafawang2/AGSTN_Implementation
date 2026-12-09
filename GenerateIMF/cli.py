"""Command-line interface for decomposing one stored sequence with EEMD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:  # Support both ``python -m GenerateIMF.cli`` and direct script execution.
    from .eemd import EEMDResult, eemd_decompose
except ImportError:  # pragma: no cover - exercised only by direct execution
    from eemd import EEMDResult, eemd_decompose


def load_signal(path: str | Path, *, column: str | None = None, key: str | None = None) -> np.ndarray:
    """Load one signal from CSV, TXT, NPY, or NPZ."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path)
        if column is None:
            if len(frame.columns) != 1:
                raise ValueError(
                    "CSV has multiple columns; select the sequence with --column."
                )
            column = str(frame.columns[0])
        if column not in frame.columns:
            raise ValueError(
                f"CSV column {column!r} was not found; available columns: "
                + ", ".join(map(str, frame.columns))
            )
        return pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float64)

    if column is not None:
        raise ValueError("--column is only valid for CSV input.")

    if suffix == ".npy":
        if key is not None:
            raise ValueError("--key is only valid for NPZ input.")
        return np.asarray(np.load(path, allow_pickle=False))

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            names = list(archive.files)
            if key is None:
                if len(names) != 1:
                    raise ValueError(
                        "NPZ has multiple arrays; select the sequence with --key."
                    )
                key = names[0]
            if key not in archive:
                raise ValueError(
                    f"NPZ key {key!r} was not found; available keys: "
                    + ", ".join(names)
                )
            return np.asarray(archive[key])

    if suffix in {".txt", ".dat"}:
        if key is not None:
            raise ValueError("--key is only valid for NPZ input.")
        return np.asarray(np.loadtxt(path))

    raise ValueError("Input must be a .csv, .txt, .dat, .npy, or .npz file.")


def save_result(path: str | Path, result: EEMDResult) -> Path:
    """Save a result as compressed NPZ or a column-oriented CSV."""

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npz":
        np.savez_compressed(
            path,
            signal=result.signal,
            imfs=result.imfs,
            residue=result.residue,
            requested_imfs=np.int64(result.requested_imfs),
            available_imfs=np.int64(result.available_imfs),
            trials=np.int64(result.trials),
            noise_width=np.float64(result.noise_width),
            seed=np.uint64(result.seed),
        )
        return path

    if path.suffix.lower() == ".csv":
        columns: dict[str, np.ndarray] = {"signal": result.signal}
        columns.update(
            {f"imf_{index + 1}": values for index, values in enumerate(result.imfs)}
        )
        columns["residue"] = result.residue
        pd.DataFrame(columns).to_csv(path, index=False, encoding="utf-8-sig")
        return path

    raise ValueError("Output filename must end in .npz or .csv.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decompose one equally sampled sequence into EEMD IMFs."
    )
    parser.add_argument("input", type=Path, help="CSV, TXT, DAT, NPY, or NPZ input")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output .npz or .csv")
    parser.add_argument("--num-imfs", "-k", type=int, required=True, help="Number of IMF rows")
    parser.add_argument("--column", help="Sequence column for CSV input")
    parser.add_argument("--key", help="Sequence array key for NPZ input")
    parser.add_argument("--trials", type=int, default=100, help="Ensemble trials (default: 100)")
    parser.add_argument(
        "--noise-width",
        type=float,
        default=0.05,
        help="Noise standard deviation relative to signal range (default: 0.05)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        signal = load_signal(args.input, column=args.column, key=args.key)
        result = eemd_decompose(
            signal,
            args.num_imfs,
            trials=args.trials,
            noise_width=args.noise_width,
            seed=args.seed,
        )
        output = save_result(args.output, result)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    summary = {
        "input": str(args.input.expanduser().resolve()),
        "output": str(output),
        "samples": int(result.signal.size),
        "requested_imfs": result.requested_imfs,
        "available_imfs": result.available_imfs,
        "zero_padded_imfs": result.padded_imfs,
        "max_reconstruction_error": float(
            np.max(np.abs(result.signal - result.reconstruct()))
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

