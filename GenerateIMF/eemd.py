"""Ensemble Empirical Mode Decomposition (EEMD) for one-dimensional signals.

Set ``num_imfs`` to an integer for fixed-shape machine-learning features, or
leave it as ``None`` to retain every mode found in the signal.  When a fixed
number exceeds the available modes, the unused rows are zero padded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EEMDResult:
    """Result of an EEMD decomposition.

    Attributes
    ----------
    signal:
        A copy of the original one-dimensional signal, shape ``(n_samples,)``.
    imfs:
        IMF matrix, shape ``(requested_imfs, n_samples)``.  Each row is one
        IMF, ordered from high to low frequency.  Rows after
        ``available_imfs`` are zero padding when a fixed count was requested.
    residue:
        Non-oscillatory remainder.  ``imfs.sum(axis=0) + residue`` reconstructs
        ``signal`` (up to floating-point round-off).
    """

    signal: FloatArray
    imfs: FloatArray
    residue: FloatArray
    requested_imfs: int
    available_imfs: int
    trials: int
    noise_width: float
    seed: int

    @property
    def padded_imfs(self) -> int:
        """Number of zero-padded IMF rows."""

        return self.requested_imfs - self.available_imfs

    def reconstruct(self) -> FloatArray:
        """Reconstruct the input signal from the returned components."""

        return self.imfs.sum(axis=0) + self.residue


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


def _validate_signal(signal: ArrayLike | Sequence[float]) -> FloatArray:
    if np.iscomplexobj(signal):
        raise ValueError("signal must contain real values, not complex values.")
    try:
        values = np.asarray(signal, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("signal must be a one-dimensional numeric sequence.") from exc
    if values.ndim != 1:
        raise ValueError(f"signal must be one-dimensional; got shape {values.shape}.")
    if values.size < 3:
        raise ValueError("signal must contain at least 3 samples.")
    if not np.isfinite(values).all():
        raise ValueError("signal must not contain NaN or infinite values.")
    return values.copy()


def eemd_decompose(
    signal: ArrayLike | Sequence[float],
    num_imfs: int | None = None,
    *,
    trials: int = 100,
    noise_width: float = 0.05,
    seed: int = 42,
) -> EEMDResult:
    """Decompose an equally sampled sequence into EEMD IMFs.

    Parameters
    ----------
    signal:
        One-dimensional, finite, equally sampled numeric sequence.
    num_imfs:
        Number of IMF rows to return, or ``None`` to keep every mode found.
        If a fixed count exceeds the available modes, the remaining rows are
        filled with zero and reported through ``available_imfs``.
    trials:
        Number of noise-assisted EMD trials to average.  More trials generally
        improve ensemble stability but take longer.
    noise_width:
        Standard deviation of the added Gaussian noise as a fraction of the
        signal's peak-to-peak range.  This follows ``PyEMD.EEMD`` semantics.
    seed:
        Random seed in the inclusive range ``0`` to ``2**32 - 1``.

    Returns
    -------
    EEMDResult
        IMF rows and a residue that exactly reconstruct the input signal within
        floating-point precision.

    Notes
    -----
    EEMD is data-adaptive: a monotonic or constant sequence may have no IMF.
    In that case the entire sequence is the residue.  If ``num_imfs=None``,
    ``requested_imfs`` equals the actual number of modes and no rows are padded.
    """

    values = _validate_signal(signal)
    if num_imfs is not None:
        num_imfs = _positive_integer(num_imfs, "num_imfs")
    trials = _positive_integer(trials, "trials")

    if isinstance(noise_width, (bool, np.bool_)):
        raise TypeError("noise_width must be a finite nonnegative number.")
    try:
        noise_width = float(noise_width)
    except (TypeError, ValueError) as exc:
        raise TypeError("noise_width must be a finite nonnegative number.") from exc
    if not np.isfinite(noise_width) or noise_width < 0:
        raise ValueError("noise_width must be a finite nonnegative number.")

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")
    seed = int(seed)
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be between 0 and 2**32 - 1.")

    try:
        from PyEMD import EEMD
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise ImportError(
            "EEMD requires EMD-signal; install GenerateIMF/requirements.txt."
        ) from exc

    # separate_trends=True ensures that PyEMD appends the trend as the final
    # component.  Only preceding rows are actual IMFs.
    decomposer = EEMD(
        trials=trials,
        noise_width=noise_width,
        parallel=False,
        separate_trends=True,
    )
    decomposer.noise_seed(seed)
    components = np.asarray(
        decomposer.eemd(values, max_imf=-1 if num_imfs is None else num_imfs),
        dtype=np.float64,
    )

    if components.ndim != 2 or components.shape[1] != values.size:
        raise RuntimeError(
            "EEMD returned an unexpected component shape "
            f"{components.shape}; expected (*, {values.size})."
        )

    modes = components[:-1] if components.shape[0] else components
    available = modes.shape[0] if num_imfs is None else min(num_imfs, modes.shape[0])
    output_count = available if num_imfs is None else num_imfs
    imfs = np.zeros((output_count, values.size), dtype=np.float64)
    if available:
        imfs[:available] = modes[:available]

    # Recompute the residue from the exact rows we expose.  This preserves the
    # reconstruction identity even when fewer modes exist or rows are padded.
    residue = values - imfs.sum(axis=0)
    if not np.isfinite(imfs).all() or not np.isfinite(residue).all():
        raise RuntimeError("EEMD produced NaN or infinite component values.")

    return EEMDResult(
        signal=values,
        imfs=imfs,
        residue=residue,
        requested_imfs=output_count,
        available_imfs=available,
        trials=trials,
        noise_width=noise_width,
        seed=seed,
    )

