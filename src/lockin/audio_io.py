"""WAV loading with explicit channel, format and sample-rate handling."""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import signal
from scipy.io import wavfile


@dataclass(frozen=True)
class Audio:
    data: np.ndarray   # mono float, full scale = 1.0
    fs: int
    notes: list[str]   # everything that was done or noticed


def load_wav(source, expected_fs: int = 48_000, channel: int | None = None,
             resample: bool = False, max_seconds: float | None = None) -> Audio:
    """Load a WAV path or file object.

    Integer PCM is divided by its format full scale (a unit change, not peak
    normalisation). Nothing is resampled, mixed down or truncated unless asked.
    """
    try:
        fs, raw = wavfile.read(source)
    except (ValueError, EOFError) as exc:
        raise ValueError(f"Not a readable WAV file: {exc}") from exc
    notes = [f"File: {fs} Hz, {raw.dtype}"]
    if raw.ndim == 2:
        if channel is None and raw.shape[1] > 1:
            raise ValueError(f"File has {raw.shape[1]} channels; choose one (0-based).")
        index = 0 if channel is None else channel
        if not 0 <= index < raw.shape[1]:
            raise ValueError(f"Channel {index} does not exist.")
        raw = raw[:, index]
        notes.append(f"Using channel {index}")
    elif channel not in (None, 0):
        raise ValueError("File is mono; only channel 0 exists.")
    if raw.size == 0:
        raise ValueError("WAV file contains no samples.")

    if raw.dtype == np.uint8:
        data = (raw.astype(float) - 128) / 128
        clipped = (raw == 0) | (raw == 255)
    elif np.issubdtype(raw.dtype, np.integer):
        full = float(np.iinfo(raw.dtype).max) + 1
        data = raw.astype(float) / full
        clipped = np.abs(data) >= 0.9999
    else:
        data = raw.astype(float)
        clipped = np.abs(data) >= 1.0
    if not np.all(np.isfinite(data)):
        raise ValueError("WAV file contains NaN or infinite samples.")
    if clipped.any():
        notes.append(f"Warning: {int(clipped.sum())} samples at full scale (possible clipping)")
    if max_seconds is not None and len(data) > max_seconds * fs:
        data = data[: int(max_seconds * fs)]
        notes.append(f"Only the first {max_seconds:g} s are analysed")

    if fs != expected_fs:
        if not resample:
            raise ValueError(f"Sample rate is {fs} Hz, expected {expected_fs} Hz. "
                             "Enable resampling or record at the expected rate.")
        ratio = Fraction(expected_fs, int(fs))
        data = signal.resample_poly(data, ratio.numerator, ratio.denominator)
        notes.append(f"Resampled {fs} -> {expected_fs} Hz (polyphase)")
        fs = expected_fs
    return Audio(data, int(fs), notes)
